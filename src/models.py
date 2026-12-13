import gc
import copy
import json
import torch
import pandas as pd
from pathlib import Path
from peft import PeftModel
from tqdm.auto import tqdm
from .evaluation import extract_answer
from transformers import BitsAndBytesConfig
from transformers import AutoModelForCausalLM
from .data import read_csv, save_csv, text_sha256
from transformers import Gemma3ForConditionalGeneration
from transformers import AutoProcessor, AutoTokenizer, logging

MODEL_IDS = {'gemma': 'google/gemma-3-4b-it', 'mamay': 'INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0'}
REVISIONS = {'gemma': '093f9f388b31de276ce2de164bdc2081324b9767', 'mamay': 'd412311be458242624cf1206c0679fa2fd0defdb'}
TEACHER_ID = 'Qwen/Qwen3-4B'
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=50)
MAX_NEW_TOKENS = 512

def prompt_hash(text):
    return text_sha256(json.dumps(text, ensure_ascii=False))

def free_memory():
    gc.collect()
    torch.cuda.empty_cache()

def quantization(dtype):
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype or torch.float32)

class Model:

    def __init__(self, key, adapter=None):
        logging.set_verbosity_error()
        self.key, self.adapter = key, adapter
        self.processor = AutoProcessor.from_pretrained(MODEL_IDS[key], revision=REVISIONS[key])
        has_template = getattr(self.processor, 'chat_template', None)
        self.tokenizer = self.processor.tokenizer if has_template else \
            AutoTokenizer.from_pretrained(MODEL_IDS[key], revision=REVISIONS[key])
        self._weights = None

    def render(self, prompt, answer=None):
        messages = [{'role': 'user', 'content': prompt}]
        if answer is not None:
            messages.append({'role': 'assistant', 'content': answer})
        if getattr(self.processor, 'chat_template', None):
            messages = [{'role': m['role'], 'content': [{'type': 'text', 'text': m['content']}]} for m in messages]
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)

    def load(self, dtype=None):
        dtype = dtype or torch.float32
        return Gemma3ForConditionalGeneration.from_pretrained(
            MODEL_IDS[self.key], revision=REVISIONS[self.key], quantization_config=quantization(dtype),
            dtype=dtype, device_map={'': 0}, attn_implementation='sdpa', low_cpu_mem_usage=True)

    @property
    def weights(self):
        if self._weights is None:
            model = self.load()
            if self.adapter:
                model = PeftModel.from_pretrained(model, str(self.adapter), is_trainable=False)
            self._weights = model.eval()
        return self._weights

    def close(self):
        if self._weights is not None:
            self._weights = None
            free_memory()

    def generate(self, rendered, max_new=MAX_NEW_TOKENS, seed=None):
        model, tok = self.weights, self.tokenizer
        tok.padding_side = 'left'
        batch = tok(rendered, padding=True, add_special_tokens=False, return_tensors='pt')
        batch = {k: v.cuda() for k, v in batch.items() if k in ('input_ids', 'attention_mask')}
        width = batch['input_ids'].shape[1]
        config = copy.deepcopy(model.generation_config)
        config.num_beams, config.max_new_tokens = 1, max_new
        config.pad_token_id, config.use_cache = tok.pad_token_id, True

        if seed is None:
            config.do_sample, config.temperature, config.top_p, config.top_k = False, None, None, None
        else:
            config.do_sample = True
            config.temperature, config.top_p, config.top_k = (SAMPLING[k] for k in ('temperature', 'top_p', 'top_k'))
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    
        stop = config.eos_token_id
        stop = set(stop if isinstance(stop, (list, tuple)) else [stop])
        with torch.inference_mode():
            output = model.generate(**batch, generation_config=config, use_model_defaults=False)
        rows = []

        for ids in output[:, width:].cpu().tolist():
            end = next((j + 1 for j, t in enumerate(ids) if t in stop), None)
            n = end if end is not None else len(ids)
            rows.append(dict(raw_output=tok.decode(ids[:n], skip_special_tokens=True), generated_tokens=n,
                             hit_token_limit=end is None and n >= max_new))
        return rows


class Teacher(Model):

    def __init__(self, revision):
        self.key, self.adapter, self.revision = 'teacher', None, revision
        self.processor = None
        self.tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, revision=revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._weights = None

    def render(self, prompt, answer=None):
        return self.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)

    def load(self, dtype=None):
        return AutoModelForCausalLM.from_pretrained(TEACHER_ID, revision=self.revision,
            quantization_config=quantization(torch.float32), dtype=torch.float32, device_map={'': 0}, attn_implementation='sdpa')

def run_model(model, tasks, make_prompt, path, convert, batch_size=4, max_new=MAX_NEW_TOKENS, seed=None, fingerprint=None):
    fingerprint = fingerprint or (lambda prompt, rendered: prompt_hash(rendered))
    path = Path(path)

    if not len(tasks):
        return pd.DataFrame(columns=['id', 'raw_output', 'prediction', 'status'])

    rows = read_csv(path).to_dict('records') if path.exists() else []
    expected = tasks.id.tolist()
    assert [r['id'] for r in rows] == expected[:len(rows)], f'saved rows do not match tasks: {path.name}'
    by_id = tasks.set_index('id', drop=False)

    for row in rows:
        prompt = make_prompt(by_id.loc[row['id']])
        assert row['prompt_sha256'] == fingerprint(prompt, model.render(prompt)), \
            f'saved row was made with another prompt: {path.name}'
    done = len(rows)

    if done < len(tasks):
        bar = tqdm(total=len(tasks), initial=done, desc=path.stem)
        while done < len(tasks):
            chunk = tasks.iloc[done:done + batch_size]
            prompts = [make_prompt(r) for _, r in chunk.iterrows()]
            texts = [model.render(p) for p in prompts]
            try:
                outputs = model.generate(texts, max_new, None if seed is None else seed * 10000 + done)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                free_memory()
                continue
            for (_, task), prompt, text, out in zip(chunk.iterrows(), prompts, texts, outputs):
                rows.append(dict(id=task.id, prompt_sha256=fingerprint(prompt, text), **out, **convert(task, out)))
            save_csv(pd.DataFrame(rows), path)
            done += len(chunk)
            bar.update(len(chunk))
        bar.close()
    return read_csv(path)

def read_answer(task, out):
    return {'prediction': extract_answer(out['raw_output'], out['hit_token_limit']) or ''}
