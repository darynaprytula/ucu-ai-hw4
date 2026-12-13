import copy
import math
import time
import torch
import shutil
import pandas as pd
from pathlib import Path
from .compare import score
from peft import PeftModel
import bitsandbytes as bnb
from datetime import datetime
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from transformers import TrainerCallback
from transformers import AutoModelForCausalLM
from transformers.trainer_callback import PrinterCallback
from transformers import Trainer, TrainingArguments, set_seed
from .prompts import TEACHER, TEACHER_RETRY, retry_prompt, student_prompt
from .calculator import first_mismatch, has_operation, run_tool, tool_target
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from .data import ROOT, load_json, read_csv, save_csv, save_json, save_or_check, sha256
from .training import LORA_LAYERS, SETTINGS, encode, epoch_checkpoints, length, pad_batch
from .models import Model, REVISIONS, Teacher, free_memory, quantization, read_answer, run_model
from .evaluation import answer_target, check_teacher_answer, normalize_answer, solution_with_clean_answer

TEACHER_REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'
SAMPLE_SEEDS = (3001, 3002)
TOOL_ERRORS = ('tool_parse_error', 'tool_execution_error')

def _check(task, out):
    prediction, status = check_teacher_answer(out['raw_output'], out['hit_token_limit'], task.answer)
    return dict(prediction=prediction, status=status)

def _accepted_ids(frames):
    return set().union(*[set(f.loc[f.status.eq('accepted'), 'id']) for f in frames])

def solve_with_retry(train, folder, prompt, retry, max_new):
    teacher = Teacher(TEACHER_REVISION)
    first = run_model(teacher, train, lambda r: prompt.format(statement=r.statement), Path(folder) / 'attempt_1.csv', _check, max_new=max_new)
    rejected = train[train.id.isin(first.loc[first.status != 'accepted', 'id'])]
    second = run_model(teacher, rejected, lambda r: retry.format(statement=r.statement), Path(folder) / 'attempt_2.csv', _check, max_new=max_new)
    teacher.close()
    return first, second

def one_target_per_task(train, first, second, students, make_prompt, max_length):
    accepted = pd.concat([first[first.status.eq('accepted')], second[second.status.eq('accepted')]])
    solution = accepted.set_index('id').raw_output.to_dict()
    rows = []
    for task in train.itertuples(index=False):
        target, source = answer_target(task.answer), 'gold_only'
        if task.id in solution:
            candidate = solution_with_clean_answer(solution[task.id], task.answer)
            if all(length(m, make_prompt(task.statement), candidate) <= max_length for m in students):
                target, source = candidate, 'teacher'
            else:
                source = 'gold_length_filter'
        rows.append(dict(id=task.id, skill=task.skill, statement=task.statement, target=target, source=source))
    return pd.DataFrame(rows)

def solve_several_times(fit, folder, prompt, retry, max_new=512):
    teacher = Teacher(TEACHER_REVISION)
    folder = Path(folder)
    passes = [('pass_greedy', None), ('pass_sample_1', SAMPLE_SEEDS[0]), ('pass_sample_2', SAMPLE_SEEDS[1])]
    frames = [run_model(teacher, fit, lambda r: prompt.format(statement=r.statement), folder / f'{name}.csv',
        _check, max_new=max_new, seed=seed) for name, seed in passes]
    names = [name for name, _ in passes]
    left = fit[~fit.id.isin(_accepted_ids(frames))].reset_index(drop=True)
    if len(left):
        frames.append(run_model(teacher, left, lambda r: retry.format(statement=r.statement), folder / 'pass_retry.csv', _check, max_new=max_new))
        names.append('pass_retry')
    teacher.close()
    return dict(zip(names, frames))

def checked_targets(fit, passes, students, make_prompt, max_length, per_task=2):
    order = {name: i for i, name in enumerate(passes)}
    candidates = pd.concat([f.assign(pass_name=n) for n, f in passes.items()], ignore_index=True)
    candidates = candidates[candidates.status.eq('accepted')].assign(order=lambda d: d.pass_name.map(order))
    rows, audit = [], []

    for task in fit.itertuples(index=False):
        kept, seen = [], set()
        for c in candidates[candidates.id.eq(task.id)].sort_values('order').itertuples():
            target = solution_with_clean_answer(c.raw_output, task.answer)
            key = ' '.join(target.split())
            if key in seen:
                reason = 'duplicate'
            elif first_mismatch(target)[0] is not None:
                reason = 'arithmetic_mismatch'
            elif any(length(m, make_prompt(task.statement), target) > max_length for m in students):
                reason = 'too_long'
            elif len(kept) >= per_task:
                reason = 'over_limit'
            else:
                reason = 'kept'
                seen.add(key)
                kept.append((c.pass_name, target))
            audit.append(dict(id=task.id, skill=task.skill, pass_name=c.pass_name, reason=reason))
        for name, target in kept or [('gold_only', answer_target(task.answer))]:
            rows.append(dict(id=task.id, skill=task.skill, statement=task.statement, target=target, source=name))
    return pd.DataFrame(rows), pd.DataFrame(audit)

def _check_tool(task, out):
    if str(out['hit_token_limit']) == 'True':
        status, prediction = 'token_limit', ''
    else:
        prediction, status, expression, _, _ = run_tool(out['raw_output'], comparisons=True)
        prediction = prediction or ''
        if status == 'ok':
            if prediction != normalize_answer(task.answer):
                status = 'wrong_answer'
            elif not has_operation(expression):
                status = 'literal_answer'
            else:
                status = 'accepted'
    return dict(prediction=prediction if status != 'token_limit' else '', status=status,
                error=run_tool(out['raw_output'], comparisons=True)[4])

def solve_with_tool(fit, folder, make_prompt, max_new=512):
    teacher = Teacher(TEACHER_REVISION)
    folder = Path(folder)
    frames, todo = {}, fit
    for name, seed in (('pass_greedy', None), ('pass_sample_1', SAMPLE_SEEDS[0]), ('pass_sample_2', SAMPLE_SEEDS[1])):
        if not len(todo):
            break
        frames[name] = run_model(teacher, todo, lambda r: make_prompt(r.statement), folder / f'{name}.csv',
            _check_tool, batch_size=8, max_new=max_new, seed=seed)
        todo = fit[~fit.id.isin(_accepted_ids(frames.values()))].reset_index(drop=True)
    greedy = frames['pass_greedy'].set_index('id')
    retry = todo[todo.id.map(greedy.status).isin(TOOL_ERRORS)].reset_index(drop=True)
    if len(retry):
        retry = retry.assign(previous=retry.id.map(greedy.raw_output), error=retry.id.map(greedy.error))
        frames['pass_retry'] = run_model(
            teacher, retry, lambda r: retry_prompt(make_prompt(r.statement), r.previous, r.error),
            folder / 'pass_retry.csv', _check_tool, batch_size=8, max_new=max_new)
    teacher.close()
    return frames

def tool_targets(fit, passes, students, make_prompt, max_length):
    order = {name: i for i, name in enumerate(passes)}
    candidates = pd.concat([f.assign(pass_name=n) for n, f in passes.items()], ignore_index=True)
    candidates = candidates[candidates.status.eq('accepted')].assign(order=lambda d: d.pass_name.map(order))
    rows, audit = [], []

    for task in fit.itertuples(index=False):
        kept = None
        for c in candidates[candidates.id.eq(task.id)].sort_values('order').itertuples():
            target = tool_target(c.raw_output)
            if run_tool(target, comparisons=True)[0] != normalize_answer(task.answer):
                reason = 'unstable_target'
            elif any(length(m, make_prompt(task.statement), target) > max_length for m in students):
                reason = 'too_long'
            elif kept is not None:
                reason = 'already_have_one'
            else:
                reason, kept = 'kept', (c.pass_name, target)
            audit.append(dict(id=task.id, skill=task.skill, pass_name=c.pass_name, reason=reason))
        if kept:
            rows.append(dict(id=task.id, skill=task.skill, statement=task.statement, target=kept[1], source=kept[0]))
        else:
            audit.append(dict(id=task.id, skill=task.skill, pass_name='', reason='no_tool_solution'))
    return pd.DataFrame(rows), pd.DataFrame(audit)


TEACHER_ID = 'Qwen/Qwen3-4B-Thinking-2507'
TEACHER_MAX_NEW, RETRY_MAX_NEW, STUDENT_MAX_NEW = 2048, 4096, 512
STUDENT_BATCH = 16
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)
END_THINK = 151668
TEACHER_SEEDS = (3101, 3102)

def check_manifest(path):
    path = Path(path)
    if path.exists():
        revision = load_json(path)['teacher_revision']
    else:
        revision = HfApi().model_info(TEACHER_ID).sha

    manifest = dict(version='08-local-v1', teacher=TEACHER_ID, teacher_revision=revision, student_revisions=REVISIONS, settings=dict(SETTINGS),
        teacher_max_new=TEACHER_MAX_NEW, retry_max_new=RETRY_MAX_NEW,
        sampling=SAMPLING, student_max_new=STUDENT_MAX_NEW, split_sha256={p.name: sha256(p) for p in (ROOT / 'data' / 'split').glob('*.csv')},
        teacher_prompt=TEACHER, retry_prompt=TEACHER_RETRY, batch_policy='largest batch whose full-length KV cache fits; ' 'retry batch scaled by max_new; halve on OOM',
        student_batch=STUDENT_BATCH, student_eval='one base load per model, epoch adapters swapped', student_inference_dtype='float32 (original 04)')
    if path.exists():
        assert load_json(path) == manifest, 'settings changed: use a new results folder'
    else:
        save_json(manifest, path)
    return revision

class ThinkingTeacher(Model):

    def __init__(self, revision):
        self.key, self.adapter, self.processor, self.revision = 'teacher_thinking', None, None, revision
        self.tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, revision=revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._weights = None
        self.end_think = self.tokenizer.convert_tokens_to_ids('</think>')
        assert self.end_think == END_THINK, self.end_think

    def render(self, prompt, answer=None):
        return self.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                  add_generation_prompt=True)

    def load(self, dtype=None):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return AutoModelForCausalLM.from_pretrained(TEACHER_ID, revision=self.revision, dtype=dtype,
            quantization_config=quantization(dtype), device_map={'': 0}, attn_implementation='sdpa', low_cpu_mem_usage=True)

    def generate(self, rendered, max_new=TEACHER_MAX_NEW, seed=None):
        tok, net = self.tokenizer, self.weights
        tok.padding_side = 'left'

        batch = tok(rendered, padding=True, add_special_tokens=False, return_tensors='pt')
        batch = {k: v.to('cuda:0') for k, v in batch.items() if k in ('input_ids', 'attention_mask')}

        width = batch['input_ids'].shape[1]
        config = copy.deepcopy(net.generation_config)
        config.num_beams, config.max_new_tokens, config.do_sample = 1, max_new, True
        config.temperature, config.top_p, config.top_k = (SAMPLING[k] for k in ('temperature', 'top_p', 'top_k'))
        config.min_p = 0.0
        config.pad_token_id, config.use_cache = tok.pad_token_id, True

        torch.manual_seed(42 if seed is None else seed)
        torch.cuda.manual_seed_all(42 if seed is None else seed)

        stop = config.eos_token_id or tok.eos_token_id
        stop = set(stop if isinstance(stop, (list, tuple)) else [stop])

        with torch.inference_mode():
            sequences = net.generate(**batch, generation_config=config)
        rows = []
        for ids in sequences[:, width:].cpu().tolist():
            end = next((i + 1 for i, t in enumerate(ids) if t in stop), None)
            ids = ids[:end] if end is not None else ids
            split = max((i for i, t in enumerate(ids) if t == self.end_think), default=-1)
            final = tok.decode(ids[split + 1:], skip_special_tokens=True).strip() if split >= 0 else ''
            rows.append(dict(raw_output=final, thinking_tokens=split + 1, generated_tokens=len(ids),
                             thinking_closed=split >= 0, hit_token_limit=end is None and len(ids) >= max_new))
        return rows

def check_teacher(task, out):
    if not out['thinking_closed']:
        return dict(prediction='', status='thinking_unclosed')
    prediction, status = check_teacher_answer(out['raw_output'], out['hit_token_limit'], task.answer)
    if status == 'accepted':
        clean = solution_with_clean_answer(out['raw_output'], task.answer)
        if first_mismatch(clean)[0] is not None:
            status = 'arithmetic_mismatch'
    return dict(prediction=prediction, status=status)

def kv_bytes_per_token(config, dtype_bytes=2):
    config = getattr(config, 'text_config', config)
    head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * dtype_bytes

def choose_batch(teacher, tasks, make_prompt, max_new=TEACHER_MAX_NEW, candidates=(4, 8, 12, 16, 24, 32),
    probe_tokens=48, reserve_gb=1.0, seed=0):
    net = teacher.weights
    torch.cuda.synchronize()
    sample = tasks.sample(n=min(len(tasks), max(candidates)), random_state=seed)
    rendered = [teacher.render(make_prompt(r)) for _, r in sample.iterrows()]
    prompt_len = max(len(teacher.tokenizer(t, add_special_tokens=False)['input_ids']) for t in rendered)
    longest_prompt = max(len(teacher.tokenizer(teacher.render(make_prompt(r)), add_special_tokens=False)['input_ids'])
        for _, r in tasks.iterrows())
    free = torch.cuda.mem_get_info()[0]
    per_token = kv_bytes_per_token(net.config)
    rows = []

    for batch in candidates:
        need = batch * (longest_prompt + max_new) * per_token * 1.15
        fits = need < free - reserve_gb * 2 ** 30
        row = dict(batch=batch, kv_gib=round(need / 2 ** 30, 2), free_gib=round(free / 2 ** 30, 2), fits=fits,
                   tokens_per_s=None)
        if fits:
            tok = teacher.tokenizer
            tok.padding_side = 'left'
            inputs = tok(rendered[:batch], padding=True, add_special_tokens=False, return_tensors='pt').to('cuda:0')
            torch.cuda.synchronize()
            start = time.time()
            with torch.inference_mode():
                net.generate(**inputs, max_new_tokens=probe_tokens, min_new_tokens=probe_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            row['tokens_per_s'] = round(batch * probe_tokens / (time.time() - start), 1)
            del inputs
            torch.cuda.empty_cache()
        rows.append(row)

    table = pd.DataFrame(rows)
    ok = table[table.fits & table.tokens_per_s.notna()]
    assert len(ok), 'no batch fits in GPU memory'
    best = ok.tokens_per_s.max()
    chosen = int(ok[ok.tokens_per_s >= 0.95 * best].batch.max())
    table['selected'] = table.batch.eq(chosen)
    table['prompt_tokens_sample'] = prompt_len
    return chosen, table

def teacher_solutions(train, folder, revision):
    folder = Path(folder)
    first_path, second_path = folder / 'attempt_1.csv', folder / 'attempt_2.csv'
    batch_path = folder / 'batch_benchmark.csv'
    make_first = lambda r: TEACHER.format(statement=r.statement)
    teacher = ThinkingTeacher(revision)
    try:
        if not first_path.exists() or len(read_csv(first_path)) < len(train) or not batch_path.exists():
            batch, benchmark = choose_batch(teacher, train, make_first)
            save_csv(benchmark, batch_path)
        else:
            benchmark = read_csv(batch_path)
            batch = int(benchmark.loc[benchmark.selected.eq('True'), 'batch'].iloc[0])
        retry_batch = max(1, batch * (TEACHER_MAX_NEW + 400) // (RETRY_MAX_NEW + 400))
        first = run_model(teacher, train, make_first, first_path, check_teacher, batch_size=batch,
            max_new=TEACHER_MAX_NEW, seed=TEACHER_SEEDS[0])
        rejected = train[train.id.isin(first.loc[first.status.ne('accepted'), 'id'])].reset_index(drop=True)
        second = run_model(teacher, rejected, lambda r: TEACHER_RETRY.format(statement=r.statement), second_path,
            check_teacher, batch_size=retry_batch, max_new=RETRY_MAX_NEW, seed=TEACHER_SEEDS[1])
        if second.empty and not second_path.exists():
            save_csv(second, second_path)
    finally:
        teacher.close()
    return first, second

def mark_ready(path):
    path = Path(path)
    assert (path / 'adapter_model.safetensors').exists(), f'no adapter in {path}'
    (path / '_READY').write_text(datetime.now().isoformat(timespec='seconds'), encoding='utf-8')

def _checkpoint_callback(history_path):

    class CheckpointCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = Path(args.output_dir) / f'checkpoint-{state.global_step}'
            for name in ('trainer_state.json', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth'):
                assert (path / name).exists(), f'{name} missing in {path.name}'
            mark_ready(path)
            save_csv(pd.DataFrame(state.log_history), history_path)
            return control

    return CheckpointCallback()


def train_student(key, examples, folder, history_path, settings=SETTINGS):
    folder = Path(folder)
    final = folder / 'adapter'

    if (final / '_READY').exists() and (final / 'adapter_model.safetensors').exists():
        print(key, 'already trained')
        return final
    checkpoints = folder / 'checkpoints'
    ready = sorted((p for p in checkpoints.glob('checkpoint-*') if (p / '_READY').exists()), key=lambda p: int(p.name.split('-')[-1]))

    if ready and float(load_json(ready[-1] / 'trainer_state.json')['epoch']) >= settings['epochs'] - 1e-6:
        final.mkdir(parents=True, exist_ok=True)
        for p in ready[-1].glob('adapter*'):
            if p.is_file():
                shutil.copy2(p, final / p.name)
        save_csv(pd.DataFrame(load_json(ready[-1] / 'trainer_state.json')['log_history']), history_path)
        mark_ready(final)
        return final

    set_seed(42)
    model = Model(key)
    items = [encode(model, student_prompt(r.statement), r.target) for r in examples.itertuples(index=False)]
    assert max(len(x['input_ids']) for x in items) <= settings['max_length']
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    net = model.load(dtype)
    net.config.use_cache = False
    net = prepare_model_for_kbit_training(net, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False})
    layers = [name for name, module in net.named_modules() if name.rsplit('.', 1)[-1] in LORA_LAYERS
              and 'language_model' in name and isinstance(module, bnb.nn.Linear4bit)]
    assert layers, 'LoRA target modules not found'
    net = get_peft_model(net, LoraConfig(r=settings['rank'], lora_alpha=settings['alpha'],
        lora_dropout=settings['dropout'], target_modules=layers, bias='none', task_type='CAUSAL_LM'))

    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=settings['epochs'],
        per_device_train_batch_size=settings['batch'], gradient_accumulation_steps=settings['accumulation'],
        learning_rate=settings['lr'], warmup_ratio=settings['warmup_ratio'], lr_scheduler_type='cosine',
        weight_decay=0.01, max_grad_norm=1.0, optim='adamw_torch', bf16=dtype == torch.bfloat16, fp16=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='no', save_strategy='epoch', logging_steps=10, logging_first_step=True,
        remove_unused_columns=False, label_names=['labels'], report_to='none', seed=42, data_seed=42,
        dataloader_num_workers=0, save_safetensors=True, disable_tqdm=True)

    trainer = Trainer(model=net, args=args, train_dataset=items, data_collator=pad_batch(model.tokenizer),
        callbacks=[_checkpoint_callback(history_path)])
    trainer.remove_callback(PrinterCallback)
    result = trainer.train(resume_from_checkpoint=str(ready[-1]) if ready else None)
    assert math.isfinite(result.training_loss)
    trainer.save_model(str(final))
    save_csv(pd.DataFrame(trainer.state.log_history), history_path)
    mark_ready(final)
    del trainer, net
    free_memory()
    return final

def evaluate_epochs(key, folder, tasks, results, epochs=SETTINGS['epochs']):
    checkpoints = dict(epoch_checkpoints(folder, epochs))
    frames = {}
    model = Model(key)
    try:
        for epoch, checkpoint in checkpoints.items():
            assert (checkpoint / '_READY').exists()
            path = Path(results) / f'validation_epoch_{epoch}.csv'
            finished = path.exists() and len(read_csv(path)) == len(tasks)
            if not finished:
                model._weights = PeftModel.from_pretrained(model.weights, str(checkpoint), is_trainable=False).eval()
            try:
                frames[epoch] = run_model(model, tasks, lambda r: student_prompt(r.statement), path, read_answer,
                                          batch_size=STUDENT_BATCH, max_new=STUDENT_MAX_NEW)
            finally:
                if not finished:
                    model._weights = model._weights.unload()
                    assert not any('lora_' in name for name, _ in model._weights.named_modules())
    finally:
        model.close()
    return frames

def select_epoch(frames, answers, results):
    epoch = max(frames, key=lambda e: (score(frames[e], answers)['accuracy'], -e))
    selection = {'chosen_epoch': epoch, **score(frames[epoch], answers), 'selection': 'highest validation accuracy; earliest tie'}
    path = Path(results) / 'selection.json'
    if path.exists():
        assert load_json(path) == selection, 'saved epoch selection differs'
    else:
        save_json(selection, path)
    save_or_check(frames[epoch], Path(results) / 'validation.csv')
    return epoch

def predict(key, adapter, tasks, path):
    model = Model(key, adapter=adapter)
    try:
        return run_model(model, tasks, lambda r: student_prompt(r.statement), path, read_answer,
                         batch_size=STUDENT_BATCH, max_new=STUDENT_MAX_NEW)
    finally:
        model.close()
