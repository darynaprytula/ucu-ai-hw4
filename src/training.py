import math
import torch
import pandas as pd
from pathlib import Path
import bitsandbytes as bnb
from .models import free_memory
from .data import load_json, save_csv
from transformers import Trainer, TrainingArguments, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

SETTINGS = dict(epochs=5, rank=16, alpha=32, dropout=0.05, lr=1e-4, batch=1, accumulation=16,
    max_length=768, warmup_ratio=0.05)
LORA_LAYERS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}

def encode(model, prompt, answer):
    tok = model.tokenizer
    prefix = tok(model.render(prompt), add_special_tokens=False)['input_ids']
    full = tok(model.render(prompt, answer), add_special_tokens=False)['input_ids']
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError('chat template boundary mismatch')
    return {'input_ids': full, 'attention_mask': [1] * len(full), 'labels': [-100] * len(prefix) + full[len(prefix):]}

def length(model, prompt, answer):
    return len(encode(model, prompt, answer)['input_ids'])

def pad_batch(tokenizer):

    def collate(items):
        width = max(len(x['input_ids']) for x in items)
        out = {k: [] for k in ('input_ids', 'attention_mask', 'labels')}
        for x in items:
            pad = width - len(x['input_ids'])
            for k, value in (('input_ids', tokenizer.pad_token_id), ('attention_mask', 0), ('labels', -100)):
                out[k].append(x[k] + [value] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
    return collate

def train_adapter(model, examples, folder, make_prompt, settings=SETTINGS, eval_examples=None, history_path=None):
    folder = Path(folder)
    final = folder / 'adapter'
    if (final / 'adapter_model.safetensors').exists():
        print(model.key, '| adapter already trained:', final.relative_to(folder.parents[1]).as_posix())
        return final

    set_seed(42)
    items = [encode(model, make_prompt(r.statement), r.target) for r in examples.itertuples(index=False)]
    if max(len(x['input_ids']) for x in items) > settings['max_length']:
        raise ValueError('training example is longer than max_length')
    eval_items = None
    if eval_examples is not None:
        eval_items = [encode(model, make_prompt(r.statement), r.target) for r in eval_examples.itertuples(index=False)]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    net = model.load(dtype)
    net.config.use_cache = False
    net = prepare_model_for_kbit_training(net, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    layers = [name for name, module in net.named_modules()
        if name.rsplit('.', 1)[-1] in LORA_LAYERS and 'language_model' in name
        and isinstance(module, bnb.nn.Linear4bit)]
    net = get_peft_model(net, LoraConfig(r=settings['rank'], lora_alpha=settings['alpha'],
        lora_dropout=settings['dropout'], target_modules=layers, bias='none', task_type='CAUSAL_LM'))
    checkpoints = folder / 'checkpoints'
    done = sorted(checkpoints.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))

    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=settings['epochs'],
        per_device_train_batch_size=settings['batch'], per_device_eval_batch_size=1,
        gradient_accumulation_steps=settings['accumulation'], learning_rate=settings['lr'],
        warmup_ratio=settings['warmup_ratio'], lr_scheduler_type='cosine', weight_decay=0.01, max_grad_norm=1.0,
        optim='adamw_torch', bf16=dtype == torch.bfloat16, fp16=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='epoch' if eval_items else 'no', prediction_loss_only=True, save_strategy='epoch',
        logging_steps=10, logging_first_step=True, remove_unused_columns=False, label_names=['labels'],
        report_to='none', seed=42, data_seed=42, dataloader_num_workers=0, save_safetensors=True)

    trainer = Trainer(model=net, args=args, train_dataset=items, eval_dataset=eval_items,
        data_collator=pad_batch(model.tokenizer))
    result = trainer.train(resume_from_checkpoint=str(done[-1]) if done else None)
    assert math.isfinite(result.training_loss)
    trainer.save_model(str(final))
    save_csv(pd.DataFrame(trainer.state.log_history), history_path or folder / 'history.csv')
    del trainer, net
    free_memory()
    return final

def epoch_checkpoints(folder, epochs):
    out = []
    for path in sorted((Path(folder) / 'checkpoints').glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1])):
        out.append((round(float(load_json(path / 'trainer_state.json')['epoch'])), path))
    assert [e for e, _ in out] == list(range(1, epochs + 1)), out
    return out

def loss_table(history_path):
    history = pd.read_csv(history_path)
    parts = []
    for column, name in (('loss', 'train'), ('eval_loss', 'validation')):
        if column in history:
            part = history.loc[history[column].notna(), ['epoch', column]].rename(columns={column: 'loss'})
            parts.append(part.assign(split=name))
    return pd.concat(parts, ignore_index=True)
