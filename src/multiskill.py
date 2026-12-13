import re
import copy
import json
import math
import time
import torch
import random
import shutil
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from collections import Counter
import torch.nn.functional as F
from transformers import set_seed
from .evaluation import extract_answer
from safetensors.torch import load_file
from .models import free_memory, prompt_hash
from .prompts import STUDENT, student_prompt
from .data import read_csv, save_csv, save_json
from peft import PeftModel, set_peft_model_state_dict
from transformers import get_cosine_schedule_with_warmup
from .calculator import drop_generation_cache, first_mismatch, write_value
from .synth import GENERATORS, generate, plain_solution, run_calculator, tool_solution

_TASK = '\n\nЗадача:\n{statement}'
assert STUDENT.endswith(_TASK)
TOOL_NOTE = ("\n\nКалькулятор: щоб точно обчислити вираз, напиши його так: <calc>вираз</calc>. Після цього з'явиться "
    "<result>значення</result>, і ти продовжиш розв'язок. У виразі можна використовувати числа, дужки, + - × :, "
    "дроби a/b, // (неповна частка), % (остача), gcd(a, b), lcm(a, b), sqrt(x) і порівняння ==, суму яких "
    "можна використати для підрахунку. Калькулятор не бачить умови задачі, тому сам обери, що обчислювати.")
TOOL_STUDENT = STUDENT[:-len(_TASK)] + TOOL_NOTE + _TASK
CHECK_TAIL = ("\n\nЗапропонований розв'язок:\n{solution}\n\nПеревір цей розв'язок. Якщо в ньому є помилка, коротко поясни її "
    "і запиши правильний розв'язок. Якщо помилки немає, підтвердь це. Останній рядок: Відповідь: <число>")
KINDS = ('replay', 'synthetic', 'error', 'tool')
RESULT_SPAN = re.compile(r'<result>.*?</result>', re.S)

def tool_prompt(statement):
    return TOOL_STUDENT.format(statement=statement)

def check_prompt(statement, solution):
    return student_prompt(statement) + CHECK_TAIL.format(solution=solution)

EQUALITY = re.compile(r'^(?P<lead>.*?)(?P<expr>[\d(][\d\s.,+\-×·*:/÷()]*?[\d)])\s*=\s*(?P<value>-?\d+(?:[.,]\d+)?(?:/\d+)?)\s*$')

def teacher_to_tool(text):
    out, calls = [], 0
    for line in text.split('\n'):
        stripped = line.rstrip()
        m = EQUALITY.match(stripped)

        if m and re.search(r'[+\-×·*:/÷]', m['expr'].strip().lstrip('-')) and not stripped.lower().startswith('відповідь'):
            result, value = run_calculator(m['expr'])
            shown = run_calculator(m['value'])[1]
            if value is not None and shown is not None and value == shown:
                out.append(f"{m['lead']}<calc>{m['expr'].strip()}</calc><result>{result}</result>")
                calls += 1
                continue
        out.append(line)
    return '\n'.join(out), calls

def check_tool_text(text):
    parts = re.findall(r'<calc>(.*?)</calc><result>(.*?)</result>', text, re.S)
    return len(parts) == text.count('<calc>') and all(run_calculator(e)[0] == r for e, r in parts)

def encode(model, prompt, answer):
    tok = model.tokenizer
    prefix = model.render(prompt)
    full = model.render(prompt, answer)
    assert full.startswith(prefix), 'chat template boundary mismatch'
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    start = len(prefix)
    masked = [(m.start() + start, m.end() + start) for m in RESULT_SPAN.finditer(answer)]
    assert full[start:start + len(answer)] == answer
    labels = []
    for token, (a, b) in zip(enc['input_ids'], enc['offset_mapping']):
        inside = any(lo <= a < hi for lo, hi in masked)
        labels.append(token if a >= start and not inside else -100)
    first = next(i for i, x in enumerate(labels) if x != -100)
    assert enc['offset_mapping'][first][0] >= start
    return {'input_ids': enc['input_ids'], 'labels': labels}

def decode_masks(model, item):
    tok = model.tokenizer
    trained = tok.decode([t for t, l in zip(item['input_ids'], item['labels']) if l != -100])
    ignored = tok.decode([t for t, l in zip(item['input_ids'], item['labels']) if l == -100])
    return trained, ignored

def curriculum_order(pools, shares, per_epoch, seed=42):
    rng = random.Random(seed)
    cursors = {}
    orders = {k: rng.sample(list(v), len(v)) for k, v in pools.items()}
    epochs = []

    for share in shares:
        counts = {k: round(per_epoch * share[k]) for k in pools}
        counts[max(counts, key=counts.get)] += per_epoch - sum(counts.values())
        chosen = []
        for kind, n in counts.items():
            order, pos = orders[kind], cursors.get(kind, 0)
            for _ in range(n):
                if pos == len(order):
                    order = orders[kind] = rng.sample(order, len(order))
                    pos = 0
                chosen.append(order[pos])
                pos += 1
            cursors[kind] = pos
        rng.shuffle(chosen)
        epochs.append(chosen)
    return epochs

def make_steps(order, lengths, micro, examples_per_step=16, window=256, seed=0):
    rng = random.Random(seed)
    steps = []
    for w in range(0, len(order), window):
        chunk = sorted(order[w:w + window], key=lambda i: lengths[i])
        block = [chunk[s:s + examples_per_step] for s in range(0, len(chunk), examples_per_step)]
        rng.shuffle(block)
        steps.extend([[step[m:m + micro] for m in range(0, len(step), micro)] for step in block])
    return steps

def _collate(items, pad_id):
    width = max(len(x['input_ids']) for x in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    att = torch.zeros((len(items), width), dtype=torch.long)
    lab = torch.full((len(items), width), -100, dtype=torch.long)

    for i, x in enumerate(items):
        n = len(x['input_ids'])
        ids[i, :n] = torch.tensor(x['input_ids'])
        att[i, :n] = 1
        lab[i, :n] = torch.tensor(x['labels'])
    return ids.cuda(), att.cuda(), lab.cuda()

def _token_loss(net, ids, att, lab):
    core = net.get_base_model()
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        hidden = core.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        target = lab[:, 1:]
        keep = target != -100
        states = hidden[:, :-1][keep]
        logits = core.lm_head(states).float()
    cap = getattr(core.config.get_text_config(), 'final_logit_softcapping', None)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return F.cross_entropy(logits, target[keep], reduction='sum'), int(keep.sum())

def load_trainable(model, adapter, gradient_checkpointing=True):
    set_seed(42)
    net = model.load(torch.bfloat16)
    net.config.use_cache = False
    for p in net.parameters():
        p.requires_grad_(False)
    if gradient_checkpointing:
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        net.enable_input_require_grads()
    net = PeftModel.from_pretrained(net, str(adapter), is_trainable=True)
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return net

def benchmark(model, adapter, items, candidates=((False, 8), (False, 4), (True, 8), (True, 4), (True, 2), (True, 1)), repeats=2):
    longest = sorted(range(len(items)), key=lambda i: -len(items[i]['input_ids']))
    rows, net, current = [], None, None

    for gc, micro in candidates:
        if net is None or current != gc:
            net = None
            free_memory()
            net = load_trainable(model, adapter, gc)
            net.train()
            current = gc
        batch = [items[i] for i in longest[:micro]]
        try:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(repeats):
                loss, n = _token_loss(net, *_collate(batch, model.tokenizer.pad_token_id))
                (loss / n).backward()
            torch.cuda.synchronize()
            net.zero_grad(set_to_none=True)
            rows.append(dict(gradient_checkpointing=gc, micro_batch=micro, fits=True,
                sec_per_example=round((time.time() - t0) / repeats / micro, 3),
                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        except torch.cuda.OutOfMemoryError:
            net.zero_grad(set_to_none=True)
            rows.append(dict(gradient_checkpointing=gc, micro_batch=micro, fits=False, sec_per_example=None, peak_gib=None))
        free_memory()
    del net
    free_memory()
    return pd.DataFrame(rows)

def train_continued(model, adapter, items, kinds, epochs_steps, folder, settings, gradient_checkpointing,
    keep_checkpoints=2, save_every=50):
    folder = Path(folder)
    done_flag = folder / 'done.json'
    if done_flag.exists():
        print('training already done:', folder.name)
        return read_csv(folder / 'history.csv')

    total = sum(len(e) for e in epochs_steps)
    net = load_trainable(model, adapter, gradient_checkpointing)
    net.train()
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings['lr'], weight_decay=settings['weight_decay'], betas=(0.9, 0.999))
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(settings['warmup_ratio'] * total), total)
    history, position = [], 0
    ckpts = sorted(folder.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[1]))

    if ckpts:
        state = torch.load(ckpts[-1] / 'trainer.pt', map_location='cpu', weights_only=False)
        set_peft_model_state_dict(net, load_file(str(ckpts[-1] / 'adapter_model.safetensors')))
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['rng_cpu'])
        torch.cuda.set_rng_state(state['rng_cuda'])
        position = state['step']
        history = read_csv(folder / 'history.csv').to_dict('records') if (folder / 'history.csv').exists() else []
        print('resuming from', ckpts[-1].name)

    flat = [(e, s) for e, steps in enumerate(epochs_steps) for s in range(len(steps))]
    bar = tqdm(total=total, initial=position, desc=f'{folder.name}: steps', unit='step')
    run = {k: [0.0, 0] for k in KINDS}
    t0 = time.time()

    for step_no in range(position, total):
        epoch, s = flat[step_no]
        micro_batches = epochs_steps[epoch][s]
        batches = [[items[i] for i in mb] for mb in micro_batches]
        n_tokens = sum(sum(1 for l in x['labels'][1:] if l != -100) for b in batches for x in b)
        step_loss = 0.0

        for mb, batch in zip(micro_batches, batches):
            loss, _ = _token_loss(net, *_collate(batch, model.tokenizer.pad_token_id))
            (loss / n_tokens).backward()
            step_loss += loss.item()
            for i, x in zip(mb, batch):
                run[kinds[i]][1] += sum(1 for l in x['labels'][1:] if l != -100)
            if len(set(kinds[i] for i in mb)) == 1:
                run[kinds[mb[0]]][0] += loss.item()
            else:
                share = loss.item() / max(1, sum(sum(1 for l in x['labels'][1:] if l != -100) for x in batch))
                for i, x in zip(mb, batch):
                    run[kinds[i]][0] += share * sum(1 for l in x['labels'][1:] if l != -100)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, settings['max_grad_norm']))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        bar.update(1)
        last_of_epoch = s == len(epochs_steps[epoch]) - 1

        if (step_no + 1) % 10 == 0 or last_of_epoch:
            row = dict(step=step_no + 1, epoch=round(epoch + (s + 1) / len(epochs_steps[epoch]), 3),
                loss=step_loss / n_tokens, lr=scheduler.get_last_lr()[0], grad_norm=grad_norm,
                sec_per_step=(time.time() - t0) / max(1, step_no + 1 - position))
            row.update({f'loss_{k}': (v[0] / v[1] if v[1] else None) for k, v in run.items()})
            run = {k: [0.0, 0] for k in KINDS}
            history.append(row)
            bar.set_postfix(loss=f'{row["loss"]:.3f}')
        if last_of_epoch:
            net.save_pretrained(str(folder / f'epoch_{epoch + 1}'))
        if (step_no + 1) % save_every == 0 or last_of_epoch:
            path = folder / f'checkpoint-{step_no + 1}'
            net.save_pretrained(str(path))
            torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), step=step_no + 1,
                rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state()), path / 'trainer.pt')
            save_csv(pd.DataFrame(history), folder / 'history.csv')
            for old in sorted(folder.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[1]))[:-keep_checkpoints]:
                shutil.rmtree(old)

    bar.close()
    save_csv(pd.DataFrame(history), folder / 'history.csv')
    save_json(dict(steps=total, seconds=round(time.time() - t0)), done_flag)
    del net, optimizer
    free_memory()
    return pd.DataFrame(history)

def _generate_until_call(model, texts, budgets):
    net, tok = model.weights, model.tokenizer
    drop_generation_cache(net)
    tok.padding_side = 'left'
    batch = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt')
    batch = {k: v.cuda() for k, v in batch.items() if k in ('input_ids', 'attention_mask')}
    width = batch['input_ids'].shape[1]

    config = copy.deepcopy(net.generation_config)
    config.num_beams, config.max_new_tokens, config.do_sample = 1, max(budgets), False
    config.temperature = config.top_p = config.top_k = None
    config.pad_token_id, config.use_cache = tok.pad_token_id, True
    config.stop_strings = ['</calc>']

    stop = config.eos_token_id
    stop = set(stop if isinstance(stop, (list, tuple)) else [stop])

    with torch.inference_mode():
        output = net.generate(**batch, generation_config=config, tokenizer=tok, use_model_defaults=False)
    rows = []
    for ids, budget in zip(output[:, width:].cpu().tolist(), budgets):
        ids = [t for t in ids if t != tok.pad_token_id]
        end = next((j + 1 for j, t in enumerate(ids) if t in stop), None)
        ids = ids[:end] if end else ids
        ids = ids[:budget]
        text = tok.decode(ids, skip_special_tokens=True)
        cut = text.find('</calc>')
        if cut >= 0:
            text = text[:cut + len('</calc>')]
        rows.append(dict(text=text, tokens=len(ids), eos=end is not None and end <= budget, call=cut >= 0))
    return rows

def solve_with_tool(model, prompts, max_new=512, max_calls=15):
    states = [dict(prefix=model.render(p), text='', tokens=0, calls=[], done=False, limit=False) for p in prompts]
    while True:
        active = [s for s in states if not s['done']]
        if not active:
            break
        outs = _generate_until_call(model, [s['prefix'] + s['text'] for s in active],
                                    [max_new - s['tokens'] for s in active])
        for s, out in zip(active, outs):
            s['text'] += out['text']
            s['tokens'] += out['tokens']
            if out['call'] and len(s['calls']) < max_calls and s['tokens'] < max_new:
                expr = s['text'][s['text'].rfind('<calc>') + len('<calc>'):-len('</calc>')]
                result, _ = run_calculator(expr)
                s['calls'].append(dict(expression=expr, result=result))
                s['text'] += f'<result>{result}</result>'
            else:
                s['done'] = True
                s['limit'] = not out['eos'] and not out['call'] and s['tokens'] >= max_new
    return [dict(raw_output=s['text'], generated_tokens=s['tokens'], hit_token_limit=s['limit'],
                 calculator_calls=json.dumps(s['calls'], ensure_ascii=False)) for s in states]

def run_tool_model(model, tasks, make_prompt, path, convert, batch_size=16, max_new=512):
    path = Path(path)
    rows = read_csv(path).to_dict('records') if path.exists() else []
    expected = tasks.id.tolist()
    assert [r['id'] for r in rows] == expected[:len(rows)], f'saved rows do not match tasks: {path.name}'
    by_id = tasks.set_index('id', drop=False)

    for row in rows:
        assert row['prompt_sha256'] == prompt_hash(model.render(make_prompt(by_id.loc[row['id']]))), path.name
    done = len(rows)
    bar = tqdm(total=len(tasks), initial=done, desc=path.stem)

    while done < len(tasks):
        chunk = tasks.iloc[done:done + batch_size]
        prompts = [make_prompt(r) for _, r in chunk.iterrows()]
        try:
            outs = solve_with_tool(model, prompts, max_new)
        except torch.cuda.OutOfMemoryError:
            assert batch_size > 1
            batch_size //= 2
            free_memory()
            continue
        for (_, task), prompt, out in zip(chunk.iterrows(), prompts, outs):
            rows.append(dict(id=task.id, prompt_sha256=prompt_hash(model.render(prompt)), **out, **convert(task, out)))
        save_csv(pd.DataFrame(rows), path)
        done += len(chunk)
        bar.update(len(chunk))
    bar.close()
    return read_csv(path)

SKILLS = sorted(GENERATORS)

def task_frame(tasks, prefix):
    return pd.DataFrame([dict(id=f'{prefix}{i:05d}', skill=t.skill, statement=t.statement, answer=t.answer) for i, t in enumerate(tasks)])

def synthetic_tasks(counts, space, exclude):
    tasks, seen = [], set(exclude)
    for skill, n in counts.items():
        seed = 0
        while sum(t.skill == skill for t in tasks) < n:
            task = generate(skill, f'{space}:{seed}', seen)
            seed += 1
            seen.add(task.statement)
            tasks.append(task)
    return tasks

def explanations(raw_train):
    texts = {}
    for skill, errors in zip(raw_train.skill, raw_train.typical_errors):
        for e in json.loads(errors):
            texts.setdefault((skill, e['id']), Counter())[e['explanation']] += 1
    return {k: v.most_common(1)[0][0] for k, v in texts.items()}

def mining_counts(error_rate, total, floor=40, boost=4.0):
    weights = {s: 1 + boost * error_rate.get(s, 0.0) for s in SKILLS}
    free = total - floor * len(SKILLS)
    raw = {s: floor + free * w / sum(weights.values()) for s, w in weights.items()}
    counts = {s: int(v) for s, v in raw.items()}
    for s in sorted(raw, key=lambda s: raw[s] - counts[s], reverse=True)[:total - sum(counts.values())]:
        counts[s] += 1
    return counts

def row(kind, source, task_id, skill, prompt, target, answer, statement):
    return dict(kind=kind, source=source, id=task_id, skill=skill, prompt=prompt, target=target, answer=answer, statement=statement)

def build_replay(targets04, targets08, n, seed=42):
    rng = random.Random(seed)
    rows = []
    for name, frame in (('04', targets04), ('08', targets08)):
        teacher = frame[frame.source.eq('teacher')]
        pick = teacher.sample(n=min(n // 2, len(teacher)), random_state=rng.randrange(10 ** 6))
        for r in pick.itertuples():
            rows.append(row('replay', f'teacher_{name}', r.id, r.skill, student_prompt(r.statement), r.target, extract_answer(r.target), r.statement))
    return pd.DataFrame(rows)

def build_synthetic(tasks):
    return pd.DataFrame([row('synthetic', 'generator', f'syn{i:05d}', t.skill, student_prompt(t.statement),
        plain_solution(t), t.answer, t.statement) for i, t in enumerate(tasks)])

def wrong_target(explanation, correct):
    return f'Розв\'язок неправильний. {explanation}\nПравильний розв\'язок:\n{correct}'

def confirm_target(answer):
    return f'Розв\'язок правильний: обчислення і відповідь перевірено.\nВідповідь: {answer}'

def model_error_explanation(output, wrong):
    equality, value, _ = first_mismatch(output)
    if equality is not None:
        return (f"Помилка в обчисленні: {equality['expr'].strip()} = {write_value(value, equality['rhs'])}, "
                f"а не {equality['rhs']}.")
    return f'Відповідь {wrong} неправильна: у міркуванні є помилка.'

def build_error_aware(raw_train, teacher_solution, syn_tasks, model_errors, explain, n, seed=42):
    rng = random.Random(seed)
    pools = {'train_typical': [], 'synthetic_typical': [], 'model_error': [], 'confirm': []}
    for r in raw_train.itertuples():
        correct = teacher_solution.get(r.id)
        if not correct:
            continue
        answer = extract_answer(correct)
        for e in json.loads(r.typical_errors):
            if str(e['value']) == answer:
                continue
            pools['train_typical'].append(row('error', 'train_typical', r.id, r.skill, check_prompt(r.statement, f"Відповідь: {e['value']}"),
                wrong_target(e['explanation'], correct), answer, r.statement))
        pools['confirm'].append(row('error', 'confirm_teacher', r.id, r.skill, check_prompt(r.statement, correct),
            confirm_target(answer), answer, r.statement))

    for i, t in enumerate(syn_tasks):
        for error_id, steps, wrong in t.errors:
            text = explain.get((t.skill, error_id), f'Відповідь {wrong} неправильна.')
            shown = plain_solution(t, steps, wrong)
            pools['synthetic_typical'].append(row('error', 'synthetic_typical', f'syn_e{i:05d}', t.skill,
                check_prompt(t.statement, shown), wrong_target(text, plain_solution(t)), t.answer, t.statement))
        pools['confirm'].append(row('error', 'confirm_synthetic', f'syn_c{i:05d}', t.skill, check_prompt(t.statement, plain_solution(t)), confirm_target(t.answer), t.answer, t.statement))

    for r in model_errors:
        pools['model_error'].append(row('error', 'model_error', r['id'], r['skill'],
            check_prompt(r['statement'], r['output'].strip()), wrong_target(model_error_explanation(r['output'],
            r['prediction']), r['solution']), r['answer'], r['statement']))

    n_model = min(len(pools['model_error']), n // 6)
    n_confirm = n // 4
    n_train = (n - n_model - n_confirm) // 2
    n_syn = n - n_model - n_confirm - n_train
    chosen = []

    for name, k in (('model_error', n_model), ('confirm', n_confirm), ('train_typical', n_train), ('synthetic_typical', n_syn)):
        pool = pools[name]
        chosen += rng.sample(pool, min(k, len(pool)))
    return pd.DataFrame(chosen), {k: len(v) for k, v in pools.items()}

def build_tool(raw_train, teacher_solution, syn_tasks, n, seed=42):
    rng = random.Random(seed)
    from_teacher, no_call, synthetic = [], [], []

    for r in raw_train.itertuples():
        correct = teacher_solution.get(r.id)
        if not correct:
            continue
        text, calls = teacher_to_tool(correct)
        target = row('tool', 'teacher_tool' if calls else 'no_call', r.id, r.skill, tool_prompt(r.statement), text,
            extract_answer(correct), r.statement)
        (from_teacher if calls else no_call).append(target)

    for i, t in enumerate(syn_tasks):
        text = tool_solution(t)
        kind = 'synthetic_tool' if '<calc>' in text else 'no_call'
        item = row('tool', kind, f'syn_t{i:05d}', t.skill, tool_prompt(t.statement), text, t.answer, t.statement)
        (synthetic if '<calc>' in text else no_call).append(item)

    n_no = min(len(no_call), round(n * 0.08))
    n_teacher = min(len(from_teacher), round(n * 0.35))
    chosen = rng.sample(no_call, n_no) + rng.sample(from_teacher, n_teacher)
    chosen += rng.sample(synthetic, min(len(synthetic), n - len(chosen)))
    return pd.DataFrame(chosen)

def quality_report(data, val_statements, test_statements, train_statements):
    checks = []
    final = data.target.map(extract_answer)
    checks.append(('target answer = known answer', int((final == data.answer).sum()), len(data)))
    dup = data.duplicated(['prompt', 'target']).sum()
    checks.append(('unique prompt-target pairs', len(data) - int(dup), len(data)))
    syn = data[~data.source.str.startswith(('teacher', 'train', 'confirm_teacher', 'no_call'))]
    checks.append(('synthetic tasks not in validation', int((~syn.statement.isin(val_statements)).sum()), len(syn)))
    checks.append(('synthetic tasks not in test', int((~syn.statement.isin(test_statements)).sum()), len(syn)))
    real = data[~data.id.str.startswith(('syn', 'diag'))]
    checks.append(('real tasks only from train', int(real.statement.isin(train_statements).sum()), len(real)))
    tool = data[data.kind.eq('tool')]
    checks.append(('tool: every <result> = calculator', int(tool.target.map(check_tool_text).sum()), len(tool)))
    table = pd.DataFrame(checks, columns=['check', 'passed', 'total'])
    table['ok'] = table['passed'].eq(table['total'])
    return table
