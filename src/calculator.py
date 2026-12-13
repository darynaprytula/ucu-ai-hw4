import re
import ast
import json
import math
import torch
import operator
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from fractions import Fraction
from .models import free_memory
from .prompts import retry_prompt
from .data import read_csv, save_csv, text_sha256
from .evaluation import extract_answer, normalize_answer

FUNCTIONS = {'Fraction', 'Decimal', 'gcd', 'lcm', 'abs', 'min', 'max', 'floor', 'ceil', 'round_school', 'sqrt', 'linear', 'mean'}
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge}
FORMATS = ('integer', 'decimal', 'fraction')

def clean_expression(text):
    text = text.strip().translate(str.maketrans({'×': '*', '·': '*', '÷': '/', '−': '-', '^': '**'}))
    digits = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+')
    return re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+', lambda m: '**(' + m.group().translate(digits) + ')', text)

def as_integer(value):
    if value.denominator != 1:
        raise ValueError('integer required')
    return value.numerator

def limited(value):
    value = Fraction(value)
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
        raise ValueError('number too large')
    return value

def call_function(name, nodes, visit):
    if name not in FUNCTIONS or not 1 <= len(nodes) <= 16:
        raise ValueError('unsupported function or argument count')
    if name in ('Fraction', 'Decimal') and len(nodes) == 1 and isinstance(nodes[0], ast.Constant) \
            and isinstance(nodes[0].value, str):
        text = nodes[0].value
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\d+/[1-9]\d*)', text) or (name == 'Decimal' and '/' in text):
            raise ValueError('invalid numeric string')
        return Fraction(text)

    args = [visit(node) for node in nodes]
    n = len(args)

    if name in ('Fraction', 'Decimal') and n == 1:
        return args[0]
    if name == 'Fraction' and n == 2:
        return args[0] / args[1]
    if name in ('gcd', 'lcm'):
        return (math.gcd if name == 'gcd' else math.lcm)(*[as_integer(a) for a in args])
    if name == 'abs' and n == 1:
        return abs(args[0])
    if name in ('min', 'max'):
        return (min if name == 'min' else max)(args)
    if name in ('floor', 'ceil') and n == 1:
        return (math.floor if name == 'floor' else math.ceil)(args[0])
    if name == 'mean':
        return sum(args) / n
    if name == 'linear' and n == 3:
        return (args[2] - args[1]) / args[0]
    if name == 'sqrt' and n == 1:
        x = args[0]
        top, bottom = math.isqrt(x.numerator), math.isqrt(x.denominator)
        if top * top != x.numerator or bottom * bottom != x.denominator:
            raise ValueError('root is not rational')
        return Fraction(top, bottom)
    if name == 'round_school' and n in (1, 2):
        x = args[0]
        digits = as_integer(args[1]) if n == 2 else 0
        if abs(digits) > 12:
            raise ValueError('rounding digits out of range')
        scale = Fraction(10) ** digits
        return (1 if x >= 0 else -1) * Fraction(math.floor(abs(x) * scale + Fraction(1, 2))) / scale
    raise ValueError('invalid function arguments')

def calculate(expression, comparisons=False):
    if not isinstance(expression, str) or len(expression) > 1500:
        raise ValueError('invalid expression length')

    expression = clean_expression(expression)
    tree = ast.parse(expression, mode='exec')
    if len(tree.body) > 13 or sum(1 for _ in ast.walk(tree)) > 240:
        raise ValueError('expression too complex')
    variables = {}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            token = ast.get_source_segment(expression, node)
            if not re.fullmatch(r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,2})?', token or ''):
                raise ValueError('invalid numeric literal')
            return limited(Fraction(token))

        if isinstance(node, ast.Name) and node.id in variables:
            return variables[node.id]

        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            x = visit(node.operand)
            return limited(x if isinstance(node.op, ast.UAdd) else -x)

        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if type(node.op) in ARITHMETIC:
                return limited(ARITHMETIC[type(node.op)](a, b))
            if isinstance(node.op, ast.Pow):
                power = as_integer(b)
                if abs(power) > 12:
                    raise ValueError('exponent out of range')
                return limited(a ** power)

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return limited(call_function(node.func.id, node.args, visit))

        if comparisons and isinstance(node, ast.Compare) and len(node.ops) <= 4 \
                and all(type(op) in COMPARISONS for op in node.ops):
            left = visit(node.left)
            result = True
            for op, right_node in zip(node.ops, node.comparators):
                right = visit(right_node)
                result = result and COMPARISONS[type(op)](left, right)
                left = right
            return Fraction(int(result))
        raise ValueError('unsupported operation or undefined variable')

    if not tree.body:
        raise ValueError('empty expression')
    final = tree.body[-1]
    assignments = tree.body[:-1] if isinstance(final, ast.Expr) else tree.body

    if len(assignments) > 12:
        raise ValueError('too many assignments')

    for statement in assignments:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 \
                or not isinstance(statement.targets[0], ast.Name):
            raise ValueError('only simple assignments are allowed')
        name = statement.targets[0].id
        if name in FUNCTIONS or not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,19}', name):
            raise ValueError('invalid variable name')
        variables[name] = visit(statement.value)

    if isinstance(final, ast.Expr):
        return visit(final.value)
    return variables[name]

def format_number(value, answer_format):
    if answer_format == 'integer':
        if value.denominator != 1:
            raise ValueError('integer result required')
        return str(value.numerator)

    if answer_format == 'fraction':
        return str(value)

    if answer_format == 'decimal':
        n, d = value.numerator, value.denominator
        twos = fives = 0
        while d % 2 == 0:
            d //= 2
            twos += 1
        while d % 5 == 0:
            d //= 5
            fives += 1
        if d != 1:
            raise ValueError('non-terminating decimal')
        k = max(twos, fives)
        digits = str(abs(n) * 2 ** (k - twos) * 5 ** (k - fives)).zfill(k + 1)
        result = digits if k == 0 else digits[:-k] + '.' + digits[-k:]
        return normalize_answer(('-' if n < 0 else '') + result)
    raise ValueError('unknown answer format')

def clean_field(text):
    lines = [line.strip() for line in text.strip().splitlines()]
    lines = [line.strip('`').strip() for line in lines if not re.fullmatch(r'```(?:python|text|math)?', line, re.I)]
    return '\n'.join(line for line in lines if line)

def run_tool(text, comparisons=False):
    text = str(text).replace('**Вираз**', 'Вираз').replace('**Вираз:**', 'Вираз:')
    text = text.replace('**Формат**', 'Формат').replace('**Формат:**', 'Формат:')
    starts = list(re.finditer(r'(?im)^[ \t]*Вираз[ \t]*:[ \t]*', text))

    if not starts:
        return None, 'tool_parse_error', '', '', 'missing expression or format'
    block = text[starts[-1].end():]
    match = re.search(r'(?im)^[ \t]*Формат[ \t]*:[ \t]*', block)

    if not match:
        return None, 'tool_parse_error', '', '', 'missing expression or format'
    expression = clean_field(block[:match.start()])
    answer_format = clean_field(block[match.end():])
    answer_format = answer_format.splitlines()[0].strip('<> `*').lower() if answer_format else ''

    if not expression or answer_format not in FORMATS:
        return None, 'tool_parse_error', expression, answer_format, 'missing or invalid answer format'
    try:
        prediction = format_number(calculate(expression, comparisons), answer_format)
        if prediction is None:
            raise ValueError('invalid numeric output')
        return prediction, 'ok', expression, answer_format, ''
    except (ValueError, ArithmeticError, SyntaxError, TypeError, RecursionError) as error:
        return None, 'tool_execution_error', expression, answer_format, str(error)[:200]

def has_operation(expression):
    try:
        tree = ast.parse(clean_expression(expression), mode='exec')
    except SyntaxError:
        return False
    return any(isinstance(node, (ast.BinOp, ast.Call, ast.Compare)) for node in ast.walk(tree))

def tool_target(text):
    text = str(text).strip()
    label = list(re.finditer(r'(?im)^[ \t]*(?:\*\*)?Формат(?:\*\*)?[ \t]*:(?:\*\*)?[ \t]*', text))[-1]
    first = re.search(r'\S[^\r\n]*', text[label.end():])
    return text[:label.end() + first.end()].rstrip()


ALLOWED = set('0123456789 .+-*/()×·÷−–⁰¹²³⁴⁵⁶⁷⁸⁹')
OPERATIONS = set('+-*/×·÷−–')
RIGHT_NUMBER = re.compile(r'\s*(-?\d+(?:[.,]\d+)?(?:/\d+)?)(?![\d.,/⁰¹²³⁴⁵⁶⁷⁸⁹^<])')
QUALIFIED = re.compile(r'^[\s(,;—-]*(?:з|зі|і|та|ціл|ост|залиш|неповн)', re.I)

def normalize_line(line):
    line = line.replace('**', '  ').replace('__', '  ').replace('\\times', '×     ').replace('\\cdot', '·    ')
    line = re.sub(r'(?<=\d),(?=\d)', '.', line)
    line = re.sub(r'(?<=\d) : (?=\d)', ' ÷ ', line)
    return re.sub(r'(?<=\d):(?=\d)', '÷', line)

def left_expression(segment):
    i = len(segment)
    while i > 0 and segment[i - 1] in ALLOWED:
        i -= 1
    expression = segment[i:].strip()
    expression = re.sub(r'^\d+[.)]\s+', '', expression)
    expression = re.sub(r'^[-*•]\s+', '', expression)
    return expression if expression.count('(') == expression.count(')') else ''

def find_equalities(text):
    found = []
    position = 0
    for raw_line in text.splitlines(keepends=True):
        line = normalize_line(raw_line)
        signs = [m.start() for m in re.finditer('=', line)]
        bounds = [-1] + signs + [len(line)]

        for k in range(1, len(bounds) - 1):
            left = line[bounds[k - 1] + 1:bounds[k]]
            right = line[bounds[k] + 1:bounds[k + 1]]
            expression = left_expression(left)

            if not expression or not any(c in OPERATIONS for c in expression[1:]) \
                    or not (expression[0].isdigit() or expression[0] in '(-−'):
                continue
            number = RIGHT_NUMBER.match(right)
            if not number:
                continue
            tail = right[number.end():].lstrip()
            if QUALIFIED.match(right[number.end():]):
                continue
            if tail[:1] in OPERATIONS or tail[:1] in ('×', ':', '^'):
                continue
            if re.match(r'\d+\s*/\s*\d+', tail):
                continue
            start = position + bounds[k] + 1
            found.append(dict(expr=expression, rhs=number.group(1), start=start + number.start(1), end=start + number.end(1)))
        position += len(raw_line)
    return found

def is_terminating(value):
    d = value.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1

def judge(equality):
    expression = re.sub(r'(\d+(?:\.\d+)?)\s*/\s*(\d+)', r'(\1/\2)', equality['expr'])
    try:
        value = calculate(expression)
    except Exception:
        return 'unparsed', None
    written = Fraction(equality['rhs'].replace(',', '.'))
    if value == written:
        return 'ok', value
    if '.' in equality['rhs'] or ',' in equality['rhs']:
        digits = len(re.split('[.,]', equality['rhs'])[1])
        if not is_terminating(value) and abs(value - written) <= Fraction(1, 2 * 10 ** digits):
            return 'rounded', value
    return 'mismatch', value

def write_value(value, written):
    if value.denominator == 1:
        return str(value.numerator)
    if is_terminating(value):
        n, d = value.numerator, value.denominator
        k = 0
        while (10 ** k) % d:
            k += 1
        digits = str(abs(n) * (10 ** k // d)).zfill(k + 1)
        result = ('-' if n < 0 else '') + digits[:-k] + '.' + digits[-k:]
        return result.replace('.', ',') if ',' in written else result
    return f'{value.numerator}/{value.denominator}'

def first_mismatch(text, start=0):
    stats = dict(equalities=0, ok=0, rounded=0, unparsed=0, mismatch=0)
    for equality in find_equalities(text):
        if equality['start'] < start:
            continue
        verdict, value = judge(equality)
        stats['equalities'] += 1
        stats[verdict] += 1
        if verdict == 'mismatch':
            return equality, value, stats
    return None, None, stats


def tool_answer(model, make_prompt, comparisons=False, fallback=None):
    fallback = fallback or {}

    def convert(task, out):
        prediction, status, expression, answer_format, error = run_tool(out['raw_output'], comparisons)
        row = dict(first_output=out['raw_output'], first_status=status, first_prediction=prediction or '', first_error=error, expression=expression,
                   answer_format=answer_format, retry_output='', retry_status='', retry_prediction='',
                   retry_error='', retry_tokens=0, source='calculator')

        if status != 'ok':
            again = model.generate([model.render(retry_prompt(make_prompt(task), out['raw_output'], error))])[0]
            p2, s2, e2, f2, err2 = run_tool(again['raw_output'], comparisons)
            row.update(retry_output=again['raw_output'], retry_status=s2, retry_prediction=p2 or '',
                       retry_error=err2, retry_tokens=again['generated_tokens'], source='retry')
            if s2 == 'ok':
                prediction, status = p2, s2
                row.update(expression=e2, answer_format=f2)

        if status != 'ok':
            prediction = fallback.get(task['id'], '')
            row['source'] = 'fallback' if prediction else 'failed'
        row['prediction'] = prediction or ''
        return row
    return convert

def calculator_check(model, tasks, greedy, path, make_prompt, max_fixes=3):
    path = Path(path)
    greedy = greedy.set_index('id').reindex(tasks.id)
    statements = tasks.set_index('id').statement
    rows = read_csv(path).to_dict('records') if path.exists() else []
    assert [r['id'] for r in rows] == tasks.id.tolist()[:len(rows)], f'saved rows do not match tasks: {path.name}'

    for task_id in tqdm(tasks.id[len(rows):], desc=path.stem, disable=len(rows) == len(tasks)):
        text, hit = greedy.raw_output[task_id], greedy.hit_token_limit[task_id] == 'True'
        equality, value, stats = first_mismatch(text)
        fixes, extra_tokens = [], 0

        while equality is not None and len(fixes) < max_fixes:
            fixed = write_value(value, equality['rhs'])
            prefix = text[:equality['start']] + fixed
            fixes.append(dict(expression=equality['expr'], model_value=equality['rhs'], calculator_value=fixed))
            budget = max(64, 512 - len(model.tokenizer(prefix, add_special_tokens=False)['input_ids']))
            out = model.generate([model.render(make_prompt(statements[task_id])) + prefix], budget)[0]
            text, hit = prefix + out['raw_output'], out['hit_token_limit']
            extra_tokens += out['generated_tokens']
            equality, value, _ = first_mismatch(text, len(prefix))

        rows.append(dict(id=task_id, equalities=stats['equalities'], corrections=len(fixes),
            unresolved=equality is not None, correction_log=json.dumps(fixes, ensure_ascii=False),
            original_prediction=greedy.prediction[task_id], raw_output=text, hit_token_limit=hit,
            extra_tokens=extra_tokens, prediction=extract_answer(text, hit) or ''))
        save_csv(pd.DataFrame(rows), path)
    return read_csv(path)

def reparse_tool(frame, fallback):
    rows = []
    for row in frame.itertuples(index=False):
        prediction, status, *_ = run_tool(row.first_output)
        source = 'calculator'
        if status != 'ok' and row.retry_output:
            prediction, status, *_ = run_tool(row.retry_output)
            source = 'retry'
        if status != 'ok':
            prediction = fallback.get(row.id, '')
            source = 'few_shot' if prediction else 'failed'
        rows.append(dict(id=row.id, first_prediction=run_tool(row.first_output)[0] or '',
                         prediction=prediction or '', source=source))
    return pd.DataFrame(rows)

MAX_CALLS = 15
REVIEW_MAX_NEW = 256
TOOL_MESSAGE = ("Результати калькулятора для виразів із твого розв'язку:\n{results}\n\n"
    "Порівняй ці результати зі своїми обчисленнями. Якщо знайдеш помилку, виправ розв'язок. "
    "Запиши повний остаточний розв'язок. Останній рядок обов'язково: Відповідь: <число>")

def _expression(fragment):
    e = re.sub(r'^\d+[.)]\s+', '', fragment.strip())
    e = re.sub(r'^[-*•]\s+', '', e).strip()
    if not e or e.count('(') != e.count(')') or not (e[0].isdigit() or e[0] in '(-−'):
        return ''
    if not any(c in OPERATIONS for c in e[1:]) or re.fullmatch(r'\d+\s*/\s*\d+', e):
        return ''
    return e

def expressions(text):
    found, seen = [], set()
    for raw in str(text).splitlines():
        line = normalize_line(raw)
        comma = re.search(r'\d,\d', raw) is not None
        bounds = [-1] + [m.start() for m in re.finditer('=', line)] + [len(line)]

        if len(bounds) < 3:
            continue

        for k in range(len(bounds) - 1):
            lo, hi = bounds[k] + 1, bounds[k + 1]
            part = line[lo:hi]
            if k == 0:
                i = len(part)
                while i > 0 and part[i - 1] in ALLOWED:
                    i -= 1
                start, end = lo + i, hi
            else:
                j = 0
                while j < len(part) and part[j] in ALLOWED:
                    j += 1
                start, end = lo, lo + j
            normalized = _expression(line[start:end])
            if normalized and normalized not in seen:
                seen.add(normalized)
                found.append((raw[start:end].strip(), normalized, comma))
    return found

def calculator_calls(text):
    calls = []
    for shown, normalized, comma in expressions(text):
        wrapped = re.sub(r'(\d+(?:\.\d+)?)\s*/\s*(\d+)', r'(\1/\2)', normalized)
        try:
            value = calculate(wrapped)
        except Exception:
            continue
        calls.append(dict(expression=shown, result=write_value(value, ',' if comma else '.')))
        if len(calls) == MAX_CALLS:
            break
    return calls

def tool_message(calls):
    return TOOL_MESSAGE.format(results='\n'.join(f"{c['expression']} = {c['result']}" for c in calls))

def render_chat(model, messages):
    if getattr(model.processor, 'chat_template', None):
        messages = [{'role': m['role'], 'content': [{'type': 'text', 'text': m['content']}]} for m in messages]
        return model.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return model.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def drop_generation_cache(weights):
    obj, seen = weights, set()
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        if '_cache' in vars(obj):
            del obj._cache
        obj = getattr(obj, 'base_model', None) or getattr(obj, 'model', None)

def review(model, tasks, first, path, make_prompt, batch_size=16, max_new=REVIEW_MAX_NEW):
    path = Path(path)
    first = first.set_index('id').reindex(tasks.id)
    assert first.raw_output.notna().all(), 'first answers are missing for some tasks'
    statements = tasks.set_index('id').statement
    rows = read_csv(path).to_dict('records') if path.exists() else []
    assert [r['id'] for r in rows] == tasks.id.tolist()[:len(rows)], f'saved rows do not match tasks: {path.name}'

    def conversation(task_id, calls):
        return [{'role': 'user', 'content': make_prompt(statements[task_id])},
                {'role': 'assistant', 'content': first.raw_output[task_id]},
                {'role': 'user', 'content': tool_message(calls)}]

    for row in rows:
        calls = json.loads(row['calculator_calls'])
        if calls:
            assert row['prompt_sha256'] == text_sha256(render_chat(model, conversation(row['id'], calls))), \
                f'saved row was made with another conversation: {path.name}'

    bar = tqdm(total=len(tasks), initial=len(rows), desc=path.stem)
    while len(rows) < len(tasks):
        chunk = tasks.id.iloc[len(rows):len(rows) + batch_size].tolist()
        calls = {task_id: calculator_calls(first.raw_output[task_id]) for task_id in chunk}
        asked = [task_id for task_id in chunk if calls[task_id]]
        texts = [render_chat(model, conversation(task_id, calls[task_id])) for task_id in asked]
        try:
            if asked:
                drop_generation_cache(model.weights)
            outputs = dict(zip(asked, model.generate(texts, max_new))) if asked else {}
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            free_memory()
            continue

        for task_id in chunk:
            first_prediction = extract_answer(first.raw_output[task_id], first.hit_token_limit[task_id] == 'True') or ''
            row = dict(id=task_id, first_output=first.raw_output[task_id], first_prediction=first_prediction,
                calculator_calls=json.dumps(calls[task_id], ensure_ascii=False), tool_message='',
                prompt_sha256='', review_output='', review_tokens=0, review_hit_limit=False,
                review_prediction='', prediction=first_prediction, source='no_calculator_call')
            if task_id in outputs:
                out = outputs[task_id]
                review_prediction = extract_answer(out['raw_output'], out['hit_token_limit']) or ''
                row.update(tool_message=tool_message(calls[task_id]),
                           prompt_sha256=text_sha256(texts[asked.index(task_id)]),
                           review_output=out['raw_output'], review_tokens=out['generated_tokens'],
                           review_hit_limit=out['hit_token_limit'], review_prediction=review_prediction)
                row.update(prediction=review_prediction or first_prediction,
                           source='review' if review_prediction else 'review_without_answer')
            rows.append(row)
        save_csv(pd.DataFrame(rows), path)
        bar.update(len(chunk))
    bar.close()
    return read_csv(path)

def mismatch_stats(frame):
    flags = frame.first_output.map(lambda text: first_mismatch(str(text))[0] is not None)
    return int(flags.sum())
