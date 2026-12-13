import math
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from .calculator import calculate
from .evaluation import normalize_answer

def frac(x):
    return x if isinstance(x, Fraction) else Fraction(str(x))

def is_terminating(x):
    d = frac(x).denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1

def dot(x):
    x = frac(x)
    if x.denominator == 1:
        return str(x.numerator)
    if not is_terminating(x):
        return f'{x.numerator}/{x.denominator}'
    k = 0
    while (x * 10 ** k).denominator != 1:
        k += 1
    n = abs(x.numerator * 10 ** k // x.denominator)
    s = str(n).zfill(k + 1)
    return ('-' if x < 0 else '') + s[:-k] + '.' + s[-k:]

def uk(x):
    return dot(x).replace('.', ',')

def answer_of(x, kind='auto'):
    x = frac(x)
    if kind == 'fraction' and x.denominator != 1:
        return f'{x.numerator}/{x.denominator}'
    return normalize_answer(dot(x))

def plural(n, one, few, many):
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many

def tool_result(value):
    value = frac(value)
    if value.denominator == 1 or not is_terminating(value):
        return dot(value)
    return f'{dot(value)} = {value.numerator}/{value.denominator}'

def calc_expression(expr):
    e = expr.replace('×', '*').replace('·', '*').replace('÷', '/').replace('−', '-').replace('–', '-')
    e = re.sub(r'(?<=\d),(?=\d)', '.', e)
    e = re.sub(r'(?<=[\d)\s]):(?=[\s\d(])', '/', e)
    return e

def run_calculator(expr):
    try:
        value = calculate(calc_expression(expr), comparisons=True)
    except Exception as error:
        return f'помилка: {str(error)[:80]}', None
    return tool_result(value), value

@dataclass
class Step:
    note: str = ''
    expr: str = ''
    value: Fraction = None
    shown: str = ''
    calc: bool = True
    calc_expr: str = ''

@dataclass
class Task:
    skill: str
    statement: str
    answer: str
    steps: list
    final_note: str = ''
    errors: list = field(default_factory=list)

def line(step):
    if not step.expr:
        return step.note
    shown = step.shown or uk(step.value)
    prefix = (step.note + ': ') if step.note else ''
    return f'{prefix}{step.expr} = {shown}'

def plain_solution(task, steps=None, answer=None):
    steps = task.steps if steps is None else steps
    body = [line(s) for s in steps]
    if task.final_note:
        body.append(task.final_note)
    return '\n'.join(body + [f'Відповідь: {task.answer if answer is None else answer}'])

def tool_solution(task):
    body = []
    for s in task.steps:
        if not s.expr:
            body.append(s.note)
            continue
        if not s.calc:
            body.append(line(s))
            continue
        expr = s.calc_expr or s.expr
        result, value = run_calculator(expr)
        assert value is not None and value == s.value, (task.skill, expr, result, s.value)
        prefix = (s.note + ': ') if s.note else ''
        body.append(f'{prefix}<calc>{expr}</calc><result>{result}</result>')
    if task.final_note:
        body.append(task.final_note)
    return '\n'.join(body + [f'Відповідь: {task.answer}'])

def verify_task(task):
    assert normalize_answer(task.answer) == task.answer, (task.skill, task.answer)
    numeric = [s for s in task.steps if s.expr]
    for s in numeric:
        value = calculate(calc_expression(s.calc_expr or s.expr), comparisons=True)
        assert value == s.value, (task.skill, s.expr, value, s.value)
    for _, wrong_steps, wrong in task.errors:
        assert normalize_answer(wrong) == wrong and wrong != task.answer, (task.skill, wrong, task.answer)
    return True

def S(note='', expr='', value=None, **kw):
    return Step(note, expr, None if value is None else frac(value), **kw)

def g_avg(r):
    k = r.choice([3, 3, 3, 4, 4, 5])
    while True:
        xs = [r.randint(3, 65) for _ in range(k)]
        if sum(xs) % k == 0:
            break

    total, mean = sum(xs), sum(xs) // k
    contexts = [(lambda v: f"Знайди середнє арифметичне чисел {', '.join(map(str, v[:-1]))} і {v[-1]}."),
        (lambda v: f"Протягом кількох днів вимірювали довжину тіні дерева: {', '.join(f'{x} см' for x in v)}. Знайди середню довжину тіні в сантиметрах."),
        (lambda v: f"Температура повітря протягом кількох днів: {', '.join(f'{x} °C' for x in v)}. Знайди середню температуру в градусах Цельсія."),
        (lambda v: f"У кількох відрах було води: {', '.join(f'{x} л' for x in v)}. Скільки літрів води в середньому було в одному відрі?"),
        (lambda v: f"Маси кількох кавунів: {', '.join(f'{x} кг' for x in v)}. Знайди середню масу кавуна в кілограмах."),
        (lambda v: f"За кілька тижнів бібліотека видала {', '.join(map(str, v[:-1]))} і {v[-1]} книжок. Скільки книжок у середньому видавали за тиждень?"),]
    statement = r.choice(contexts)(xs)
    steps = [S('Сума', ' + '.join(map(str, xs)), total), S(f'Ділимо на кількість чисел ({k})', f'{total} : {k}', mean)]
    errors = [('forgot_divide', steps[:1], str(total)), ('divide_by_count_minus_one', [steps[0], S('', f'{total} : {k - 1}', Fraction(total, k - 1))],
        answer_of(Fraction(total, k - 1), 'fraction'))]
    return Task('AVG', statement, str(mean), steps, errors=[e for e in errors if e[2] != str(mean)])

def g_dadd(r):
    a, b = Fraction(r.randint(10, 99), 10), Fraction(r.randint(10, 99), 10)
    s = a + b
    statement = r.choice([f'Обчисли: {uk(a)} + {uk(b)}', f'Знайди суму чисел {uk(a)} і {uk(b)}.'])
    errors = []
    ta, tb = (a * 10) % 10, (b * 10) % 10
    if ta + tb >= 10:
        wrong = int(a) + int(b) + Fraction(int(ta + tb), 100)
        errors.append(('tenths_as_hundredths', [S('', f'{uk(a)} + {uk(b)}', wrong)], answer_of(wrong)))
    return Task('D-ADD', statement, answer_of(s), [S('', f'{uk(a)} + {uk(b)}', s)], errors=errors)

def g_dsub(r):
    while True:
        a, b = Fraction(r.randint(354, 3083), 100), Fraction(r.randint(11, 275), 10)
        if a > b and a % Fraction(1, 10) != 0:
            break
    d = a - b
    statement = r.choice([f'Обчисли: {uk(a)} - {uk(b)}', f'Знайди різницю чисел {uk(a)} і {uk(b)}.'])
    errors = []
    fa, fb = int((a * 100) % 100), int((b * 10) % 10)
    if fa - fb >= 0 and int(a) - int(b) >= 0:
        wrong = int(a) - int(b) + Fraction(fa - fb, 100)
        if wrong != d:
            errors.append(('fraction_digits_as_integers', [S('', f'{uk(a)} - {uk(b)}', wrong)], answer_of(wrong)))
    return Task('D-SUB', statement, answer_of(d), [S('', f'{uk(a)} - {uk(b)}', d)], errors=errors)

def g_dmul10(r):
    m = r.choice([10, 100, 1000])
    divide = r.random() < 0.45
    if divide and r.random() < 0.2:
        a = Fraction(r.randint(11, 999))
    else:
        a = Fraction(r.randint(1001, 99999), 10 ** r.choice([1, 2, 3]))

    op = ':' if divide else '×'
    value = a / m if divide else a * m
    kind = 'fraction' if divide and a.denominator == 1 and value.denominator != 1 else 'auto'
    statement = f'Обчисли: {uk(a)} {op} {m}'
    note = ('Ділимо на ' if divide else 'Множимо на ') + f'{m}: кома переноситься на {len(str(m)) - 1} ' + \
        plural(len(str(m)) - 1, 'знак', 'знаки', 'знаків') + (' ліворуч' if divide else ' праворуч')
    steps = [S(note), S('', f'{uk(a)} {op} {m}', value, shown=(f'{value.numerator}/{value.denominator}' if kind == 'fraction' else ''))]
    wrong_dir = a * m if divide else a / m
    short = a / (m // 10) if divide else a * (m // 10)
    errors = [('wrong_direction', [S('', f'{uk(a)} {op} {m}', wrong_dir)], answer_of(wrong_dir, kind)),
        ('one_place_short', [S('', f'{uk(a)} {op} {m}', short)], answer_of(short, kind))]
    return Task('D-MUL10', statement, answer_of(value, kind), steps, errors=errors)

def g_eqaddsub(r):
    x, b = r.randint(6, 720), r.randint(8, 720)
    form = r.randrange(4)

    if form == 0:
        st, steps, wrong = f'x + {b} = {x + b}', [S('Невідомий доданок', f'{x + b} - {b}', x)], ('add_instead', x + 2 * b)
    elif form == 1:
        st, steps, wrong = f'{b} + x = {x + b}', [S('Невідомий доданок', f'{x + b} - {b}', x)], ('add_instead', x + 2 * b)
    elif form == 2:
        st, steps, wrong = f'x - {b} = {x}', [S('Невідоме зменшуване', f'{x} + {b}', x + b)], ('subtract_instead', abs(x - b))
        x = x + b
    else:
        a = x + b
        st, steps, wrong = f'{a} - x = {b}', [S("Невідоме від'ємник", f'{a} - {b}', x)], ('add_instead', a + b)

    statement = f"Розв'яжи рівняння: {st}"
    errors = [(wrong[0], [S('', '', None)][:0] + [S('', f'{wrong[1]}', wrong[1])], str(wrong[1]))] if wrong[1] != x else []
    errors = [(e, [S(f'Неправильна обернена дія, отримано {w}')], w) for e, _, w in errors]
    return Task('EQ-ADD-SUB', statement, str(x), steps + [S(f'Перевірка: підставляємо x = {x}')], errors=errors)

def g_eqmul(r):
    form = r.randrange(4)
    a, x = r.randint(2, 25), r.randint(2, 99)
    if form == 0:
        st, steps = f'x × {a} = {a * x}', [S('Невідомий множник', f'{a * x} : {a}', x)]
        errors = [('multiply_instead', a * a * x)]
    elif form == 1:
        st, steps = f'{a} × x = {a * x}', [S('Невідомий множник', f'{a * x} : {a}', x)]
        errors = [('multiply_instead', a * a * x)]
    elif form == 2:
        st, steps = f'x : {a} = {x}', [S('Невідоме ділене', f'{x} · {a}', x * a)]
        errors = [('divide_instead', Fraction(x, a))]
        x = x * a
    else:
        q = x
        x = a
        st, steps = f'{a * q} : x = {q}', [S('Невідомий дільник', f'{a * q} : {q}', a)]
        errors = [('multiply_instead', a * q * q), ('divisor_swapped', Fraction(q, a * q))]
    statement = f"Розв'яжи рівняння: {st}"
    errs = [(e, [S('Обрано неправильну дію')], answer_of(w, 'fraction')) for e, w in errors if frac(w) != x]
    return Task('EQ-MUL', statement, str(x), steps, errors=errs)

def g_fmixed(r):
    d = r.randint(2, 11)
    while True:
        n = r.randint(d + 1, 120)
        if n % d:
            break
    q, rem = divmod(n, d)
    steps = [S(f'{n} : {d} = {q} (остача {rem})'), S(f'Мішане число: {q} {rem}/{d}')]

    if r.random() < 0.5:
        statement = f'Виділи цілу частину неправильного дробу {n}/{d}.'
        answer = str(q)
        errors = [('remainder_as_whole', str(rem)), ('round_up_whole', str(q + 1))]
    else:
        statement = f'Запиши неправильний дріб {n}/{d} мішаним числом. Яка в нього дробова частина?'
        answer = answer_of(Fraction(rem, d), 'fraction')
        errors = [('remainder_only', str(rem)), ('whole_over_denominator', answer_of(Fraction(q, d), 'fraction'))]

    steps[0] = S('Ділимо чисельник на знаменник', f'{n} : {d}', Fraction(n, d), shown=f'{q} (остача {rem})', calc=False)
    steps.insert(1, S('Остача', f'{n} - {q} · {d}', rem))
    errs = [(e, [S('Цілу та дробову частини визначено неправильно')], w) for e, w in errors if w != answer]
    return Task('F-MIXED', statement, answer, steps, errors=errs)

def g_freduce(r):
    while True:
        g = r.randint(2, 15)
        a, b = r.randint(1, 16), r.randint(2, 20)
        if a < b and math.gcd(a, b) == 1 and 6 <= a * g <= 120 and b * g <= 240:
            break
    n, d = a * g, b * g
    steps = [S('НСД', f'НСД({n}, {d})', g, calc_expr=f'gcd({n}, {d})'),
             S('Чисельник', f'{n} : {g}', a), S('Знаменник', f'{d} : {g}', b)]
    kind = r.randrange(3)

    if kind == 0:
        statement, answer, steps = f'На яке найбільше число можна скоротити дріб {n}/{d}?', str(g), steps[:1]
        errors = [('partial_reduce', str(min(k for k in range(2, g + 1) if g % k == 0)))] if g > 3 and any(g % k == 0 for k in range(2, g)) else []
    elif kind == 1:
        statement, answer = f'Скороти дріб {n}/{d} повністю. Який чисельник має скорочений дріб?', str(a)
        errors = [('asked_other_part', str(b))]
    else:
        statement, answer = f'Скороти дріб {n}/{d} повністю. Який знаменник має скорочений дріб?', str(b)
        errors = [('asked_other_part', str(a))]

    errs = [(e, [S('Дріб скорочено неправильно')], w) for e, w in errors if w != answer]
    return Task('F-REDUCE', statement, answer, steps, final_note=f'{n}/{d} = {a}/{b}' if kind else '', errors=errs)

def g_garea(r):
    a = r.randint(3, 30)
    unit = r.choice(['см', 'м', 'дм', 'мм', 'км'])
    obj = r.choice(['квадрата', 'квадрата', 'квадратної ділянки', 'квадратного аркуша', 'квадратної кімнати'])
    statement = f'Площа {obj} дорівнює {a * a} {unit}². Знайди довжину сторони.'
    steps = [S('Сторона — число, яке при множенні на себе дає площу', f'√{a * a}', a, calc_expr=f'sqrt({a * a})'), S('Перевірка', f'{a} · {a}', a * a)]
    errors = [('divide_by_two', [S('', f'{a * a} : 2', Fraction(a * a, 2))], answer_of(Fraction(a * a, 2), 'fraction')),
        ('perimeter_confusion', [S('', f'{a * a} : 4', Fraction(a * a, 4))], answer_of(Fraction(a * a, 4), 'fraction'))]
    return Task('G-AREA', statement, str(a), steps, errors=[e for e in errors if e[2] != str(a)])

def g_gperim(r):
    a = r.randint(3, 70)
    unit = r.choice(['см', 'м', 'дм', 'мм', 'км'])
    obj = r.choice(['квадрата', 'квадрата', 'квадратної ділянки', 'квадратної клумби'])
    statement = f'Периметр {obj} дорівнює {4 * a} {unit}. Знайди довжину сторони.'
    steps = [S('У квадрата 4 рівні сторони', f'{4 * a} : 4', a)]
    errors = [('divide_by_two', [S('', f'{4 * a} : 2', 2 * a)], str(2 * a)), ('three_sides', [S('', f'{4 * a} : 3', Fraction(4 * a, 3))], answer_of(Fraction(4 * a, 3), 'fraction'))]
    return Task('G-PERIM', statement, str(a), steps, errors=errors)

def g_gvol(r):
    unit = r.choice(['см', 'дм', 'м'])
    kind = r.randrange(3)

    if kind == 0:
        base, h = r.randint(3, 120), r.randint(2, 12)
        statement = f"Об'єм прямокутного паралелепіпеда дорівнює {base * h} {unit}³, площа його основи {base} {unit}². Знайди висоту."
        steps = [S('Висота = обʼєм : площа основи', f'{base * h} : {base}', h)]
        errors = [('multiply_instead', str(base * h * base)), ('subtract_instead', str(base * h - base))]
        answer = h
    elif kind == 1:
        a = r.randint(2, 12)
        statement = f"Знайди об'єм куба з ребром {a} {unit}."
        steps = [S("Об'єм куба", f'{a} · {a} · {a}', a ** 3)]
        errors = [('triple_edge', str(3 * a)), ('forgot_third_factor', str(a * a))]
        answer = a ** 3
    else:
        l, w, h = r.randint(2, 12), r.randint(2, 12), r.randint(2, 12)
        obj = r.choice(['Ящик', 'Контейнер', 'Басейн', 'Акваріум'])
        statement = f"{obj} має форму прямокутного паралелепіпеда з довжиною {l} {unit}, шириною {w} {unit} і висотою {h} {unit}. Знайди його об'єм."
        steps = [S("Об'єм = довжина · ширина · висота", f'{l} · {w} · {h}', l * w * h)]
        errors = [('edges_total', str(l + w + h)), ('forgot_height', str(l * w))]
        answer = l * w * h
    errs = [(e, [S('Використано неправильну формулу')], w) for e, w in errors if w != str(answer)]
    return Task('G-VOL', statement, str(answer), steps, errors=errs)

MOVERS = [('Потяг', 'рухається', 'км/год', 'км', 'год', 'годин'), ('Автомобіль', 'їде', 'км/год', 'км', 'год', 'годин'),
    ('Велосипедист', 'їде', 'км/год', 'км', 'год', 'годин'), ('Катер', 'пливе', 'км/год', 'км', 'год', 'годин'),
    ('Літак', 'летить', 'км/год', 'км', 'год', 'годин'), ('Пішохід', 'іде', 'м/хв', 'м', 'хв', 'хвилин'),
    ('Бігун', 'біжить', 'м/с', 'м', 'с', 'секунд'), ('Електричка', 'рухається', 'км/год', 'км', 'год', 'годин'),
    ('Яхта', 'пливе', 'км/год', 'км', 'год', 'годин')]
PAIRS = [('два катери', 'вирушили', 'км/год', 'км', 'год'), ('два пішоходи', 'вийшли', 'м/хв', 'м', 'хв'),
    ('два бігуни', 'побігли', 'м/с', 'м', 'с'), ('два велосипедисти', 'виїхали', 'км/год', 'км', 'год'), ('два автомобілі', 'виїхали', 'км/год', 'км', 'год')]

def g_motion(r):
    kind = r.randrange(4)
    if kind < 3:
        who, verb, vu, su, tu, tname = r.choice(MOVERS)
        v = r.randint(3, 95) if vu != 'км/год' or who not in ('Літак',) else r.randint(150, 900)
        t = r.randint(2, 19)
        s = v * t
        if kind == 0:
            statement = f'{who} {verb} рівномірно й долає {s} {su} за {t} {tu}. Знайди швидкість руху в {vu}.'
            steps, answer = [S('Швидкість = шлях : час', f'{s} : {t}', v)], v
            errors = [('multiply_instead', str(s * t))]
        elif kind == 1:
            statement = f'{who} {verb} зі сталою швидкістю {v} {vu}. Весь шлях становить {s} {su}. Скільки {tname} триває рух?'
            steps, answer = [S('Час = шлях : швидкість', f'{s} : {v}', t)], t
            errors = [('multiply_instead', str(s * v))]
        else:
            statement = f'{who} {verb} зі сталою швидкістю {v} {vu}. Яку відстань подолано за {t} {tu}? Відповідь дай у {su}.'
            steps, answer = [S('Шлях = швидкість · час', f'{v} · {t}', s)], s
            errors = [('add_instead', str(v + t)), ('divide_instead', answer_of(Fraction(v, t), 'fraction'))]

    else:
        who, verb, vu, su, tu = r.choice(PAIRS)
        v1, v2, t = r.randint(3, 60), r.randint(3, 60), r.randint(2, 19)
        statement = (f'Назустріч одне одному одночасно {verb} {who}. Швидкість першого {v1} {vu}, швидкість другого {v2} {vu}. '
                     f'Вони зустрілися через {t} {tu}. Яка була початкова відстань між ними, у {su}?')
        steps = [S('Швидкість зближення', f'{v1} + {v2}', v1 + v2), S('Відстань', f'{v1 + v2} · {t}', (v1 + v2) * t)]
        answer = (v1 + v2) * t
        errors = [('forgot_time', str(v1 + v2)), ('one_object', str(v1 * t))]
    errs = [(e, [S('Обрано неправильну дію')], w) for e, w in errors if w != str(answer)]
    return Task('MOTION', statement, str(answer), steps, errors=errs)

def g_naddmulti(r):
    a, b = r.randint(120, 899), r.randint(120, 899)
    statement = r.choice([f'Обчисли: {a} + {b}', f'Обчисли: {a} + {b}', f'Знайди суму чисел {a} і {b}.'])
    wrong = int(''.join(str((int(x) + int(y)) % 10) for x, y in zip(str(a).zfill(4), str(b).zfill(4))).lstrip('0') or '0')
    errors = [('forget_carry', [S('', f'{a} + {b}', wrong)], str(wrong))] if wrong != a + b else []
    return Task('N-ADD-MULTI', statement, str(a + b), [S('', f'{a} + {b}', a + b)], errors=errors)

def g_nsubmulti(r):
    a = r.randint(214, 990)
    b = r.randint(100, a - 1)
    statement = r.choice([f'Обчисли: {a} - {b}', f'Обчисли: {a} - {b}', f'Знайди різницю чисел {a} і {b}.'])
    da, db = str(a), str(b).zfill(len(str(a)))
    wrong = int(''.join(str(abs(int(x) - int(y))) for x, y in zip(da, db)))
    errors = [('smaller_from_larger', [S('', f'{a} - {b}', wrong)], str(wrong))] if wrong != a - b else []
    return Task('N-SUB-MULTI', statement, str(a - b), [S('', f'{a} - {b}', a - b)], errors=errors)

def g_ndivmulti(r):
    d = r.randint(2, 9)
    digits = r.choice([3, 4, 4, 5])
    q = int(''.join(r.choice('1234567890' if i else '123456789') for i in range(digits - 1)) + str(r.randint(0, 9)))
    if r.random() < 0.5:
        s = list(str(q))
        s[r.randrange(1, len(s))] = '0'
        q = int(''.join(s))
    n = q * d
    statement = f'Обчисли: {n} : {d}'
    wrong = int(str(q).replace('0', '') or '0')
    errors = [('skip_zero', [S('', f'{n} : {d}', wrong)], str(wrong))] if wrong != q else []
    steps = [S('', f'{n} : {d}', q), S('Перевірка', f'{q} · {d}', n)]
    return Task('N-DIV-MULTI', statement, str(q), steps, errors=errors)

def g_ndivrem(r):
    d = r.randint(3, 12)
    n = r.randint(d + 1, 310)
    while n % d == 0:
        n = r.randint(d + 1, 310)
    q, rem = divmod(n, d)
    steps = [S('Неповна частка', f'{n} // {d}', q, shown=str(q), calc_expr=f'{n} // {d}'),
             S('Остача', f'{n} - {q} · {d}', rem)]
    if r.random() < 0.5:
        statement, answer, errors = f'Знайди неповну частку від ділення {n} на {d}.', q, [('remainder_instead', rem), ('round_up_quotient', q + 1)]
    else:
        statement, answer, errors = f'Знайди остачу від ділення {n} на {d}.', rem, [('quotient_instead', q)]
    steps[0] = S(f'{n} : {d} = {q} (остача {rem}), бо', f'{q} · {d} + {rem}', n)
    errs = [(e, [S('Переплутано неповну частку й остачу')], str(w)) for e, w in errors if w != answer]
    return Task('N-DIVREM', statement, str(answer), steps, errors=errs)

def g_ndivtest(r):
    d = r.choice([2, 3, 5, 9, 10, 9, 3])
    nums = []
    target = r.randint(1, 6)
    while len(nums) < 8:
        x = r.randint(100, 999)
        want = len([y for y in nums if y % d == 0]) < target and r.random() < 0.6
        if (x % d == 0) == want or r.random() < 0.15:
            nums.append(x)
    count = sum(x % d == 0 for x in nums)
    statement = f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?"
    steps = []
    for x in nums:
        if d in (3, 9):
            s = sum(map(int, str(x)))
            steps.append(S(f'{x}: сума цифр {s}' + (f', ділиться на {d}' if s % d == 0 else f', не ділиться на {d}')))
        else:
            steps.append(S(f'{x}: остання цифра {x % 10}' + (f', ділиться на {d}' if x % d == 0 else f', не ділиться на {d}')))
    check = ' + '.join(f'({x} % {d} == 0)' for x in nums)
    steps.append(S(f"Діляться: {', '.join(str(x) for x in nums if x % d == 0) or 'жодне'}"))
    steps.append(S('Кількість', ' + '.join(['1'] * count) or '0', count, calc_expr=check))
    errors = []
    if d in (2, 5, 10):
        wrong = sum(sum(map(int, str(x))) % d == 0 for x in nums)
        if wrong != count:
            errors.append(('digit_sum_rule', [S('Перевірено суму цифр замість останньої цифри')], str(wrong)))
    else:
        wrong = sum(x % 10 % d == 0 for x in nums)
        if wrong != count:
            errors.append(('last_digit_rule', [S('Перевірено лише останню цифру')], str(wrong)))
    return Task('N-DIVTEST', statement, str(count), steps, errors=errors)

def factor_text(n):
    out, k, m = [], 2, n
    while m > 1:
        while m % k == 0:
            out.append(k)
            m //= k
        k += 1
    return out

def common_product(fx, fy):
    rest, common = list(fy), []
    for p in fx:
        if p in rest:
            rest.remove(p)
            common.append(p)
    return ' · '.join(map(str, common)) if len(common) > 1 else f'{common[0]} · 1'

def lcm_product(fx, fy):
    big, small = (fx, fy) if math.prod(fx) >= math.prod(fy) else (fy, fx)
    rest = list(big)
    extra = []
    for p in small:
        if p in rest:
            rest.remove(p)
        else:
            extra.append(p)
    return ' · '.join(map(str, big + extra)) if extra else f"{' · '.join(map(str, big))} · 1"

def g_ngcd(r):
    while True:
        g = r.randint(2, 30)
        a, b = r.randint(1, 12), r.randint(1, 12)
        if a != b and math.gcd(a, b) == 1 and 8 <= a * g <= 180 and 12 <= b * g <= 180:
            break
    x, y = a * g, b * g
    fx, fy = factor_text(x), factor_text(y)
    steps = [S('', ' · '.join(map(str, fx)), x, shown=str(x), calc=False), S('', ' · '.join(map(str, fy)), y, shown=str(y), calc=False),
             S('НСД — добуток спільних множників', common_product(fx, fy), g, calc_expr=f'gcd({x}, {y})')]
    steps[0] = S(f'{x} = ' + ' · '.join(map(str, fx)))
    steps[1] = S(f'{y} = ' + ' · '.join(map(str, fy)))
    statement = f'Знайди найбільший спільний дільник чисел {x} і {y}.'
    errors = [('lcm_instead', str(x * y // g))]
    small = [k for k in range(2, g) if g % k == 0]
    if small:
        errors.append(('not_greatest', str(small[0])))
    return Task('N-GCD', statement, str(g), steps, errors=[(e, [S('Знайдено не той дільник')], w) for e, w in errors])

def g_nlcm(r):
    while True:
        x, y = r.randint(4, 81), r.randint(4, 81)
        l = x * y // math.gcd(x, y)
        if x != y and math.gcd(x, y) > 1 and l <= 600:
            break
    steps = [S(f'{x} = ' + ' · '.join(map(str, factor_text(x)))), S(f'{y} = ' + ' · '.join(map(str, factor_text(y)))),
             S('НСК — добуток множників більшого розкладу і відсутніх у ньому', lcm_product(factor_text(x), factor_text(y)), l, calc_expr=f'lcm({x}, {y})')]
    statement = f'Знайди найменше спільне кратне чисел {x} і {y}.'
    errors = [('product', str(x * y)), ('gcd_instead', str(math.gcd(x, y)))]
    return Task('N-LCM', statement, str(l), steps, errors=[(e, [S('Знайдено не те число')], w) for e, w in errors if w != str(l)])

def g_nmulmulti(r):
    a = r.randint(27, 499)
    b = r.randint(13, 92)
    statement = r.choice([f'Обчисли: {a} × {b}', f'Обчисли: {a} × {b}', f'Знайди добуток чисел {a} і {b}.'])
    t, u = b // 10 * 10, b % 10
    steps = [S('', f'{a} × {u}', a * u), S('', f'{a} × {t}', a * t), S('', f'{a * u} + {a * t}', a * b)] if u else \
        [S('', f'{a} × {t}', a * t)]
    steps.append(S('Отже', f'{a} × {b}', a * b))
    wrong = a * u + a * (t // 10)
    errors = [('no_shift', [S('', f'{a} × {b}', wrong)], str(wrong))] if u and wrong != a * b else []
    return Task('N-MUL-MULTI', statement, str(a * b), steps, errors=errors)

def g_norder(r):
    b, c = r.randint(3, 19), r.randint(3, 9)
    if r.random() < 0.6:
        a = r.randint(b * c + 1, b * c + 120)
        statement, value, op = f'Обчисли: {a} - {b} × {c}', a - b * c, '-'
        wrong = (a - b) * c
    else:
        a = r.randint(13, 146)
        statement, value, op = f'Обчисли: {a} + {b} × {c}', a + b * c, '+'
        wrong = (a + b) * c
    steps = [S('Спочатку множення', f'{b} × {c}', b * c), S('Потім', f'{a} {op} {b * c}', value)]
    errors = [('left_to_right', [S('', f'{a} {op} {b}', a - b if op == '-' else a + b), S('', f'{a - b if op == "-" else a + b} × {c}', wrong)], str(wrong))]
    return Task('N-ORDER', statement, str(value), steps, errors=[e for e in errors if e[2] != str(value)])

SUP = {2: '²', 3: '³', 4: '⁴', 5: '⁵'}
def g_npower(r):
    e = r.choice([2, 2, 2, 3, 3, 4, 5])
    base = r.randint(2, {2: 20, 3: 12, 4: 6, 5: 4}[e])
    power = base ** e
    kind = r.choice(['', '+', '+', '-'])
    c = r.randint(3, 40)
    if kind == '-' and c >= power:
        kind = '+'
    value = power + c if kind == '+' else power - c if kind == '-' else power
    statement = f'Обчисли: {base}{SUP[e]}' + (f' {kind} {c}' if kind else '')
    steps = [S('', ' · '.join([str(base)] * e), power, calc_expr=f'{base}**{e}')]
    if kind:
        steps.append(S('', f'{power} {kind} {c}', value))
    wrong = base * e + (c if kind == '+' else -c if kind == '-' else 0)
    errors = [('multiply_by_exponent', [S('', f'{base} · {e}', base * e)], str(wrong))] if wrong != value and wrong >= 0 else []
    return Task('N-POWER', statement, str(value), steps, errors=errors)

def g_nround(r):
    place, word = r.choice([(10, 'десятків'), (100, 'сотень'), (1000, 'тисяч')])
    n = r.randint(place * 2 + 1, r.choice([9999, 99999, 999999]))
    while n % place == 0:
        n += 1
    down, up = n // place * place, n // place * place + place
    digit = (n // (place // 10)) % 10
    value = up if digit >= 5 else down
    statement = f'Округли число {n} до {word}.'
    steps = [S(f'Цифра праворуч від розряду {word}: {digit}' + (', це 5 або більше, тому округлюємо вгору' if digit >= 5 else ', це менше за 5, тому округлюємо вниз'))]
    errors = [('cut_off', str(down))] if digit >= 5 else [('always_up', str(up))]
    return Task('N-ROUND', statement, str(value), steps, errors=[(e, [S('Неправильно застосовано правило округлення')], w) for e, w in errors])

def g_ppct(r):
    p = r.choice([5, 10, 20, 25, 40, 50, 60, 75, 20, 60])
    while True:
        whole = r.randint(10, 720)
        if whole * p % 100 == 0:
            break
    part = whole * p // 100
    kind = r.randrange(6)
    if kind == 0:
        statement, answer = f'Знайди {p}% від числа {whole}.', part
        steps = [S('', f'{whole} · {p} : 100', part)]
        errors = [('forgot_hundred', str(whole * p)), ('percent_as_denominator', answer_of(Fraction(whole, p), 'fraction'))]
    elif kind == 1:
        statement, answer = f'Ціна товару {whole} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?', part
        steps = [S('', f'{whole} · {p} : 100', part)]
        errors = [('forgot_hundred', str(whole * p))]
    elif kind == 2:
        statement, answer = f'Довжина маршруту {whole} км. Туристи вже пройшли {p}% маршруту. Скільки кілометрів вони пройшли?', part
        steps = [S('', f'{whole} · {p} : 100', part)]
        errors = [('forgot_hundred', str(whole * p))]
    else:
        statement = [f'Знайди число, якщо його {p}% становлять {part}.',
                     f'Знижка становить {p}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?',
                     f'Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?'][kind - 3]
        answer = whole
        steps = [S('', f'{part} : {p} · 100', whole)]
        errors = [('percent_of_given', answer_of(Fraction(part * p, 100), 'fraction')), ('multiply_by_percent', str(part * p))]
    errs = [(e, [S('Відсотки обчислено неправильно')], w) for e, w in errors if w != str(answer)]
    return Task('P-PCT', statement, str(answer), steps, errors=errs)

LEN = {'мм': 1, 'см': 10, 'дм': 100, 'м': 1000, 'км': 1000000}
LEN_TO = {'мм': 'міліметри', 'см': 'сантиметри', 'дм': 'дециметри', 'м': 'метри', 'км': 'кілометри'}
LEN_IN = {'мм': 'міліметрах', 'см': 'сантиметрах', 'дм': 'дециметрах', 'м': 'метрах', 'км': 'кілометрах'}
MASS = {'г': 1, 'кг': 1000, 'ц': 100000, 'т': 1000000}
MASS_TO = {'г': 'грами', 'кг': 'кілограми', 'ц': 'центнери', 'т': 'тонни'}
MASS_IN = {'г': 'грамах', 'кг': 'кілограмах', 'ц': 'центнерах', 'т': 'тоннах'}
TIME = {'с': 1, 'хв': 60, 'год': 3600}
TIME_TO = {'с': 'секунди', 'хв': 'хвилини', 'год': 'години'}
TIME_IN = {'с': 'секундах', 'хв': 'хвилинах', 'год': 'годинах'}

def units(r, skill, table, to, into, pairs):
    big, small = r.choice(pairs)
    k = table[big] // table[small]
    if r.random() < 0.3:
        a, b = r.randint(1, 60), r.randint(1, k - 1)
        statement = f'Запиши в {into[small]}: {a} {big} {b} {small}.'
        value = a * k + b
        steps = [S(f'1 {big} = {k} {small}'), S('', f'{a} · {k} + {b}', value)]
        errors = [('add_only', str(a + b))]
        if skill == 'U-TIME':
            errors.append(('decimal_system', str(a * 100 + b)))
    elif r.random() < 0.5:
        a = r.randint(2, 60)
        statement, value = f'Переведи {a} {big} у {to[small]}.', a * k
        steps = [S(f'1 {big} = {k} {small}, тому множимо'), S('', f'{a} · {k}', value)]
        errors = [('wrong_direction', answer_of(Fraction(a, k), 'fraction'))]
        if skill != 'U-TIME':
            errors.append(('wrong_zeros', str(a * k // 10)))
    else:
        a = r.randint(2, 60)
        statement, value = f'Переведи {a * k} {small} у {to[big]}.', a
        steps = [S(f'1 {big} = {k} {small}, тому ділимо'), S('', f'{a * k} : {k}', value)]
        errors = [('wrong_direction', str(a * k * k))]
        if skill != 'U-TIME':
            errors.append(('wrong_zeros', str(a * 10)))
    errs = [(e, [S('Неправильно переведено одиниці')], w) for e, w in errors if w != str(value)]
    return Task(skill, statement, str(value), steps, errors=errs)

def g_ulen(r):
    return units(r, 'U-LEN', LEN, LEN_TO, LEN_IN, [('см', 'мм'), ('дм', 'см'), ('м', 'дм'), ('м', 'см'), ('м', 'мм'), ('км', 'м'), ('дм', 'мм')])

def g_umass(r):
    return units(r, 'U-MASS', MASS, MASS_TO, MASS_IN, [('кг', 'г'), ('ц', 'кг'), ('т', 'кг'), ('т', 'ц')])

def g_utime(r):
    return units(r, 'U-TIME', TIME, TIME_TO, TIME_IN, [('год', 'хв'), ('хв', 'с')])

ITEMS = [('зошит', 'зошити', 'зошитів', 'один'), ('яблуко', 'яблука', 'яблук', 'одне'), ('груша', 'груші', 'груш', 'одна'),
    ('олівець', 'олівці', 'олівців', 'один'), ('книжка', 'книжки', 'книжок', 'одна'), ('цукерка', 'цукерки', 'цукерок', 'одна'),
    ('стілець', 'стільці', 'стільців', 'один'), ('банка', 'банки', 'банок', 'одна')]
BOXES = [('кошик', 'кошики', 'кошиків', 'кожному кошику'), ('ящик', 'ящики', 'ящиків', 'кожному ящику'),
    ('пакет', 'пакети', 'пакетів', 'кожному пакеті'), ('коробка', 'коробки', 'коробок', 'кожній коробці'),
    ('полиця', 'полиці', 'полиць', 'кожній полиці')]

def n_(n, forms):
    return f'{n} {plural(n, *forms[:3])}'

def g_word1(r):
    kind = r.randrange(5)
    item = r.choice(ITEMS)
    if kind == 0:
        box = r.choice(BOXES)
        a, b = r.randint(5, 60), r.randint(3, 15)
        statement = f'У {box[3]} є {n_(a, item)}. Усього є {n_(b, box[:3])}. Скільки {item[2]} у всіх разом?'
        steps, answer, errors = [S('', f'{a} · {b}', a * b)], a * b, [('add_instead', a + b)]
    elif kind == 1:
        price, k = r.randint(5, 90), r.randint(3, 15)
        statement = r.choice([f'{item[3].capitalize()} {item[0]} коштує {price} грн. Скільки гривень треба заплатити за {n_(k, item)}?',
                              f'Заплатили {price * k} грн за {n_(k, item)}, усі однакові. Скільки гривень коштує {item[3]} {item[0]}?'])
        if not statement.startswith('Заплатили'):
            steps, answer, errors = [S('', f'{price} · {k}', price * k)], price * k, [('add_instead', price + k)]
        else:
            steps, answer, errors = [S('', f'{price * k} : {k}', price)], price, [('multiply_instead', price * k * k)]

    elif kind == 2:
        a = r.randint(50, 900)
        b = r.randint(10, a - 1)
        what = r.choice([('стежки', 'м', 'метрів', 'довша'), ('мотузки', 'см', 'сантиметрів', 'довша'), ('дороги', 'км', 'кілометрів', 'довша')])
        statement = f'Довжина першої {what[0]} {a} {what[1]}, а довжина другої {what[0]} {b} {what[1]}. На скільки {what[2]} перша довша?'
        steps, answer, errors = [S('', f'{a} - {b}', a - b)], a - b, [('add_instead', a + b)]
    elif kind == 3:
        rows, per = r.randint(3, 20), r.randint(4, 40)
        statement = f'У залі порівну розставили {n_(rows * per, ("стілець", "стільці", "стільців"))} у {rows} рядів. Скільки стільців у кожному ряду?'
        steps, answer, errors = [S('', f'{rows * per} : {rows}', per)], per, [('multiply_instead', rows * per * rows), ('subtract_instead', rows * per - rows)]

    else:
        day, days = r.randint(8, 40), r.randint(3, 12)
        statement = f'Туристична група щодня проходить {day} км. Скільки кілометрів вона пройде за {days} днів?'
        steps, answer, errors = [S('', f'{day} · {days}', day * days)], day * days, [('add_instead', day + days)]
    errs = [(e, [S('Обрано неправильну дію')], str(w)) for e, w in errors if w != answer and w > 0]
    return Task('WORD-1', statement, str(answer), steps, errors=errs)

def g_word2(r):
    kind = r.randrange(4)
    if kind == 0:
        box, item = r.choice(BOXES), r.choice(ITEMS)
        k, per, extra = r.randint(2, 12), r.randint(5, 40), r.randint(2, 60)
        statement = f'Купили {n_(k, box[:3])}. У {box[3]} є {n_(per, item)}, а ще окремо є {n_(extra, item)}. Скільки всього {item[2]}?'
        steps = [S('', f'{k} · {per}', k * per), S('', f'{k * per} + {extra}', k * per + extra)]
        answer, errors = k * per + extra, [('first_step_only', k * per), ('add_all_numbers', k + per + extra)]
    elif kind == 1:
        total = r.randint(300, 900)
        a, b = r.randint(20, total // 3), r.randint(20, total // 3)
        what = r.choice([('Довжина стрічки', 'см', 'відрізали', 'сантиметрів стрічки'), ('У баку було', 'л води', 'використали', 'літрів води'),
                         ('У мішку було', 'кг борошна', 'використали', 'кілограмів борошна')])
        statement = f'{what[0]} {total} {what[1]}. Спершу {what[2]} {a} {what[1].split()[0]}, а потім ще {b} {what[1].split()[0]}. Скільки {what[3]} лишилося?'
        steps = [S('', f'{total} - {a}', total - a), S('', f'{total - a} - {b}', total - a - b)]
        answer, errors = total - a - b, [('first_step_only', total - a), ('wrong_operation', total - a + b)]
    elif kind == 2:
        item = r.choice(ITEMS)
        start, add, sold = r.randint(100, 500), r.randint(10, 200), r.randint(10, 300)
        if sold >= start + add:
            sold = (start + add) // 2
        statement = f'У шкільному магазині було {n_(start, item)}. Привезли ще {n_(add, item)}, а потім продали {n_(sold, item)}. Скільки {item[2]} стало в магазині?'
        steps = [S('', f'{start} + {add}', start + add), S('', f'{start + add} - {sold}', start + add - sold)]
        answer, errors = start + add - sold, [('first_step_only', start + add), ('wrong_operation', start - add - sold)]
    else:
        boxes, per = r.randint(3, 12), r.randint(5, 40)
        total = boxes * per
        a = r.randint(total // 4, total * 3 // 4)
        statement = f'Першого дня зібрали {a} кг яблук, другого дня зібрали {total - a} кг. Усі яблука порівну розклали у {boxes} ящиків. Скільки кілограмів яблук у кожному ящику?'
        steps = [S('', f'{a} + {total - a}', total), S('', f'{total} : {boxes}', per)]
        answer, errors = per, [('first_step_only', total)]
    errs = [(e, steps[:1] if e == 'first_step_only' else [S('Обрано неправильну дію')], str(w)) for e, w in errors if w != answer and w > 0]
    return Task('WORD-2', statement, str(answer), steps, errors=errs)

GENERATORS = {'AVG': g_avg, 'D-ADD': g_dadd, 'D-MUL10': g_dmul10, 'D-SUB': g_dsub, 'EQ-ADD-SUB': g_eqaddsub, 'EQ-MUL': g_eqmul,
    'F-MIXED': g_fmixed, 'F-REDUCE': g_freduce, 'G-AREA': g_garea, 'G-PERIM': g_gperim, 'G-VOL': g_gvol,
    'MOTION': g_motion, 'N-ADD-MULTI': g_naddmulti, 'N-DIV-MULTI': g_ndivmulti, 'N-DIVREM': g_ndivrem,
    'N-DIVTEST': g_ndivtest, 'N-GCD': g_ngcd, 'N-LCM': g_nlcm, 'N-MUL-MULTI': g_nmulmulti, 'N-ORDER': g_norder,
    'N-POWER': g_npower, 'N-ROUND': g_nround, 'N-SUB-MULTI': g_nsubmulti, 'P-PCT': g_ppct, 'U-LEN': g_ulen,
    'U-MASS': g_umass, 'U-TIME': g_utime, 'WORD-1': g_word1, 'WORD-2': g_word2}

def generate(skill, seed, exclude=()):
    r = random.Random(f'{skill}:{seed}')
    for _ in range(200):
        task = GENERATORS[skill](r)
        if task.statement not in exclude:
            verify_task(task)
            return task
    raise RuntimeError(f'could not generate a new task for {skill}')
