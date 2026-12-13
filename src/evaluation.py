import re
import pandas as pd
from decimal import Decimal
from fractions import Fraction

def normalize_answer(value):
    if value is None or pd.isna(value):
        return None
    s = str(value).strip().replace('−', '-').replace('\u00a0', ' ').replace('\u202f', ' ')
    wrappers = [('**','**'), ('__','__'), ('`','`'), ('$', '$'), (r'\(', r'\)'), (r'\[',r'\]')]

    for _ in range(4):
        for left, right in wrappers:
            if s.startswith(left) and s.endswith(right) and len(s) > len(left)+len(right):
                s = s[len(left):-len(right)].strip()
                break
        else:
            break
    latex = re.fullmatch(r'([+-]?)\\(?:dfrac|tfrac|frac)\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}',s)

    if latex:
        sign, num, den = latex.groups()
        s = f'{-int(num) if sign == "-" else int(num)}/{den}'
    s = s.replace(',', '.')

    if re.fullmatch(r'[+-]?\d{1,3}(?: \d{3})+(?:\.\d+)?', s):
        s = s.replace(' ', '')
    fraction = re.fullmatch(r'([+-]?\d+)\s*/\s*([+-]?\d+)', s)

    if fraction:
        try:
            return str(Fraction(int(fraction[1]), int(fraction[2])))
        except (ZeroDivisionError, ValueError):
            return None

    if re.fullmatch(r'[+-]?\d+', s):
        return str(int(s))

    if re.fullmatch(r'[+-]?(?:\d+\.\d+|\.\d+)', s):
        number = Decimal(s)
        if number == 0:
            return '0'
        return format(number, 'f').rstrip('0').rstrip('.')
    return None

def evaluate_predictions(predictions, references, prediction_col='prediction'):
    required_pred = {'id', prediction_col}
    required_ref = {'id', 'skill', 'answer'}

    if not required_pred <= set(predictions.columns) or not required_ref <= set(references.columns):
        raise ValueError('missing required columns')
    if not predictions.id.is_unique or not references.id.is_unique:
        raise ValueError('duplicate ids')
    if set(predictions.id) != set(references.id):
        raise ValueError('prediction and reference ids must match exactly')

    joined = references[['id','skill','answer']].merge(predictions[['id',prediction_col]], on='id', validate='one_to_one')
    joined['normalized_prediction'] = joined[prediction_col].map(normalize_answer)
    joined['valid_output'] = joined.normalized_prediction.notna()
    joined['correct'] = joined.valid_output & joined.normalized_prediction.eq(joined.answer)

    by_skill = joined.groupby('skill').agg(n=('id','size'), correct=('correct','sum'), valid=('valid_output','sum'))
    by_skill['accuracy'] = by_skill.correct / by_skill.n
    by_skill['coverage'] = by_skill.valid / by_skill.n

    summary = {'n':len(joined), 'correct':int(joined.correct.sum()), 'invalid':int((~joined.valid_output).sum()),
        'accuracy':float(joined.correct.mean()), 'macro_skill_accuracy':float(by_skill.accuracy.mean()), 'coverage':float(joined.valid_output.mean())}
    return summary, by_skill.reset_index(), joined

def make_submission(predictions, sample_ids, prediction_col='prediction'):
    if not predictions.id.is_unique or not sample_ids.id.is_unique:
        raise ValueError('duplicate ids')
    if set(predictions.id) != set(sample_ids.id):
        raise ValueError('prediction and sample ids must match exactly')

    result = sample_ids[['id']].merge(predictions[['id',prediction_col]], on='id', how='left', validate='one_to_one')
    normalized = result[prediction_col].map(normalize_answer)
    invalid = int(normalized.isna().sum())
    result['answer'] = normalized.fillna('0')
    return result[['id','answer']], invalid

ANSWER_LINE = (r'(?im)^[ \t]*(?:\d+[.)][ \t]*)?(?:[-*][ \t]*)?' r'(?:отже,?[ \t]*)?(?:(?:кінцева|остаточна)[ \t]+)?'
    r'відповідь[ \t]*[:.][ \t]*')
FINAL_LINE = r'(?im)^[ \t]*(?:(?:кінцева|остаточна)[ \t]+)?відповідь[ \t]*:[ \t]*([^\r\n]+)$'

def extract_answer(text, hit_limit=False):
    if not text:
        return None
    text = str(text).replace('**', '').replace('__', '').strip()
    matches = list(re.finditer(ANSWER_LINE, text))
    if matches:
        tail = text[matches[-1].end():].lstrip()
        candidate = tail.splitlines()[0] if tail else ''
        return normalize_answer(candidate.strip().rstrip('.').strip())

    if str(hit_limit).lower() == 'true':
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or text.count('```') % 2 or lines[-1].startswith('```'):
        return None
    return normalize_answer(lines[-1].rstrip('.'))

def answer_target(answer):
    return 'Відповідь: ' + normalize_answer(answer)

def check_teacher_answer(text, hit_limit, answer):
    text = text.replace('**', '').replace('__', '').strip()
    matches = list(re.finditer(FINAL_LINE, text))

    if hit_limit:
        return '', 'token_limit'
    if not matches or text[matches[-1].end():].strip():
        return '', 'missing_final_line'
    last = matches[-1]
    prediction = normalize_answer(last.group(1).strip().rstrip('.'))

    if prediction is None:
        return '', 'invalid_answer'
    if prediction != normalize_answer(answer):
        return prediction, 'wrong_answer'
    reasoning = text[:last.start()]
    if not reasoning.strip() or not re.search(r'\d', reasoning):
        return prediction, 'missing_reasoning'
    return prediction, 'accepted'

def solution_with_clean_answer(text, answer):
    text = text.replace('**', '').replace('__', '').strip()
    last = list(re.finditer(r'(?im)^[ \t]*(?:(?:кінцева|остаточна)[ \t]+)?відповідь[ \t]*:', text))[-1]
    return text[:last.start()].rstrip() + '\n' + answer_target(answer)
