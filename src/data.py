import hashlib
import json
import os
import time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from .evaluation import evaluate_predictions, make_submission, normalize_answer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
SPLIT = ROOT / 'data' / 'split'
RESULTS = ROOT / 'results'
ARTIFACTS = Path(os.environ.get('HW4_ARTIFACTS', ROOT / 'artifacts'))

SEED = 42
VALIDATION_SIZE = 0.2
SPLIT_SHA256 = {'train.csv': 'ce89e5cb626605e3596a0d65be01725f9f40524f562306a4284b1e9381332313',
    'validation.csv': '6e0122d549ffad29a44e70de4d942581c914c2c795db253f17eaa93fc48eb604',
    'validation_answers.csv': '4e1bc4db0f1458c20db7e1e1a03cc50656d5675f0ca48f721e1d276269b260b3',}
TRAIN_COLUMNS = ['id', 'skill', 'skill_title', 'statement', 'answer', 'steps', 'hints', 'typical_errors']
INPUT_COLUMNS = ['id', 'skill', 'skill_title', 'statement']

def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False, lineterminator='\n')
    for attempt in range(30):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(2)

def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def save_or_check(frame, path):
    path = Path(path)
    if path.exists():
        assert read_csv(path).equals(frame.astype(str)), f'result changed: {path.name}'
    else:
        save_csv(frame, path)
    return frame

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def load_raw():
    train = read_csv(RAW / 'train.csv')
    test = read_csv(RAW / 'test.csv')
    sample = read_csv(RAW / 'sample_submission.csv')
    return train, test, sample

def make_split(raw):
    train, validation = train_test_split(raw, test_size=VALIDATION_SIZE, random_state=SEED, stratify=raw['skill'])
    return train.sort_values('id').reset_index(drop=True), validation.sort_values('id').reset_index(drop=True)

def save_split(train, validation):
    save_csv(train[TRAIN_COLUMNS], SPLIT / 'train.csv')
    save_csv(validation[INPUT_COLUMNS], SPLIT / 'validation.csv')
    save_csv(validation[['id', 'skill', 'answer']], SPLIT / 'validation_answers.csv')
    for name, expected in SPLIT_SHA256.items():
        assert sha256(SPLIT / name) == expected, f'split file changed: {name}'

def load_split():
    for name, expected in SPLIT_SHA256.items():
        assert sha256(SPLIT / name) == expected, f'split file changed: {name}; run notebook 01'
    train = read_csv(SPLIT / 'train.csv')
    val = read_csv(SPLIT / 'validation.csv')
    answers = read_csv(SPLIT / 'validation_answers.csv')
    assert len(train) == 1220 and len(val) == len(answers) == 306
    assert set(train.id).isdisjoint(val.id) and set(val.id) == set(answers.id)
    return train, val, answers

def load_test():
    _, test, sample = load_raw()
    assert len(test) == len(sample) == 3561 and set(test.id) == set(sample.id)
    return test, sample

def dev_split(train):
    _, dev_ids = train_test_split(train.id, test_size=0.1, stratify=train.skill, random_state=SEED)
    dev = train[train.id.isin(set(dev_ids))].sort_values('id').reset_index(drop=True)
    fit = train[~train.id.isin(set(dev_ids))].reset_index(drop=True)
    return fit, dev

__all__ = ['ROOT', 'RAW', 'SPLIT', 'RESULTS', 'ARTIFACTS', 'SEED', 'read_csv', 'save_csv', 'save_json', 'load_json',
    'sha256', 'text_sha256', 'save_or_check', 'load_raw', 'make_split', 'save_split', 'load_split', 'load_test', 'dev_split',
    'evaluate_predictions', 'make_submission', 'normalize_answer']
