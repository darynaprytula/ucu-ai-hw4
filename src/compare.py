import pandas as pd
import plotly.express as px
from scipy.stats import binomtest
from .evaluation import evaluate_predictions

MODEL_NAMES = {'gemma': 'Gemma', 'mamay': 'MamayLM'}

def correct(frame, answers):
    return evaluate_predictions(frame[['id', 'prediction']], answers)[2].set_index('id').correct

def score(frame, answers):
    return evaluate_predictions(frame[['id', 'prediction']], answers)[0]

def per_skill(frame, answers):
    return evaluate_predictions(frame[['id', 'prediction']], answers)[1].set_index('skill').accuracy

def paired_test(reference, other):
    other = other.reindex(reference.index)
    fixed, broken = int((~reference & other).sum()), int((reference & ~other).sum())
    p_value = binomtest(fixed, fixed + broken).pvalue if fixed + broken else 1.0
    return fixed, broken, p_value

def compare_runs(runs, answers, reference, model=None):
    base = correct(runs[reference], answers)
    rows = []
    for name, frame in runs.items():
        summary = score(frame, answers)
        fixed, broken, p_value = paired_test(base, correct(frame, answers))
        rows.append(dict(**({'model': MODEL_NAMES.get(model, model)} if model else {}), run=name,
            accuracy=summary['accuracy'], no_answer=summary['invalid'],
            **{'vs ' + reference: '—' if name == reference else f'+{fixed} / −{broken}'},
            p_value=None if name == reference else p_value))
    return pd.DataFrame(rows)

def show_table(table, percent=('accuracy',)):
    formats = {c: '{:.1%}' for c in percent if c in table}
    if 'p_value' in table:
        formats['p_value'] = '{:.3f}'
    return table.style.hide(axis='index').format(formats, na_rep='')

def accuracy_bars(table, x='run', color='model', title='', low=0.6):
    fig = px.bar(table, x=x, y='accuracy', color=color, barmode='group', text_auto='.1%', title=title,
        labels={'accuracy': 'accuracy', x: '', color: ''})
    fig.update_yaxes(tickformat='.0%', range=[low, 1.02])
    fig.update_layout(template='plotly_white', legend_title_text='')
    return fig

def skill_heatmap(columns, title=''):
    table = pd.DataFrame(columns)
    fig = px.imshow(table, zmin=0.5, zmax=1, aspect='auto', color_continuous_scale=[[0, '#FFFFFF'], [0.5, '#FFB3D9'], [1, '#9370DB']], text_auto='.0%',
        title=title, labels={'color': 'accuracy', 'x': '', 'y': 'skill'})
    fig.update_layout(template='plotly_white', height=760)
    return fig

def loss_curve(losses, title=''):
    fig = px.line(losses, x='epoch', y='loss', color='split', facet_col='model' if 'model' in losses else None,
        markers=True, title=title, labels={'epoch': 'epoch', 'loss': 'loss', 'split': '', 'model': ''})
    fig.update_layout(template='plotly_white')
    return fig
