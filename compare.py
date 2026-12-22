"""Recompute the extended comparison from the audit, histories and score files.

Run with python compare.py after the three new models and the initial five.
The ninth system blends two of the new models using validation data only.
All fractions in the exported tables use a scale of zero to one. Paired
differences are first minus second and their intervals are pointwise.
"""
from statistics import NormalDist

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from data import NAMES, OUT, SEED

BASE = ('rgb', 'random', 'vit', 'cnn', 'transfer')
SINGLE = ('frozen224', 'tuned224', 'dino')
NEW = SINGLE + ('blend',)
ORDER = BASE + NEW
PAIRS = (('transfer', 'cnn'), ('frozen224', 'transfer'), ('tuned224', 'transfer'),
         ('dino', 'transfer'), ('tuned224', 'frozen224'), ('dino', 'tuned224'),
         ('dino', 'frozen224'), ('blend', 'dino'), ('blend', 'tuned224'),
         ('blend', 'transfer'))
K = len(NAMES)


def load_splits():
    audit = pd.read_csv(OUT / 'audit.csv')
    expected = {'train': 11204, 'validation': 2802, 'test': 3000}
    used = audit[audit.split.isin(expected)]
    if (used.split.value_counts().to_dict() != expected or
            used.rgb_hash.nunique() != len(used) or used.file.nunique() != len(used) or
            not used.label.isin(NAMES).all() or
            not (used.source == np.where(used.split == 'test', 'seg_test', 'seg_train')).all()):
        raise ValueError('The retained rows do not match the audited split.')
    return tuple(used.loc[used.split == s, ['file', 'label']].reset_index(drop=True)
                 for s in ('validation', 'test'))


def load_scores(model, suffix, reference):
    path = OUT / f'{model}_{suffix}.csv'
    table = pd.read_csv(path, float_precision='round_trip')
    if not table[['file', 'label']].equals(reference):
        raise ValueError(f'{path} does not match the reference paths, order and labels.')
    p = table[NAMES].to_numpy(dtype=float)
    if (not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 or
            not np.allclose(p.sum(1), 1, atol=1e-5, rtol=0) or
            not np.array_equal(np.array(NAMES)[p.argmax(1)], table.prediction)):
        raise ValueError(f'Invalid class scores or decisions in {path}.')
    return table


def validation_metrics(table):
    return ((table.label == table.prediction).mean(),
            f1_score(table.label, table.prediction, labels=NAMES, average='macro'))


def blend(tables, dino_weight):
    """Pool probabilities for aligned rows. The labels play no role in prediction."""
    dino, tuned = tables['dino'], tables['tuned224']
    p = (dino_weight * dino[NAMES].to_numpy() +
         (1 - dino_weight) * tuned[NAMES].to_numpy())
    combined = dino[['file', 'label']].copy()
    combined['prediction'] = np.array(NAMES)[p.argmax(axis=1)]
    combined[NAMES] = p
    return combined


def select_blend(val):
    """Search interior weights in ascending order. The first maximum wins."""
    history = []
    for step in range(1, 10):
        weight = step / 10
        accuracy, macro_f1 = validation_metrics(blend(val, weight))
        history.append(dict(dino_weight=weight, accuracy=accuracy, macro_f1=macro_f1))
    best = max(history, key=lambda row: row['macro_f1'])
    pd.DataFrame(history).to_csv(OUT / 'blend_history.csv', index=False)
    return best['dino_weight']


def select(validation):
    """Select the challenger and fit its review rule before loading test scores."""
    scores = {}
    for model in BASE:
        h = pd.read_csv(OUT / f'{model}_history.csv')
        row = h.loc[h.macro_f1.idxmax()]
        scores[model] = (row.accuracy, row.macro_f1)
    val = {m: load_scores(m, 'val', validation) for m in SINGLE}
    weight = select_blend(val)
    val['blend'] = blend(val, weight)
    val['blend'].to_csv(OUT / 'blend_val.csv', index=False)
    for model, p in val.items():
        scores[model] = validation_metrics(p)
    # Resolve exact ties by the fixed protocol order in NEW.
    best = max(NEW, key=lambda m: scores[m][1])
    cutoff = np.quantile(val[best][NAMES].max(axis=1), .10, method='linear')
    return scores, best, cutoff, val[best], weight


def wilson(correct, total):
    """Approximate two-sided 95% Wilson score interval for one accuracy."""
    p = correct / total
    z = NormalDist().inv_cdf(.975)
    centre = (p + z*z / (2*total)) / (1 + z*z/total)
    radius = z * np.sqrt(p*(1 - p)/total + z*z / (4*total**2)) / (1 + z*z/total)
    return max(0., centre - radius), min(1., centre + radius)


def confusion(y, pred):
    return np.bincount(y*K + pred, minlength=K*K).reshape(K, K)


def paired(y, preds, replicates=2000):
    """Resample each class separately, using the same indices for every system."""
    models = list(dict.fromkeys(m for pair in PAIRS for m in pair))
    strata = [np.flatnonzero(y == k) for k in range(K)]
    rng = np.random.default_rng(SEED)
    values = {m: np.empty((replicates + 1, 2)) for m in models}
    for i in range(replicates + 1):
        ix = (np.arange(len(y)) if i == 0 else
              np.concatenate([rng.choice(s, len(s), replace=True) for s in strata]))
        for m in models:
            cm = confusion(y[ix], preds[m][ix])
            f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
            values[m][i] = f1.mean(), cm.trace() / len(ix)
    rows = []
    for a, b in PAIRS:
        delta = values[a] - values[b]
        low, high = np.quantile(delta[1:], [.025, .975], axis=0)
        u, v = preds[a] == y, preds[b] == y
        rows.append(dict(first=a, second=b, delta=delta[0, 0], low=low[0], high=high[0],
                         accuracy_delta=delta[0, 1], accuracy_low=low[1], accuracy_high=high[1],
                         first_only=(u & ~v).sum(), second_only=(v & ~u).sum(),
                         both_right=(u & v).sum(), both_wrong=(~u & ~v).sum()))
    return pd.DataFrame(rows)


def review(model, cutoff, validation, test):
    rows = []
    for split, t in [('validation', validation), ('test', test)]:
        keep = t[NAMES].max(axis=1) >= cutoff
        wrong = t.prediction != t.label
        for label in NAMES + ['All']:
            group = t.label == label if label != 'All' else t.label.notna()
            n = (group & keep).sum()
            errors = (group & keep & wrong).sum()
            rows.append(dict(model=model, split=split, threshold=cutoff, label=label,
                             total=group.sum(), keep=n, keep_wrong=errors,
                             review=(group & ~keep).sum(), review_wrong=(group & ~keep & wrong).sum(),
                             coverage=n / group.sum(), selective_accuracy=1 - errors/n if n else np.nan))
    return pd.DataFrame(rows)


def plot(summary):
    """Compare pretrained systems and their blend. The table covers all nine."""
    labels = ['Frozen ResNet-18 · 96 px', 'Frozen ResNet-18 · 224 px',
              'Tuned ResNet-18 · 224 px', 'Frozen DINOv2 · ViT-S/14',
              'Tuned ResNet-18 + DINOv2']
    ink, teal, amber = '#142F45', '#006C70', '#B04615'
    data = summary[summary.model.isin(('transfer',) + NEW)]
    fig, ax = plt.subplots(figsize=(10.5, 3.65), layout='constrained')
    ax.set_xlim(min(92, np.floor(100 * data.wilson_low.min()) - .35),
                max(96, np.ceil(100 * data.wilson_high.max()) + .35))
    ax.set_ylim(len(labels) - .45, -.65)
    ax.axvline(94, color=amber, lw=1.6, ls='--')
    ax.text(94, 1.01, '94% target', ha='center', color=amber, weight='bold',
            fontsize=11, transform=ax.get_xaxis_transform())
    for i, row in enumerate(data.itertuples()):
        colour = teal if row.selected else ink
        limits = [[100 * (row.accuracy - row.wilson_low)], [100 * (row.wilson_high - row.accuracy)]]
        ax.errorbar(row.accuracy*100, i, xerr=limits, fmt='D' if row.selected else 'o',
                    color=colour, ms=8, lw=2.3, capsize=5, capthick=1.7)
        ax.text(1.02, i, f'{row.accuracy:.2%}   [{row.wilson_low:.2%}, {row.wilson_high:.2%}]',
                va='center', color=colour, fontsize=11, transform=ax.get_yaxis_transform())
    ax.text(1.02, 1.01, 'Accuracy and 95% Wilson CI', fontsize=11,
            transform=ax.transAxes, weight='bold', color=ink)
    ax.set_yticks(range(len(labels)), labels, fontsize=11)
    ax.set_xlabel('Accuracy on 3,000 test photographs (%)', color=ink, fontsize=11)
    ax.tick_params(length=0, colors=ink, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#DFE6E9', lw=1)
    fig.savefig(OUT / 'extension.png', dpi=220, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def compare():
    validation, test = load_splits()
    scores, best, cutoff, val, weight = select(validation)
    print(f'Validation-selected DINOv2 weight in blend: {weight:.1f}.')
    print(f'Challenger selected by validation macro-F1: {best}. Review below {cutoff:.9f}.')
    tables = {m: load_scores(m, 'predictions', test) for m in BASE + SINGLE}
    tables['blend'] = blend(tables, weight)
    tables['blend'].to_csv(OUT / 'blend_predictions.csv', index=False)
    y = test.label.map(NAMES.index).to_numpy()
    preds = {m: tables[m].prediction.map(NAMES.index).to_numpy() for m in ORDER}
    summaries, details, matrices = [], [], []
    for m in ORDER:
        pred = preds[m]
        cm = confusion(y, pred)
        correct = int(cm.trace())
        low, high = wilson(correct, len(y))
        pr, rc, f1, n = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
        summaries.append(dict(model=m, val_accuracy=scores[m][0], val_f1=scores[m][1],
                              accuracy=correct / len(y), macro_f1=f1.mean(), correct=correct,
                              total=len(y), wilson_low=low, wilson_high=high,
                              over_94=100 * correct > 94 * len(y), selected=m == best))
        for j, label in enumerate(NAMES):
            details.append(dict(model=m, label=label, precision=pr[j], recall=rc[j], f1=f1[j], n=n[j]))
            matrices.append(dict(model=m, actual=label, **dict(zip(NAMES, cm[j]))))
    summary = pd.DataFrame(summaries)
    frames = {'summary': summary, 'class_metrics': pd.DataFrame(details),
              'confusion': pd.DataFrame(matrices), 'paired': paired(y, preds),
              'review': review(best, cutoff, val, tables[best])}
    for name, frame in frames.items():
        frame.to_csv(OUT / f'extension_{name}.csv', index=False)
    plot(summary)
    print(summary.to_string(index=False))
    print(frames['paired'].to_string(index=False))
    print(frames['review'].query("label == 'All'").to_string(index=False))
    return summary


if __name__ == '__main__':
    compare()