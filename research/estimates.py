"""Paired discussion bootstrap for three-class macro-F1."""
from collections import Counter

import numpy as np

from benchmarks.evaluate import LABELS
from benchmarks.threeway import confusion, summary

SEED = 20261229
DRAWS = 2000


def macro_f1(matrices):
    """Evaluate stacks of confusion matrices. Missing classes contribute zero."""
    tp = np.diagonal(matrices, axis1=-2, axis2=-1)
    denom = matrices.sum(axis=-1) + matrices.sum(axis=-2)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0).mean(axis=-1)


def bootstrap(discussions, truth, predictions, draws=DRAWS, seed=SEED):
    """Resample whole discussions jointly across models, retaining all replies."""
    if not truth or len(discussions) != len(truth) or any(len(p) != len(truth) for p in predictions.values()):
        raise ValueError("Need aligned nonempty discussion, gold and prediction sequences")
    groups, index = np.unique(discussions, return_inverse=True)
    counts = np.zeros((len(groups), len(predictions), 3, 3), dtype=np.int64)
    actual = [LABELS.index(y) for y in truth]
    for i, labels in enumerate(predictions.values()):
        np.add.at(counts[:, i], (index, actual, [LABELS.index(p) for p in labels]), 1)
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(groups), size=(draws, len(groups)))
    repeats = np.array([np.bincount(sample, minlength=len(groups)) for sample in samples])
    totals = repeats.astype(float) @ counts.reshape(len(groups), -1)
    scores = macro_f1(totals.reshape(draws, len(predictions), 3, 3))
    return {name: scores[:, i] for i, name in enumerate(predictions)}


def describe(rows, predictions, *, intervals=False, threshold=1.0):
    truth = [r.label(threshold) for r in rows]
    clusters = [r.discussion for r in rows]
    results = {name: summary(confusion(truth, labels)) for name, labels in predictions.items()}
    if intervals:
        samples = bootstrap(clusters, truth, predictions)
        for name, scores in samples.items():
            results[name]["ci95"] = np.percentile(scores, (2.5, 97.5)).tolist()
            results[name]["delta_vs_tone"] = results[name]["macro_f1"] - results["tone"]["macro_f1"]
            results[name]["delta_ci95"] = np.percentile(scores - samples["tone"], (2.5, 97.5)).tolist()
            pairs = list(zip(truth, predictions["tone"], predictions[name]))
            results[name]["changes_vs_tone"] = {
                "changed": sum(a != b for _, a, b in pairs),
                "fixed": sum(a != y == b for y, a, b in pairs),
                "lost": sum(a == y != b for y, a, b in pairs),
            }
    return {"n": len(truth), "discussions": len(set(clusters)), "labels": dict(Counter(truth)),
            "threshold": threshold, "models": results}


def held_out(rows, predictions):
    selected = [i for i, r in enumerate(rows) if r.resampled]
    return {
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "discussion"},
        "primary": describe(rows, predictions, intervals=True),
        "resampled": describe([rows[i] for i in selected],
                              {k: [p[i] for i in selected] for k, p in predictions.items()}),
        "threshold-0.5": describe(rows, predictions, threshold=0.5),
        "threshold-2": describe(rows, predictions, threshold=2.0),
    }
