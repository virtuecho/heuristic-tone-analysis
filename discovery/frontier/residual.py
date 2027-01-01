"""Learn one binary observation that shifts the two integer tone scores together."""
import numpy as np

from benchmarks.evaluate import LABELS
from discovery.frontier import features, style
from discovery.frontier.linear import balanced, targets
from discovery.frontier.pareto import Frontier, Program

MODES = ("direction", "width", "coupled")
STEPS = (.125, .25, .5, 1.)


def scores(spec, margins, texts):
    """Recover the unadjusted two coordinates, including the original rounding."""
    columns = style.columns(texts)
    table = np.asarray(spec["points"])[style.states(columns, spec["features"])]
    den = np.maximum(1 + np.array([len(t.split()) for t in texts]), spec.get("minimum", 1))
    d = 2*(16*margins // den) + table[:, 0]
    e = table[:, 1]
    if extra := spec.get("evidence"):
        e = np.asarray(extra["values"])[style.states(columns, extra["features"])]
    return np.column_stack((d, -e))


def labels(spec, margins, texts, corpus):
    values = scores(spec, margins, texts)
    update = spec["update"]
    active = corpus.counts(features.ID_SPACE, presence=True)[:, update["key"]].toarray().ravel() != 0
    values[active] += [update["direction"], update["width"]]
    return [LABELS[1] if not text.strip() or abs(d) <= w else LABELS[0] if d > 0 else LABELS[2]
            for text, (d, w) in zip(texts, values, strict=True)]


def statistics(values, truth, temperature):
    """Negative gradient and the three unique Hessian entries in normalized units."""
    d, w = values.T
    logits = np.column_stack((d, w, -d)) / temperature
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    f, n, h = (prob / prob.sum(axis=1, keepdims=True)).T
    direction = f - h
    rows = np.column_stack((1 - truth - direction, (truth == 1) - n,
                            f + h - direction**2, -direction*n, n*(1 - n)))
    return balanced(truth)[:, None] * rows


def updates(matrix, values, truth, mode, *, penalty=16., top=16):
    """Compute candidate steps from fitting replies only, with stable ties by ID."""
    if mode not in MODES or penalty <= 0:
        raise ValueError("Expected a known correction and a positive penalty")
    frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
    keys = np.flatnonzero(frequency*100 >= len(truth))
    temp = max(1., values[:, 1].mean())
    g, h, a, b, c = (matrix[:, keys].T @ statistics(values, truth, temp)).T
    a += penalty
    c += penalty
    if mode == "coupled":
        det = a*c - b*b
        step = np.column_stack((c*g - b*h, a*h - b*g)) / det[:, None]
    elif mode == "direction":
        step = np.column_stack((g/a, np.zeros_like(h)))
    else:
        step = np.column_stack((np.zeros_like(g), h/c))
    gain = (step[:, 0]*g + step[:, 1]*h) / 2
    order = np.argsort(-gain, kind="stable")[:top]
    return keys[order], step[order] * temp


def search(base, corpus, margins, fit, search_rows, limit, *, modes=MODES, penalty=16.):
    """Select integer corrections under the full file budget, retaining the original."""
    spec = base.params["style"]
    if "update" in spec or not spec.get("scores_api") or any(k in style.SIGNALS for k in style.inputs(spec)):
        raise ValueError("Expected a scored style table before any word adjustment")
    n = len(fit)
    texts = tuple(r.text for r in (*fit, *search_rows))
    values = scores(spec, margins, texts)
    matrix = corpus.counts(features.ID_SPACE, presence=True)
    y = targets(fit)
    truth = targets(search_rows)
    totals = np.bincount(truth, minlength=3)
    prefix = style.prefix(dict(base.params, style=dict(spec, update={})))
    lower = style.min_evidence(spec)
    fronts = {}
    for mode in modes:
        grid = fronts[mode] = Frontier(limit)
        grid.add(base)
        keys, steps = updates(matrix[:n], values[:n], y, mode, penalty=penalty)
        active = matrix[n:, keys].toarray().astype(np.int64)
        for mask, key, step in zip(active.T, keys, steps, strict=True):
            seen = {(0, 0)}
            for scale in STEPS:
                direction, width = np.rint(step*scale).astype(int).tolist()
                width = max(width, lower)
                if (direction, width) in seen:
                    continue
                seen.add((direction, width))
                update = dict(mode=mode, key=int(key), direction=direction, width=width, step=scale, penalty=penalty)
                choice = dict(spec, update=update)
                params = dict(base.params, style=choice)
                source = style.render(prefix, choice)
                d, w = values[n:].T + np.array([[direction], [width]]) * mask
                pred = np.where(np.abs(d) <= w, 1, np.where(d < 0, 2, 0))
                hits = np.bincount(pred[pred == truth], minlength=3)
                score = np.mean(2*hits / np.maximum(1, totals + np.bincount(pred, minlength=3)))
                grid.add(Program(source, float(score), params))
    return fronts
