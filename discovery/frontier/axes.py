"""Learn direction and non-neutral evidence with a shared four-bit feature index."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression, Ridge

from benchmarks import iac
from benchmarks.evaluate import LABELS
from discovery.frontier import selection
from discovery.frontier.features import STATES, TAGGED_PAIRS, state_ids
from discovery.frontier.linear import balanced, targets
from discovery.frontier.pareto import Frontier, Program
from discovery.frontier.vector_codec import render


@dataclass(frozen=True)
class RatedReply(iac.Response):
    auxiliary: tuple


def annotate(rows, directory):
    """Join two pinned survey columns only to rows assigned to fitting."""
    columns = [iac.table(directory, "qr_averages.csv", name) for name in ("agreement", "attack")]
    return [RatedReply(**vars(r), auxiliary=tuple(float(col[r.discussion, r.key]) for col in columns))
            for r in rows]


def problem(x, rows, balance, auxiliary):
    y = targets(rows)
    # For class indicators F,N,H, D = F-H and E = F+H-2N. Then E+D
    # and E-D are twice the two class margins relative to neutral.
    response = np.column_stack((1 - y, 1 - 3 * (y == 1)))
    if auxiliary:
        survey = np.array([r.auxiliary for r in rows])
        survey = (survey - survey.mean(axis=0)) / np.maximum(survey.std(axis=0), 1e-9)
        response = np.column_stack((response, survey))
    counts = np.asarray(x.sum(axis=1)).ravel()
    weight = balanced(y)**balance * np.minimum(1., 100 / np.maximum(counts, 1))
    return response, weight


def fit(x, rows, alpha, balance, auxiliary, *, loss="ridge"):
    """Fit the same two coordinates using squared or multinomial loss."""
    response, weight = problem(x, rows, balance, auxiliary)
    if loss == "logistic" and not auxiliary:
        model = LogisticRegression(alpha=alpha/3, solver="lbfgs", tol=1e-7, max_iter=400)
        f, n, h = model.fit(x, targets(rows), sample_weight=weight).coef_
        # The intercept is absorbed into the two independently fitted cuts.
        return np.column_stack((f-h, f+h-2*n))
    if loss != "ridge":
        raise ValueError("Expected ridge or three-class logistic loss without auxiliary targets")
    model = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=200)
    return model.fit(x, response, sample_weight=weight).coef_.T


def cluster(points, importance, size):
    """Deterministic weighted Lloyd iterations, with code zero fixed at the origin."""
    centers = np.zeros((size, points.shape[1]))
    distances = (points**2).sum(axis=1)
    for i in range(1, size):
        centers[i] = points[np.argmax(importance * distances)]
        distances = np.minimum(distances, ((points - centers[i])**2).sum(axis=1))
    previous = None
    for _ in range(12):
        errors = (points[:, None] - centers[None, :])**2
        codes = errors.sum(axis=2).argmin(axis=1)
        if np.array_equal(previous, codes):
            break
        previous = codes
        mass = np.bincount(codes, importance, minlength=size)
        sums = np.zeros_like(centers)
        np.add.at(sums, codes, points * importance[:, None])
        live = mass > 0
        live[0] = False
        centers[live] = sums[live] / mass[live, None]
    return codes, centers


def quantized(weights, frequency, mode, gain):
    """Compare scalar, split 2+2-bit and joint 4-bit assignments on the same IDs."""
    dims = {"line": 1, "grid": 2, "pair": 2, "multi": 4}[mode]
    if weights.shape[1] < dims:
        raise ValueError("Missing auxiliary targets")
    points = weights[:, :dims].copy()
    if dims > 1:
        points[:, 1] *= gain
    if dims > 2:
        points[:, 2:] *= 0.5
    importance = np.sqrt(frequency)
    if mode == "grid":
        a, x = cluster(points[:, :1], importance, 4)
        b, y = cluster(points[:, 1:], importance, 4)
        codes = a * 4 + b
        centers = np.column_stack((np.repeat(x, 4), np.tile(y.ravel(), 4)))
    else:
        codes, centers = cluster(points, importance, 16)
    # The auxiliary axes affect which features share a code. No survey response
    # or auxiliary prediction is required in the exported two-dimensional model.
    active = centers[:, :2]
    book = np.rint(active.T * (127 / max(np.abs(active).max(), 1e-12))).astype(np.int64)
    return codes, book


def calibrate(direction, evidence, y, *, neutral_ties=False, short=None, short_weight=0.):
    """Choose a direction shift and an evidence threshold on search rows only."""
    n = len(y)
    grid = np.sort(direction)[np.linspace(0, n-1, 21, dtype=int)]
    shifts = np.unique(np.r_[grid, 0])
    d = direction - shifts[:, None]
    strength = np.abs(d) + evidence
    if neutral_ties:
        # With a nonnegative half-width, a zero direction always stays neutral.
        # Put all ties below every legal nonzero decision in the cut search.
        strength[d == 0] = strength.min() - 1
    order = np.argsort(strength, axis=1, kind="stable")
    ordered = np.take_along_axis(strength, order, axis=1)

    def left(mask):
        values = np.take_along_axis(np.broadcast_to(mask, order.shape), order, axis=1)
        return np.cumsum(values, axis=1)

    def right(mask):
        counts = left(mask)
        return counts[:, [-1]] - counts

    def macro(mask):
        # Each column treats all replies up to the common strength as neutral.
        if mask is None:
            total = np.bincount(y, minlength=3)
            neutral = np.arange(1, n + 1)
            friendly = right(d >= 0)
            active = True
        else:
            total = np.bincount(y[mask], minlength=3)
            neutral = left(mask)
            friendly = right(mask & (d >= 0))
            active = mask
        hostile = total.sum() - neutral - friendly
        return (right(active & (d >= 0) & (y == 0)) / np.maximum(total[0] + friendly, 1)
                + left(active & (y == 1)) / np.maximum(total[1] + neutral, 1)
                + right(active & (d < 0) & (y == 2)) / np.maximum(total[2] + hostile, 1)) * (2 / 3)

    score = macro(None)
    objective = score.copy()
    if short_weight:
        if not 0 < short_weight <= 1 or short is None or short.shape != y.shape or short.dtype != bool:
            raise ValueError("Expected a short-reply mask and a weight in [0, 1]")
        if short.any() and not short.all():
            objective = (1 - short_weight)*score + short_weight*macro(short)
    # Keep equal scores together. Only the cuts use the blended objective.
    objective[:, :-1][ordered[:, :-1] == ordered[:, 1:]] = -1
    i, j = np.unravel_index(objective.argmax(), objective.shape)
    return float(score[i, j]), shifts[i].item(), ordered[i, j].item()


def normalize(values, lengths, offset):
    if not offset:
        return values
    return values * 16 // (lengths[:, None] + offset)


def decisions(values, shift, cut, *, neutral_ties=False):
    d = values[:, 0] - shift
    e = values[:, 1] if values.shape[1] > 1 else 0
    neutral = np.abs(d) + e <= cut
    if neutral_ties:
        neutral |= d == 0
    return np.where(neutral, 1, np.where(d < 0, 2, 0))


def coordinates(recipe, corpus, texts):
    width = recipe["mapping"]["width"]
    if recipe["mapping"]["kind"] == "trigram":
        codes = np.asarray(recipe["codes"])
    else:
        codes = np.zeros(width, dtype=int)
        for key, code in recipe["codes"]:
            codes[key] = code
    book = np.asarray(recipe["book"]).T
    matrix = corpus.counts(width, presence=recipe["mapping"]["presence"])
    values = (matrix @ book[codes]).astype(np.int64)
    lengths = np.array([len(t.split()) for t in texts])
    if "state" in recipe:
        ids = state_ids(texts, recipe["state"])
        values[lengths > 0] += book[recipe["state_codes"]][ids[lengths > 0]]
    return normalize(values, lengths, recipe["length"]), (lengths > 0) & (lengths <= 10)


def labels(recipe, corpus, texts):
    values, short = coordinates(recipe, corpus, texts)
    cuts = recipe["cuts"]
    if "short_cuts" in recipe:
        cuts = np.where(short, np.array(recipe["short_cuts"])[:, None], np.array(cuts)[:, None])
    idx = decisions(values, *cuts, neutral_ties=recipe.get("scores_api", False))
    return [LABELS[i] if t.strip() else "neutral" for t, i in zip(texts, idx)]


def design(corpus, train, kind, width, *, states=None, presence=False):
    matrix = corpus.counts(width, presence=presence)
    n = len(train)
    a, b = matrix[:n], matrix[n:]
    freq = np.bincount(a.indices, minlength=width)
    keep = np.arange(width) if kind == "trigram" else np.flatnonzero((freq >= (n+999)//1000) & (freq < n))
    if states is not None:
        keep = np.r_[keep, width + np.arange(states.shape[1])]
        freq = np.r_[freq, np.bincount(states[:n].indices, minlength=states.shape[1])]
        a = hstack((a, states[:n]), format="csr")
        b = hstack((b, states[n:]), format="csr")
    return keep, freq, a[:, keep], b


def projection(corpus, train, kind, width, alpha, balance, auxiliary):
    keep, freq, x, b = design(corpus, train, kind, width)
    w = fit(x, train, alpha, balance, auxiliary) if len(keep) else None
    return keep, freq, w, b


def supports(x, train, keep, freq, kind, width, alpha, balance, modes, sizes, gains,
             power, joint_rank, selector, loss):
    """Share exactly the same fitting rows and weights across selection policies."""
    if selector not in ("rank", "refit", "forward", "dual"):
        raise ValueError("Unknown vector selection method")
    if selector != "rank":
        if loss != "ridge":
            raise ValueError("Feature refits require squared loss")
        if kind == "trigram" or np.any(keep >= width) or modes != ("pair",) or len(gains) != 1:
            raise ValueError("Refitting needs a sparse pair table with one gain and no extra state")
        response, weight = problem(x, train, balance, False)
        if selector in ("forward", "dual"):
            gain = gains[0] if selector == "dual" else 0.
            yield from selection.forward(x, response, weight, alpha, sizes, gain)
            return
    w = fit(x, train, alpha, balance, "multi" in modes, loss=loss)
    dense = kind == "trigram"
    # Historical comparisons ranked by direction alone. For the joint rank
    # use the same gain in screening and quantization.
    importance = np.abs(w[:, 0])
    if joint_rank:
        if len(gains) != 1 or "line" in modes:
            raise ValueError("Joint ranking needs two axes and a single evidence gain")
        importance = np.hypot(w[:, 0], w[:, 1] * gains[0])
    order = np.argsort(-importance * freq[keep]**power, kind="stable")
    reserved = np.flatnonzero(keep >= width)
    if len(reserved):
        order = order[keep[order] < width]
    for size in ((width,) if dense else sizes):
        top = np.arange(width) if dense else np.sort(order[:size])
        if len(reserved):
            top = np.r_[top, reserved]
        if selector == "refit":
            yield top, selection.refit(x[:, top], response, weight, alpha)
        else:
            yield top, w[top]
        if size >= len(order):
            break


def search(corpus, train, search_rows, *, kind, width, alpha, modes, sizes, gains, lengths,
           balance=1., power=.35, limit, scores_api=False, joint_rank=False, state=None, short_weight=0.,
           presence=False, selector="rank", loss="ridge"):
    """Select and quantize tables, then measure complete candidates at multiple table sizes."""
    results = {mode: Frontier(limit) for mode in modes}
    states = None
    if state is not None:
        if kind not in TAGGED_PAIRS or not scores_api:
            raise ValueError("State features need a tagged, scored model")
        ids = state_ids((r.text for r in (*train, *search_rows)), state)
        states = csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), ids)),
                            shape=(len(ids), 2**len(STATES[state])))
    keep, freq, x, b = design(corpus, train, kind, width, states=states, presence=presence)
    if not len(keep):
        return results
    dense = kind == "trigram"
    reserved = int(np.count_nonzero(keep >= width))
    truth = targets(search_rows)
    counts = np.array([len(r.text.split()) for r in search_rows])
    short = counts <= 10 if short_weight else None
    path = supports(x, train, keep, freq, kind, width, alpha, balance, modes, sizes, gains,
                    power, joint_rank, selector, loss)
    for size, (top, coefficients) in zip((width,) if dense else sizes, path):
        keys = keep[top]
        valid = b[:, keys]
        for mode in modes:
            for gain in ((0,) if mode == "line" else gains):
                codes, book = quantized(coefficients, freq[keys], mode, gain)
                if not book.any():
                    continue
                stored = codes.tolist() if dense else [[int(k), int(v)] for k, v in zip(keys, codes) if v and k < width]
                scores = (valid @ book.T[codes]).astype(np.int64)
                recipe = dict(mapping=dict(kind=kind, width=width, presence=presence), axes=mode, alpha=alpha,
                              power=power, balance=balance, gain=gain, size=size, codes=stored, book=book.tolist())
                if loss != "ridge":
                    recipe["loss"] = loss
                if selector != "rank":
                    recipe["selector"] = selector
                if state is not None:
                    recipe.update(state=state, state_codes=codes[-reserved:].tolist())
                if scores_api:
                    recipe["scores_api"] = True
                if short_weight:
                    recipe["short_weight"] = short_weight
                if joint_rank:
                    recipe["joint_rank"] = True
                for offset in lengths:
                    values = normalize(scores, counts, offset)
                    e = values[:, 1] if mode != "line" else 0
                    f1, shift, cut = calibrate(values[:, 0], e, truth, neutral_ties=scores_api,
                                               short=short, short_weight=short_weight)
                    params = dict(recipe, length=offset, cuts=[shift, cut])
                    results[mode].add(Program(render(params), f1, params))
    return results
