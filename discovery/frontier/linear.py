"""Linear search over learned weights, hash families, pooling and exact source size."""
from dataclasses import asdict

import numpy as np
from sklearn.linear_model import Ridge

from benchmarks.evaluate import LABELS
from discovery.frontier.encoding import complete, quantize, shortest
from discovery.frontier.features import Corpus, KINDS, Map
from discovery.frontier.pareto import CAPS, Frontier, calibrated


WIDTHS = (7, 11, 19, 31, 53, 97, 149, 251, 383, 509, 769, 1021, 1531, 2039, 3067)
BITS = (2, 4, 8)
CLIPPING = (0.25, 0.5, 1.0)


def targets(rows):
    return np.array([LABELS.index(r.label()) for r in rows])


def balanced(y):
    totals = np.bincount(y, minlength=3)
    if len(totals) != 3 or not totals.all():
        raise ValueError("Training requires all three classes")
    return len(y) / (3 * totals[y])


def scaled_rows(x, sample_weight, factors):
    """Change relative row lengths while preserving weighted squared magnitude."""
    factors = np.asarray(factors, dtype=float)
    if factors.shape != (x.shape[0],) or not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Expected one positive scale per fitting row")
    mass = sample_weight * np.asarray(x.power(2).sum(axis=1)).ravel()
    total = mass.sum()
    if not total:
        return x
    factors = factors * np.sqrt(total / (mass @ (factors**2)))
    return x.multiply(factors[:, None]).tocsr()


def row_weights(x, y, presence, factors=None):
    sample_weight = balanced(y)
    if factors is not None:
        sample_weight = sample_weight * factors / factors.mean()
    if not presence:
        # A few very long messages otherwise dominate the squared residuals.
        counts = np.asarray(x.sum(axis=1)).ravel()
        sample_weight *= np.minimum(1.0, 100 / np.maximum(counts, 1))
    return sample_weight


def refine_rounding(x, coefficients, sample_weight, penalty):
    """Greedy bounded integer updates under the centered score error on fitting data."""
    if not 0 < x.shape[1] <= 512 or penalty < 0:
        raise ValueError("Rounding requires a small dense table and nonnegative penalty")
    q = quantize(coefficients, 4, 1.).astype(np.int64)
    original = q.copy()
    target = coefficients * 7 / max(float(np.abs(coefficients).max()), 1e-12)
    sums = x.T @ sample_weight
    gram = (x.T @ x.multiply(sample_weight[:, None])).toarray()
    gram -= np.outer(sums, sums) / sample_weight.sum()
    gram.flat[::len(q)+1] += penalty
    diagonal = gram.diagonal()

    def error():
        r = q - target
        return float(r @ gram @ r)

    before = error()
    gradient = gram @ (q - target)
    updates = 0
    for _ in range(len(q)):
        change = np.divide(-gradient, diagonal, out=np.zeros_like(gradient), where=diagonal > 1e-10)
        step = np.rint(change).clip(-7-q, 7-q).astype(np.int64)
        gain = -step * (2 * gradient + diagonal * step)
        i = int(np.argmax(gain))
        if gain[i] <= 1e-10:
            break
        q[i] += step[i]
        gradient += gram[:, i] * step[i]
        updates += 1
    stats = dict(changed=int(np.count_nonzero(q != original)), steps=updates, before=before, after=error())
    return q.astype(np.int8), stats


def fit_ridge(x, y, presence, alpha=32, *, offset=None, factors=None, response=None, row_scale=None):
    sample_weight = row_weights(x, y, presence, factors)
    if row_scale is not None:
        x = scaled_rows(x, sample_weight, row_scale)
    estimator = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=200)
    target = 1 - y if response is None else response
    if offset is not None:
        target = target - offset
    estimator.fit(x, target, sample_weight=sample_weight)
    # Two fitted cut points absorb the constant intercept.
    return estimator.coef_


def indexed_tables(x, y, presence, alpha, sizes=(16, 32, 56, 80, 96, 112, 136, 152), *,
                   offset=None, factors=None, response=None, frequency_power=0., row_scale=None):
    """Screen, fit and rank active IDs using only the fitting rows."""
    frequency = np.bincount(x.indices, minlength=x.shape[1])
    keep = np.flatnonzero((frequency >= (len(y) + 999) // 1000) & (frequency < len(y)))
    if not len(keep):
        return
    weights = fit_ridge(x[:, keep], y, presence, alpha, offset=offset, factors=factors, response=response,
                        row_scale=row_scale)
    importance = np.abs(weights)
    if frequency_power:
        # Change which IDs survive, never their signed coefficients.
        importance *= frequency[keep] ** frequency_power
    order = np.argsort(-importance, kind="stable")
    for size in sizes:
        top = order[:size]
        q = quantize(weights[top], 8, 1.0)
        pairs = sorted([int(k), int(v)] for k, v in zip(keep[top], q) if v)
        if pairs:
            yield pairs
        if size >= len(order):
            break


def variants(mapping, coefficients, valid, truth):
    for bits in BITS:
        seen = set()
        for clip in CLIPPING:
            weights = quantize(coefficients, bits, clip)
            key = weights.tobytes()
            if key in seen or not weights.any():
                continue
            seen.add(key)
            prefix, codec = shortest(mapping, weights, bits)
            if len(complete(prefix, -1, 0).encode()) > max(CAPS):
                continue
            params = dict(**asdict(mapping), bits=bits, clip=clip, codec=codec)
            scores = valid @ weights
            yield from calibrated(prefix, scores, truth, params)


def search(train, dev, kinds=KINDS, widths=WIDTHS):
    """Search character and word features. No access to scores outside dev."""
    train_y, dev_y = targets(train), targets(dev)
    texts = [row.text for row in (*train, *dev)]
    results = {name: Frontier() for name in ("char8", "char", "word", "linear")}
    for kind in kinds:
        corpus = Corpus(texts, kind)
        family = "word" if kind.startswith("word") else "char"
        for width in widths:
            x = corpus.counts(width)
            for presence in (False, True):
                if presence:
                    x.data[:] = 1
                mapping = Map(kind, width, presence)
                fitted = fit_ridge(x[:len(train)], train_y, presence)
                for program in variants(mapping, fitted, x[len(train):], dev_y):
                    results[family].add(program)
                    results["linear"].add(program)
                    if family == "char" and program.params["bits"] == 8:
                        results["char8"].add(program)
    return results
