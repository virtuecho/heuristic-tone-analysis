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


def fit_ridge(x, y, presence, alpha=32):
    sample_weight = balanced(y)
    if not presence:
        # A few very long messages otherwise dominate the squared residuals.
        counts = np.asarray(x.sum(axis=1)).ravel()
        sample_weight *= np.minimum(1.0, 100 / np.maximum(counts, 1))
    estimator = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=200)
    estimator.fit(x, 1 - y, sample_weight=sample_weight)
    # Two fitted cut points absorb the constant intercept.
    return estimator.coef_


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
