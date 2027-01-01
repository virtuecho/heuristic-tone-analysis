"""Calibrate one neutral half-width without changing direction or reading validation labels."""
from collections import Counter, defaultdict
from fractions import Fraction

from benchmarks.evaluate import LABELS


def predict(direction, width):
    return LABELS[1] if abs(direction) <= width else LABELS[0] if direction > 0 else LABELS[2]


def calibrate(directions, labels):
    """Sweep tied magnitudes together. On equal macro F1 prefer the smallest width."""
    # Initially all directions have a sign, including zero. Move zero into
    # neutral before scoring the first legal cut. Compare fractions exactly.
    bins = defaultdict(Counter)
    support, counts, hits = Counter(), Counter(), Counter()
    for d, label in zip(directions, labels, strict=True):
        side = LABELS[0] if d > 0 else LABELS[2]
        support[label] += 1
        counts[side] += 1
        hits[side] += label == side
        bins[abs(int(d))][side, label] += 1
    if not support:
        raise ValueError("A neutral width requires search examples")
    best, width = -1, 0
    for limit in sorted({0, *bins}):
        for (side, label), n in bins[limit].items():
            counts[side] -= n
            counts[LABELS[1]] += n
            hits[side] -= n * (label == side)
            hits[LABELS[1]] += n * (label == LABELS[1])
        score = sum(Fraction(hits[k], max(1, support[k] + counts[k])) for k in LABELS)
        if score > best:
            best, width = score, limit
    return width
