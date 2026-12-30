"""Search two integer decision cuts and retain non-dominated whole programs."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from discovery.frontier.encoding import complete


CAPS = (128, 154, 256, 364, 512, 997, 1024)


@dataclass(frozen=True)
class Program:
    source: str
    score: float
    params: dict

    @property
    def size(self):
        return len(self.source.encode())

    def record(self):
        return dict(bytes=self.size, dev_macro_f1=self.score,
                    sha256=sha256(self.source.encode()).hexdigest(), params=self.params)


def decision_cuts(scores, actual):
    """Development-only grid, including zero. Return the best pair at each new byte cost."""
    scores = np.asarray(scores, dtype=np.int64)
    actual = np.asarray(actual)
    if len(actual) != len(scores) or not len(scores):
        raise ValueError("Need aligned nonempty development scores")
    # Evaluate both ways to break ties at the empirical quantiles.
    grid = np.sort(scores)[np.linspace(0, len(scores)-1, 41, dtype=int)]
    cuts = np.unique(np.r_[grid, grid - 1, -1, 0])
    low, high = np.triu_indices(len(cuts), 1)
    total = np.bincount(actual, minlength=3)
    le = np.array([np.searchsorted(np.sort(scores[actual == k]), cuts, side="right") for k in range(3)])
    counts = le.sum(axis=0)
    tp = np.array([total[0] - le[0, high], le[1, high] - le[1, low], le[2, low]])
    predicted = np.array([len(scores) - counts[high], counts[high] - counts[low], counts[low]])
    denom = predicted + total[:, None]
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0).mean(axis=0)
    lengths = np.array([len(str(x)) for x in cuts])
    overhead = lengths[low] + lengths[high]
    # Every deployed predictor returns neutral for empty input.
    guard = (cuts[low] >= 0) | (cuts[high] < 0)
    overhead += guard * len(EMPTY_GUARD)
    best = -1.0
    for size in np.unique(overhead):
        indices = np.flatnonzero(overhead == size)
        winner = indices[f1[indices].argmax()]
        if f1[winner] > best:
            best = float(f1[winner])
            yield best, int(cuts[low[winner]]), int(cuts[high[winner]])


EMPTY_GUARD = "\n if not t.strip():return'neutral'\n "


def calibrated(prefix, scores, actual, params):
    for score, lo, hi in decision_cuts(scores, actual):
        body = prefix
        if not lo < 0 <= hi:
            header = "def predict(t):"
            body = prefix.replace(header, header + EMPTY_GUARD, 1)
        yield Program(complete(body, lo, hi), score, dict(params, lo=lo, hi=hi))


class Frontier:
    """At most one best program per byte length, with a deterministic tie break."""

    def __init__(self, limit=max(CAPS)):
        self.limit = limit
        self.entries = {}
        self.tried = 0

    def add(self, program):
        self.tried += 1
        size = program.size
        if size <= self.limit:
            prev = self.entries.get(size)
            if prev is None or (-program.score, program.source) < (-prev.score, prev.source):
                self.entries[size] = program

    def extend(self, programs):
        for program in programs:
            self.add(program)

    def points(self):
        best = -1.0
        for size in sorted(self.entries):
            candidate = self.entries[size]
            if candidate.score > best:
                best = candidate.score
                yield candidate

    def at(self, cap):
        return next((p for p in reversed(list(self.points())) if p.size <= cap), None)
