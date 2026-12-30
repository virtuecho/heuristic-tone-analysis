"""Search two integer decision cuts and retain non-dominated whole programs."""
from dataclasses import dataclass
from functools import lru_cache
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


@lru_cache(maxsize=8)
def grid_positions(length):
    return np.linspace(0, length - 1, 41, dtype=int)


@lru_cache(maxsize=85)
def cut_pairs(length):
    # The 41 quantiles, their predecessors and two fixed cuts give at most 84.
    return np.triu_indices(length, 1)


def decision_cuts(scores, actual):
    """Development-only grid, including zero. Return the best pair at each new byte cost."""
    scores = np.asarray(scores, dtype=np.int64)
    actual = np.asarray(actual)
    if len(actual) != len(scores) or not len(scores):
        raise ValueError("Need aligned nonempty development scores")
    grid = np.sort(scores)[grid_positions(len(scores))]
    cuts = np.unique(np.concatenate((grid, grid - 1, [-1, 0])))
    low, high = cut_pairs(len(cuts))
    total = np.bincount(actual, minlength=3)
    friendly, neutral, hostile = [np.searchsorted(np.sort(scores[actual == k]), cuts, side="right")
                                  for k in range(3)]
    counts = friendly + neutral + hostile
    left, right = counts[low], counts[high]
    # Each denominator is support + predicted count. A zero denominator
    # necessarily has zero true positives and contributes zero to macro-F1.
    a = 2 * (total[0] - friendly[high]) / np.maximum(total[0] + len(scores) - right, 1)
    b = 2 * (neutral[high] - neutral[low]) / np.maximum(total[1] + right - left, 1)
    c = 2 * hostile[low] / np.maximum(total[2] + left, 1)
    f1 = (a + b + c) / 3

    lengths = np.array([len(str(int(x))) for x in cuts])
    costs = lengths[low] + lengths[high]
    costs += ((cuts[low] >= 0) | (cuts[high] < 0)) * len(EMPTY_GUARD)
    maxima = np.full(costs.max() + 1, -1.0)
    np.maximum.at(maxima, costs, f1)
    best = -1.0
    for size in np.flatnonzero(maxima >= 0):
        if maxima[size] > best:
            best = float(maxima[size])
            winner = np.argmax((costs == size) & (f1 == best))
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
