"""Select a compact additive rule set on Wikipedia requests only."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from math import sqrt
from pathlib import Path

from benchmarks.politeness import read_archive, split
from benchmarks.reference import features, points


def candidates(rows):
    # Fit the remaining ordinal error one binary cue at a time. The penalty
    # shrinks rare cues and the small step allows correlated cues to compete.
    index = defaultdict(list)
    residuals = []
    for i, (text, band) in enumerate(rows):
        residuals.append(float(band))
        for cue in features(text):
            index[cue].append(i)
    active = {c: ids for c, ids in sorted(index.items()) if len(ids) >= 5}
    if not active:
        raise ValueError("No repeated training cues")
    scale = {c: sqrt(len(ids) + 10) for c, ids in active.items()}
    weights = defaultdict(float)
    for step in range(1, 257):
        _, cue = max((abs(sum(residuals[i] for i in ids)) / scale[c], c)
                        for c, ids in active.items())
        ids = active[cue]
        delta = 0.5 * sum(residuals[i] for i in ids) / (len(ids) + 10)
        weights[cue] += delta
        for i in ids:
            residuals[i] -= delta
        if step in (16, 32, 64, 128, 256):
            yield {c: round(w * 1000) for c, w in weights.items() if round(w * 1000)}


def calibrate(scored):
    # Count each class on either side of a cut without rescanning every message.
    by_band = [sorted(v for v, y in scored if y == k) for k in (-1, 0, 1)]
    totals = [len(values) for values in by_band]
    if not all(totals):
        raise ValueError("Development data must contain all three bands")
    cuts = range(-500, 501, 25)
    below = {t: [bisect_left(v, t) for v in by_band] for t in cuts}
    above = {t: [len(v) - bisect_right(v, t) for v in by_band] for t in cuts}
    best = None
    for low in cuts:
        for high in cuts:
            if high < low:
                continue
            left, right = below[low], above[high]
            middle = [n - l - r for n, l, r in zip(totals, left, right)]
            macro = sum(2 * col[i] / (totals[i] + sum(col))
                        for i, col in enumerate((left, middle, right))) / 3
            if best is None or macro > best[0]:
                best = macro, (low, high)
    return best


def train_model(train, dev, verbose=False):
    cached = [(features(x), y) for x, y in dev]
    best = None
    for weights in candidates(train):
        macro, thresholds = calibrate([(points(c, weights), y) for c, y in cached])
        if verbose:
            print(f"dev: {len(weights)} cues, macro-F1={macro:.3f}, thresholds={thresholds}")
        if best is None or macro > best[0]:
            best = macro, {"thresholds": thresholds, "weights": weights}
    return best[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the ConvoKit ZIP files")
    parser.add_argument("--export", type=Path, help="Write a new JSON file without overwriting")
    args = parser.parse_args()
    train, dev, _, _ = split(read_archive(args.directory, "wikipedia"))
    print(f"Wikipedia train={len(train)} dev={len(dev)}")
    model = train_model(train, dev, verbose=True)
    data = json.dumps(model, sort_keys=True, separators=(",", ":")).encode()
    print(f"{len(model['weights'])} cues, {len(data)} model bytes")
    if args.export:
        with args.export.open("xb") as output:
            output.write(data)
