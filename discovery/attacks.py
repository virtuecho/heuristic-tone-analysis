"""Fit sparse integer-weight rules for personal attack detection."""
import argparse
from collections import Counter, defaultdict
import json
from math import exp, log, sqrt
from pathlib import Path

from benchmarks.attacks import load, metrics
from benchmarks.reference import features, points


def cues(text):
    return {x for x in features(text) if x.count(" ") < 2 and len(x) <= 32}


def postings(rows, limit):
    counts, positives = Counter(), Counter()
    for text, target in rows:
        keys = cues(text)
        counts.update(keys)
        if target:
            positives.update(keys)
    prior = sum(y for _, y in rows) / len(rows)

    def rank(cue):
        n = counts[cue]
        return -abs(positives[cue] - prior * n) / sqrt(n + 10), cue

    selected = sorted((c for c in counts if counts[c] >= 30), key=rank)[:limit]
    del counts, positives
    index = {c: [] for c in selected}
    for i, (text, _) in enumerate(rows):
        for c in cues(text) & index.keys():
            index[c].append(i)
    return index


def fit(index, targets, steps=6):
    # A regularized Newton step per binary cue, including an unpenalized intercept.
    total = sum(targets)
    bias = log(total / (len(targets) - total))
    values = [bias] * len(targets)
    weights = dict.fromkeys(index, 0.)
    for _ in range(steps):
        for cue, ids in [(None, range(len(values))), *index.items()]:
            gradient = -3 * weights.get(cue, 0)
            curvature = 3 if cue else 0
            for i in ids:
                p = 1 / (1 + exp(-values[i]))
                gradient += targets[i] - p
                curvature += p * (1 - p)
            delta = max(-2, min(2, gradient / curvature))
            if cue:
                weights[cue] += delta
            for i in ids:
                values[i] += delta
    # The development threshold absorbs the intercept.
    return {c: round(w * 20) for c, w in weights.items() if round(w * 20)}


def calibrate(scored):
    counts = defaultdict(Counter)
    for value, y in scored:
        counts[value][y] += 1
    actual = sum(y for _, y in scored)
    tp = predicted = 0
    best = None
    for threshold in sorted(counts, reverse=True):
        tp += counts[threshold][True]
        predicted += sum(counts[threshold].values())
        precision, recall, f1 = metrics(tp, predicted, actual)
        best = max(best or (), (f1, precision, recall, threshold))
    return best


def direct_gate(examples):
    # Fit a second threshold for attacks directed at the recipient.
    # F0.5 gives precision more weight than recall.
    actual = sum(y for _, _, y in examples)
    best = None
    for minimum in range(0, 41, 2):
        counts = defaultdict(Counter)
        for value, peak, y in examples:
            if peak >= minimum:
                counts[value][y] += 1
        tp = predicted = 0
        for threshold in sorted(counts, reverse=True):
            tp += counts[threshold][True]
            predicted += sum(counts[threshold].values())
            f = 5 * tp / (4 * predicted + actual)
            best = max(best or (), (f, minimum, threshold))
    return list(best[1:])


def search(train, dev):
    index = postings(train, 4096)
    targets = [y for _, y in train]
    cached = [(cues(x) & index.keys(), y) for x, y, _ in dev]
    options = []
    for size in (64, 128, 256, 512, 1024, 2048, 4096):
        weights = fit(dict(list(index.items())[:size]), targets)
        f1, p, r, threshold = calibrate([(points(c, weights), y) for c, y in cached])
        print(f"{len(weights)} cues P={p:.4f} R={r:.4f} F1={f1:.4f} cut={threshold}", flush=True)
        options.append((f1, {"weights": weights, "threshold": threshold}))
    best = max(f for f, _ in options)
    model = next(m for f, m in options if best - f <= 0.005)
    weights = model["weights"]
    examples = []
    for (keys, _), (_, _, recipient) in zip(cached, dev):
        peak = max((weights.get(key, 0) for key in keys), default=0)
        examples.append((points(keys, weights), peak, recipient))
    model["gate"] = direct_gate(examples)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--export", type=Path, required=True)
    args = parser.parse_args()
    groups = {"train": [], "dev": []}
    for split, text, y, recipient, _ in load(args.directory, groups):
        groups[split].append((text, y) if split == "train" else (text, y, recipient))
    print({k: (len(v), sum(row[1] for row in v)) for k, v in groups.items()}, flush=True)
    model = search(**groups)
    with args.export.open("x", encoding="utf8") as stream:
        json.dump(model, stream, sort_keys=True, separators=(",", ":"))
