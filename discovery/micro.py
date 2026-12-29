"""Export an optional two-weight model under a tighter whole-file budget."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

from discovery.compact import assess, data

# Frozen search result for offline export and reproducible comparisons.
PRESET = (
    (1, 'good|help|hi|nice|please|sorry|thank you|thanks|would you'),
    (-2, 'ass|asshole|bitch|cunt|dick|fag|faggot|fuck|fucking|idiot|shit|shut up|stupid|suck'),
)

TEMPLATE = r"""import re,sys
def predict(t):
 n=sum(w for w,p in ((1,'{}'),(-2,'{}')) if re.search(r'\b('+p+r')\b',t.lower()))
 return ('neutral','friendly','hostile','hostile')[n]
if __name__=='__main__':print(predict(' '.join(sys.argv[1:])))
"""


def predict(text):
    """Benchmark the frozen pair of patterns without loading generated code."""
    value = sum(w for w, pattern in PRESET if re.search(r'\b(' + pattern + r')\b', text.lower()))
    return ("neutral", "friendly", "hostile", "hostile")[value]


def render(weights=None):
    if weights is None:
        return TEMPLATE.format(*(pattern for _, pattern in PRESET))
    return TEMPLATE.format(*('|'.join(sorted(c for c in weights if weights[c] == w))
                             for w in (1, -2)))


def match(text, pool):
    # Mirror the whole-word anchors and literal spaces in the exported expression.
    keys = set()
    for span in re.findall(r"\w+(?: \w+)*", text.lower()):
        words = span.split()
        keys.update(words)
        keys.update(a + " " + b for a, b in zip(words, words[1:]))
    return keys & pool


def fit(rows, budget, penalty):
    weights = {"thanks": 1, "please": 1, "thank you": 1, "idiot": -2, "shut up": -2}
    if len(render(weights).encode()) > budget:
        raise ValueError("Budget too small for the micro model")

    # Cover new positives per byte, discounting candidates that also cover negatives.
    index = defaultdict(set)
    targets = {1: set(), -2: set()}
    negatives = {1: set(), -2: set()}
    for i, (keys, label) in enumerate(rows):
        for key in keys:
            index[key].add(i)
        if label in ("polite", "friendly"):
            targets[1].add(i)
        if label in ("other", "neutral", "hostile"):
            negatives[1].add(i)
        if label in ("attack", "hostile"):
            targets[-2].add(i)
        if label in ("safe", "neutral", "friendly"):
            negatives[-2].add(i)

    covered = {1: set(), -2: set()}
    for cue, w in weights.items():
        covered[w].update(index[cue])
    remaining = budget - len(render(weights).encode())
    while remaining > 1:
        options = []
        for cue, ids in index.items():
            cost = len(cue) + 1
            if cost > remaining or cue in weights:
                continue
            for w in (1, -2):
                new = ids - covered[w]
                hits = len(new & targets[w])
                errors = len(new & negatives[w])
                if not hits:
                    continue
                gain = (hits - penalty * errors) / (cost * len(targets[w]))
                if gain > 0:
                    options.append((gain, cue, w))
        if not options:
            break
        _, cue, w = max(options)
        weights[cue] = w
        covered[w].update(index[cue])
        remaining -= len(cue) + 1
    return weights


def search(train, dev, budget=365):
    best = None
    for penalty in (0.25, 0.5, 0.75, 1.0):
        weights = fit(train, budget, penalty)
        # Tripling both weights maps the two bands to the compact evaluator.
        scores = assess({c: 3 * w for c, w in weights.items()}, dev)
        code = render(weights)
        rank = (sum(scores), -len(code.encode()))
        if best is None or rank > best[0]:
            best = rank, code, scores
    _, code, scores = best
    print("Development F1 (attack, polite, local macro):", *(round(v, 3) for v in scores))
    print(f"{len(code.encode())} bytes")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, help="Refit from the public data directory")
    parser.add_argument("--budget", type=int, default=365)
    args = parser.parse_args()
    code = search(*data(args.train, match), args.budget) if args.train else render()
    if len(code.encode()) > args.budget:
        parser.error("The frozen model exceeds this budget. Use --train to refit.")
    with args.output.open("x", encoding="utf8") as output:
        output.write(code)
