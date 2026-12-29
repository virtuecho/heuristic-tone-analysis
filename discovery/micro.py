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


NANO_PRESET = ('fag|fuck|idiot|shit|shut up|suck', '\\bplease|help|thank')
NANO = """import re
def predict(t):s=re.search;return s('{}',t,2)and'hostile'or s(r'{}',t,2)and'friendly'or'neutral'
"""


def nano_match(text, pool):
    # Only use constrained literal stems. A boundary protects "displeased".
    lower = text.lower()
    hits = {c for c in pool if len(c) >= 3 and c != "please" and c in lower}
    if re.search(r"\bplease", lower):
        hits.add(r"\bplease")
    if "thank" in lower:
        hits.add("thank")
    return hits


def nano_predict(text):
    attack, friendly = NANO_PRESET
    if re.search(attack, text, re.I):
        return "hostile"
    return "friendly" if re.search(friendly, text, re.I) else "neutral"


def nano_render(weights=None):
    if weights is None:
        return NANO.format(*NANO_PRESET)
    return NANO.format(*("|".join(sorted(c for c in weights if weights[c] == w))
                         for w in (-2, 1)))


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


def fit(rows, budget, penalty, nano=False):
    weights = {"thanks": 1, "please": 1, "thank you": 1, "idiot": -2, "shut up": -2}
    if nano:
        weights = {"thank": 1, r"\bplease": 1, "shut up": -2}
    initial = len((nano_render if nano else render)(weights).encode())
    if initial > budget:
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
    remaining = budget - initial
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


def search(train, dev, budget=365, nano=False):
    best = None
    for penalty in (0.25, 0.5, 0.75, 1.0):
        weights = fit(train, budget, penalty, nano)
        # Tripling both weights maps the two bands to the compact evaluator.
        scores = assess({c: 3 * w for c, w in weights.items()}, dev)
        code = (nano_render if nano else render)(weights)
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
    parser.add_argument("--budget", type=int, default=365,
                        help="Maximum file size in bytes. Below 364, export a function without a CLI.")
    args = parser.parse_args()
    if args.budget < 154:
        parser.error("The smallest supported budget is 154 bytes.")
    nano = args.budget < len(render().encode())
    if args.train:
        rows = data(args.train, nano_match if nano else match)
        code = search(*rows, args.budget, nano)
    else:
        code = nano_render() if nano else render()
    print(f"Writing {len(code.encode())} bytes to {args.output}")
    with args.output.open("x", encoding="utf8") as output:
        output.write(code)
