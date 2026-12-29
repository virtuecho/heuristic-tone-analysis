"""Find a single small signed phrase table for English tone prediction."""
import argparse
import base64
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import zlib

from benchmarks import attacks, politeness, reference
from benchmarks.evaluate import metrics, read_data

# Use the same text transformation for search and standalone inference.
BODY = r'''
def predict(text):
    s=re.sub(r'"[^"]*"|“[^”]*”',' ',text.lower())
    s=' '+re.sub('[^a-z]+',' ',s)
    s=re.sub(r' (not|never|\w+n t) ((an?|so|very) )?\w+','',s)
    n=sum(i-6 for i,g in enumerate(W) if g and re.search(r'\b('+g+r')((?<=\w{3})(s|es|in|ing|ed|ers?))?\b',s))
    return ('neutral','friendly','hostile')[(n>1)-(n<-2)]

if __name__=='__main__':print(predict(' '.join(sys.argv[1:])))
'''


def render(weights):
    weights = prune(weights)
    groups = ['|'.join(sorted(c for c in weights if weights[c] == i)) for i in range(-6, 4)]
    data = ';'.join(groups).encode()
    packed = base64.b85encode(zlib.compress(data, 9)).decode()
    return f"import base64,re,sys,zlib\nW=zlib.decompress(base64.b85decode('{packed}')).decode().split(';')\n" + BODY


def normalize(text):
    text = re.sub(r'"[^"]*"|“[^”]*”', ' ', text.lower())
    text = ' ' + re.sub('[^a-z]+', ' ', text)
    return re.sub(r' (not|never|\w+n t) ((an?|so|very) )?\w+', '', text)


def seeds():
    # The baseline lexicon supplies a cold start. Overlapping signals add.
    w = {c: 3 for c in reference.RULES["courtesy"].split("|")}
    for c in ("shut up", "get lost", "go away", "jerk", "idiot", "screw you"):
        w[c] = -6
    for c in ("hurry up", "do it now", "go die", "kill yourself", "you clown",
              "you are a clown", "you re a clown"):
        w[c] = -3
    # An addressee (-1) and a term like "stupid" (-2) reach the cutoff together.
    for c in ("you", "your", "u", "ur"):
        w[c] = -1
    for c in ("useless", "stupid", "hell", "ass", "dick"):
        w[c] = -2
    # Fold context cues into the same scale as the baseline.
    for cue, y in reference.PHRASES.items():
        if cue in ("clown", "a joke", "to help", "why don't you"):
            continue
        w[cue] = 3 if y == "friendly" else -4
    for cue, value in reference.POLITE["weights"].items():
        if value >= 225 and cue.isalpha():
            w[cue] = 3
    return prune(w)


def vocabulary():
    exclude = {"gay", "homo", "is gay", "sex", "penis", "vagina", "fat", "die", "kill",
               "sick", "stupid", "pig", "balls", "dirty", "ass", "dick", "racist", "nazi",
               "hell", "shut", "clown", "a joke", "are a", "f", "ck", "ur", "lick", "yo",
               "mouth", "hole", "off my", "i hate", "a better", "at url", "take a"}
    pool = set(reference.PHRASES)
    pool.update(c for c, w in reference.ATTACK["weights"].items() if w >= 15)
    pool.update(c for c, w in reference.POLITE["weights"].items() if w >= 100)
    return set(seeds()) | {w for w in pool - exclude if re.fullmatch('[a-z]+( [a-z]+)*', w)}


SUFFIXES = ("s", "es", "in", "ing", "ed", "er", "ers")


def match(text, pool):
    words = normalize(text).split()
    matches = set()
    for i, word in enumerate(words):
        endings = [len(end) for end in SUFFIXES if len(word) - len(end) >= 3 and word.endswith(end)]
        for size in range(1, min(i + 1, 4) + 1):
            cue = " ".join(words[i + 1 - size:i + 1])
            if cue in pool:
                matches.add(cue)
            for length in endings:
                if cue[:-length] in pool:
                    matches.add(cue[:-length])
    return matches


def prune(weights):
    """Drop redundant whole subphrases, but only within an equal-weight group."""
    kept = {}
    for cue in sorted(weights, key=lambda c: (len(c), c)):
        weight = weights[cue]
        if not any(w == weight and f" {short} " in f" {cue} " for short, w in kept.items()):
            kept[cue] = weight
    return kept


def data(directory, matcher=match):
    pool = vocabulary()
    groups = {"train": [], "dev": []}
    for split, text, y, _, _ in attacks.load(directory, groups):
        groups[split].append((matcher(text, pool), "attack" if y else "safe"))
    wiki = politeness.split(politeness.read_archive(directory, "wikipedia"))
    for name, rows in zip(("train", "dev"), wiki[:2]):
        groups[name].extend((matcher(x, pool), "polite" if y == 1 else "other") for x, y in rows)
    for name in ("train", "context_train", "dev"):
        split = "dev" if name == "dev" else "train"
        groups[split].extend((matcher(x, pool), y) for y, x in read_data(name))
    return groups["train"], groups["dev"]


def loss(label, s):
    return {
        "attack": max(0, 5+s)**2,
        "safe": max(0, -s-2)**2,
        "polite": max(0, 3-s)**2,
        "other": max(0, s-1)**2,
        "hostile": max(0, 5+s)**2,
        "friendly": (3-s)**2,
        "neutral": s*s,
    }[label]


def path(rows, local, cost):
    """Grow the phrase table using marginal reduction in weighted loss."""
    totals = Counter(y for _, y in rows)
    importance = {"attack": 1, "safe": 4, "polite": 1, "other": 2}
    scale = {y: importance.get(y, local) / n for y, n in totals.items()}

    @lru_cache(None)
    def delta(y, active):
        score = sum(active)
        return [0 if d in active else (loss(y, score) - loss(y, score + d)) * scale[y]
                for d in range(-6, 4)]

    weights = seeds()
    index = defaultdict(list)
    gains = defaultdict(lambda: [0.] * 10)
    active = []
    for i, (keys, y) in enumerate(rows):
        active.append(frozenset(weights[k] for k in keys if k in weights))
        for key in keys - weights.keys():
            index[key].append(i)
            for j, change in enumerate(delta(y, active[i])):
                gains[key][j] += change

    yield weights.copy()
    while gains:
        value, key, weight = max((max(g) / (1 + len(c))**cost, c, g.index(max(g)) - 6)
                                 for c, g in gains.items())
        if value <= 1e-10:
            break
        del gains[key]
        weights[key] = weight
        # Only messages containing the added phrase can change.
        for i in index[key]:
            if weight in active[i]:
                continue
            keys, y = rows[i]
            before = delta(y, active[i])
            active[i] = active[i] | {weight}
            after = delta(y, active[i])
            for c in keys & gains.keys():
                for j in range(10):
                    gains[c][j] += after[j] - before[j]
        yield weights.copy()


def assess(weights, rows):
    stats = {"attack": [0, 0, 0], "polite": [0, 0, 0]}
    local = []
    for keys, y in rows:
        s = sum({weights[c] for c in keys if c in weights})
        if y in ("attack", "safe"):
            group, pred = "attack", s < -2
        elif y in ("polite", "other"):
            group, pred = "polite", s > 1
        else:
            local.append((y, reference.label(s if s > 1 or s < -2 else 0)))
            continue
        result = stats[group]
        result[0] += pred and y == group
        result[1] += pred
        result[2] += y == group
    return tuple(attacks.metrics(*v)[2] for v in stats.values()) + (metrics(local)[1],)


def search(train, dev, budget):
    best = None
    for local in (0.01, 0.05, 0.2):
        for cost in (0, 0.6):
            choices = []
            for weights in path(train, local, cost):
                size = len(render(weights).encode())
                if size <= budget:
                    choices.append((weights, size))
            if not choices:
                raise ValueError("Budget too small for the seed rules")
            # Compare the fullest candidate and two smaller checkpoints.
            for fraction in (0.6, 0.8, 1):
                weights, size = choices[round((len(choices) - 1) * fraction)]
                scores = assess(weights, dev)
                rank = (sum(scores), -size)
                if best is None or rank > best[0]:
                    best = rank, weights, scores
    _, weights, scores = best
    print("Development F1 (attack, polite, local macro):", *(round(v, 3) for v in scores))
    print(f"{len(prune(weights))} phrases, {len(render(weights).encode())} bytes")
    return render(weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=1000)
    args = parser.parse_args()
    source = search(*data(args.directory), args.budget)
    with args.output.open("x", encoding="utf8") as output:
        output.write(source)
