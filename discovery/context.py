"""Learn when to suppress a phrase vote using its local context."""
from collections import defaultdict
import re

from benchmarks.evaluate import metrics, read_data
from discovery.phrases import learn, predict
from benchmarks.reference import baseline

TOKEN = re.compile(r"\w+(?:'\w+)*|[^\w\s]")
QUOTE = re.compile(r'"[^"\n]*"|“[^”\n]*”')


def matches(text, rules):
    text = text.casefold().replace("’", "'")
    quotes = list(QUOTE.finditer(text))
    tokens = list(TOKEN.finditer(text))
    skip_until = 0
    for i, start in enumerate(tokens):
        if i < skip_until:
            continue
        for end in reversed(tokens[i:i + 4]):
            phrase = " ".join(text[start.start():end.end()].split())
            if phrase not in rules:
                continue
            features = set()
            if i and tokens[i - 1].group()[0].isalnum():
                features.add("before=" + tokens[i - 1].group())
            if any(q.start() < start.start() and end.end() < q.end() for q in quotes):
                features.add("quoted")
            yield phrase, features
            skip_until = i + len(phrase.split())
            break


def learn_blocks(rows, rules):
    support = defaultdict(set)
    for i, (_, text) in enumerate(rows):
        for _, features in matches(text, rules):
            for feature in features:
                support[feature].add(i)
    return {key for key, ids in support.items()
            if len(ids) >= 2 and all(rows[i][0] == "neutral" for i in ids)}


def classify(text, rules, blocks):
    base = baseline(text)["label"]
    if base != "neutral":
        return base
    votes = {rules[p] for p, features in matches(text, rules) if not features & blocks}
    return votes.pop() if len(votes) == 1 else base


def fit():
    train = read_data("train")
    original = learn(train)
    extra = read_data("context_train")
    # Reserve new neutral examples for learning exceptions to existing cues.
    candidates = learn(train + [(y, x) for y, x in extra if y != "neutral"])
    rules = {p: y for p, y in candidates.items() if p in original or len(p.split()) >= 3}
    return original, rules, learn_blocks(train + extra, rules)


if __name__ == "__main__":
    original, rules, blocks = fit()
    print(len(rules), "rules", sorted(blocks))
    for split in ("test", "challenge", "context_test"):
        rows = read_data(split)
        for name, model in [("v2", lambda x: predict(x, original)),
                            ("expanded", lambda x: classify(x, rules, set())),
                            ("context", lambda x: classify(x, rules, blocks))]:
            pairs = [(y, model(x)) for y, x in rows]
            acc, macro = metrics(pairs)
            print(f"{split} {name}: {sum(y == p for y, p in pairs)}/{len(rows)} macro-F1={macro:.3f}")
        for y, x in rows:
            if y != classify(x, rules, blocks):
                print("  miss:", x)
