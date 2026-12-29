"""Mine repeated class-exclusive phrases and evaluate a neutral fallback."""
from collections import defaultdict
import re

from benchmarks.evaluate import metrics, read_data
from benchmarks.reference import baseline


def phrases(text):
    for clause in re.split(r"[^\w'\s]+|[\r\n]", text.casefold().replace("’", "'")):
        words = clause.split()
        for size in range(1, 5):
            for i in range(len(words) - size + 1):
                yield " ".join(words[i:i + size])


def learn(rows):
    occurrences = defaultdict(set)
    for i, (_, text) in enumerate(rows):
        for phrase in phrases(text):
            occurrences[phrase].add(i)

    # Prefer the full expression when a fragment covers exactly the same rows.
    rules = {}
    for phrase, ids in sorted(occurrences.items()):
        if len(ids) < 2:
            continue
        labels = {rows[i][0] for i in ids}
        if len(labels) != 1 or "neutral" in labels:
            continue
        rules[phrase] = labels.pop()
    redundant = {part for phrase in rules for part in phrases(phrase)
                 if part != phrase and occurrences[part] == occurrences[phrase]}
    return {p: y for p, y in rules.items() if p not in redundant}


def predict(text, rules):
    base = baseline(text)["label"]
    if base != "neutral":
        return base
    votes = {rules[p] for p in phrases(text) if p in rules}
    return votes.pop() if len(votes) == 1 else base


if __name__ == "__main__":
    rules = learn(read_data("train"))
    print(f"{len(rules)} rules:", rules)
    for split in ("test", "challenge"):
        rows = read_data(split)
        for name, model in [("original", {}), ("fallback", rules)]:
            acc, macro = metrics((y, predict(x, model)) for y, x in rows)
            print(f"{split} {name}: accuracy={acc:.3f} macro-F1={macro:.3f}")
        for y, x in rows:
            result = predict(x, rules)
            if result != baseline(x)["label"]:
                print(f"  expected={y} predicted={result}: {x}")
