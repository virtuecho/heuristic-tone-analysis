"""Pinned Wikimedia Personal Attacks data and binary metrics."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

FILES = {
    "attack_annotated_comments.tsv": "35348ef473842424f78bee54e83125064eddfbc250ebe49b4258a462a2509126",
    "attack_annotations.tsv": "eb97decf252083d359273fe358d7b212614ead2119310c10601fd575fb91b5cf",
}


def records(directory, name):
    path = Path(directory) / name
    if sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected archive version: {path}")
    with path.open(encoding="utf8") as stream:
        next(stream)
        for line in stream:
            yield line.rstrip("\n").split("\t")


def load(directory, splits):
    totals, attacks, quotes, direct = Counter(), Counter(), Counter(), Counter()
    for rid, _, quote, recipient, _, _, attack in records(directory, "attack_annotations.tsv"):
        totals[rid] += 1
        attacks[rid] += attack == "1.0"
        direct[rid] += recipient == "1.0"
        quotes[rid] += quote == "1.0"
    groups = {name: [] for name in ("train", "dev", "test")}
    for rid, text, *_, split in records(directory, "attack_annotated_comments.tsv"):
        text = text.replace("NEWLINE_TOKEN", "\n").replace("TAB_TOKEN", "\t").replace("`", '"')
        groups[split].append((rid, text))
    seen = set()
    for split, rows in groups.items():
        for rid, text in rows:
            key = " ".join(text.casefold().replace("’", "'").split())
            if key in seen or not key:
                continue
            seen.add(key)
            if split in splits:
                half = totals[rid] / 2
                yield split, text, attacks[rid] > half, direct[rid] > half, quotes[rid] >= 2


def metrics(tp, predicted, actual):
    precision = tp / predicted if predicted else 0
    recall = tp / actual if actual else 0
    f1 = 2 * tp / (predicted + actual) if predicted + actual else 0
    return precision, recall, f1


def evaluate(directory):
    from benchmarks.reference import analyze, attack, baseline

    rows = [(text, y, direct, quote)
            for _, text, y, direct, quote in load(directory, {"test"})]
    print("test / attack / recipient / quote flags (2+):", len(rows),
          *(sum(row[i] for row in rows) for i in (1, 2, 3)))
    predictions = {"original": [], "attack only": [], "combined": []}
    for text, *_ in rows:
        predictions["original"].append(baseline(text)["label"] == "hostile")
        predictions["attack only"].append(attack(text)["label"] == "attack")
        predictions["combined"].append(analyze(text)["label"] == "hostile")
    for name, predicted in predictions.items():
        for i, target in enumerate(("attack", "recipient"), 1):
            tp = sum(p and row[i] for p, row in zip(predicted, rows))
            p, r, f = metrics(tp, sum(predicted), sum(row[i] for row in rows))
            print(f"{name} vs {target}: P={p:.3f} R={r:.3f} F1={f:.3f}")
        quoted = [p for p, row in zip(predicted, rows) if row[3] and not row[2]]
        print(f"{name} quote flags (2+) without recipient majority: {sum(quoted)}/{len(quoted)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    evaluate(parser.parse_args().directory)
