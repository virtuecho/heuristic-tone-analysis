"""Read pinned ConvoKit archives and evaluate the three politeness bands."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from zlib import crc32

from benchmarks.evaluate import metrics
from discovery.context import classify, fit
from src.politeness import DEFAULT_MODEL, predict
from src.tone import analyze

ARCHIVES = {
    "wikipedia": "90ec6c2c6e05d064a805d2e4be4a8d442f370b31f0025798e8eaf62d0014ba48",
    "stack-exchange": "d5be7586c3f4224cffdb45cf87af17b5ad17c0ed4d2d5f6560bcb201703681a3",
}
BANDS = {-1: "hostile", 0: "neutral", 1: "friendly"}


def read_archive(directory, source):
    name = source + "-politeness-corpus"
    path = Path(directory) / (name + ".zip")
    with path.open("rb") as file:
        if sha256(file.read()).hexdigest() != ARCHIVES[source]:
            raise ValueError(f"Unexpected archive version: {path}")
        with ZipFile(file) as archive, archive.open(name + "/utterances.jsonl") as lines:
            for line in lines:
                row = json.loads(line)
                yield row["text"], row["meta"]["Binary"]


def key(text):
    return " ".join(text.casefold().replace("’", "'").split())


def fold(text):
    return crc32(key(text).encode()) % 10


def split(wiki):
    train, dev, test = [], [], []
    seen = set()
    for text, band in wiki:
        normalized = key(text)
        seen.add(normalized)
        bucket = fold(text)
        group = train if bucket < 6 else dev if bucket < 8 else test
        group.append((text, band))
    return train, dev, test, seen


def report(rows, model):
    pairs = [(BANDS[y], model(text)) for text, y in rows]
    return summarize(pairs)


def summarize(pairs):
    accuracy, macro = metrics(pairs)
    counts = Counter(pairs)
    recall = [counts[y, y] / sum(counts[y, p] for p in BANDS.values()) for y in BANDS.values()]
    return f"accuracy={accuracy:.3f} macro-F1={macro:.3f} recall(-/0/+)=" + "/".join(
        f"{r:.3f}" for r in recall)


def evaluate(rows, learned):
    _, rules, blocks = fit()
    for name, model in [
        ("neutral", lambda x: "neutral"),
        ("standalone", lambda x: analyze(x)["label"]),
        ("context", lambda x: classify(x, rules, blocks)),
        ("learned", lambda x: BANDS[predict(x, learned)]),
    ]:
        print(name, report(rows, model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    model = json.loads(args.model.read_text(encoding="utf8"))
    _, _, test, seen = split(read_archive(args.directory, "wikipedia"))
    external = [(x, y) for x, y in read_archive(args.directory, "stack-exchange")
                if key(x) not in seen]
    for name, rows in [("Wikipedia", test), ("Stack Exchange", external)]:
        print(name, len(rows))
        evaluate(rows, model)
