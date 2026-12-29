"""Compare fixed cues, recalibration and retraining on Stack Exchange."""
import argparse
import json
from pathlib import Path

from benchmarks.politeness import BANDS, fold, read_archive, summarize
from discovery.politeness import calibrate, train_model
from src.politeness import DEFAULT_MODEL, features, predict, score


def partitions(rows):
    groups = [[] for _ in range(10)]
    for row in rows:
        groups[fold(row[0])].append(row)
    for test in range(10):
        dev = (test + 1) % 10
        train = [row for i, group in enumerate(groups) if i not in (dev, test) for row in group]
        yield train, groups[dev], groups[test]


def compare(rows, frozen):
    results = {"frozen": [], "recalibrated": [], "retrained": []}
    for train, dev, test in partitions(rows):
        _, cuts = calibrate([(score(features(x), frozen["weights"]), y) for x, y in dev])
        models = {
            "frozen": frozen,
            "recalibrated": dict(frozen, thresholds=cuts),
            "retrained": train_model(train, dev),
        }
        for name, model in models.items():
            results[name].extend((BANDS[y], BANDS[predict(x, model)]) for x, y in test)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = read_archive(args.directory, "stack-exchange")
    frozen = json.loads(DEFAULT_MODEL.read_text(encoding="utf8"))
    for name, pairs in compare(rows, frozen).items():
        print(name, len(pairs), summarize(pairs))
