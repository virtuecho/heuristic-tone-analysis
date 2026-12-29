"""Compare the one-score classifier with the previous integrated default."""
import argparse
from pathlib import Path

from benchmarks import attacks, politeness, reference
from benchmarks.evaluate import metrics, read_data
from discovery import micro
from src import tone


def evaluate(directory):
    comments = [(x, y, recipient) for _, x, y, recipient, _ in attacks.load(directory, {"test"})]
    _, _, wiki, seen = politeness.split(politeness.read_archive(directory, "wikipedia"))
    stack = [(x, y) for x, y in politeness.read_archive(directory, "stack-exchange")
             if politeness.key(x) not in seen]
    for name, predict in [("reference", lambda x: reference.analyze(x)["label"]),
                          ("compact", tone.predict), ("micro", micro.predict),
                          ("nano", micro.nano_predict)]:
        print(name)
        for split in ("test", "challenge", "context_test"):
            rows = read_data(split)
            pairs = [(y, predict(x)) for y, x in rows]
            print(split, sum(a == b for a, b in pairs), "/", len(rows),
                  "macro-F1=%.3f" % metrics(pairs)[1])
        hostile = [predict(x) == "hostile" for x, _, _ in comments]
        for target, actual, guesses in [
            ("attack", [y for _, y, _ in comments], hostile),
            ("recipient", [r for _, _, r in comments], hostile),
            ("wiki polite", [y == 1 for _, y in wiki], [predict(x) == "friendly" for x, _ in wiki]),
            ("stack polite", [y == 1 for _, y in stack], [predict(x) == "friendly" for x, _ in stack]),
        ]:
            tp = sum(a and b for a, b in zip(actual, guesses))
            p, r, f1 = attacks.metrics(tp, sum(guesses), sum(actual))
            print(f"{target} n={len(actual)} precision={p:.3f} recall={r:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    evaluate(parser.parse_args().directory)
