"""Compare the shipped predictors and the reference on the historical proxy tasks."""
import argparse
import json
from pathlib import Path

from benchmarks import attacks, politeness, reference
from benchmarks.threeway import fixed_models


def binary(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Need equal, nonempty binary sequences")
    tp = sum(a and b for a, b in zip(actual, predicted))
    fp, fn = sum(predicted) - tp, sum(actual) - tp
    precision, recall, f1 = attacks.metrics(tp, sum(predicted), sum(actual))
    return dict(n=len(actual), tp=tp, fp=fp, fn=fn, tn=len(actual) - tp - fp - fn,
                precision=precision, recall=recall, f1=f1)


def evaluate(directory):
    comments = [(x, y, recipient) for _, x, y, recipient, _ in attacks.load(directory, {"test"})]
    _, _, wiki, seen = politeness.split(politeness.read_archive(directory, "wikipedia"))
    stack = [(x, y) for x, y in politeness.read_archive(directory, "stack-exchange")
             if politeness.key(x) not in seen]
    results = {}
    for name, predict in fixed_models().items():
        hostile = [predict(x) == "hostile" for x, _, _ in comments]
        results[name] = {
            "attack": binary([y for _, y, _ in comments], hostile),
            "recipient": binary([r for _, _, r in comments], hostile),
            "wiki-polite": binary([y == 1 for _, y in wiki], [predict(x) == "friendly" for x, _ in wiki]),
            "stack-polite": binary([y == 1 for _, y in stack], [predict(x) == "friendly" for x, _ in stack]),
        }
    # Each dedicated mode is scored only on its own binary targets.
    attack = [reference.attack(x)["label"] == "attack" for x, _, _ in comments]
    results["reference-attack"] = {
        "attack": binary([y for _, y, _ in comments], attack),
        "recipient": binary([r for _, _, r in comments], attack),
    }
    results["reference-politeness"] = {
        name: binary([y == 1 for _, y in rows],
                     [reference.politeness(x)["label"] == "polite" for x, _ in rows])
        for name, rows in (("wiki-polite", wiki), ("stack-polite", stack))
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", type=Path, help="Write aggregate counts and scores.")
    args = parser.parse_args()
    report = evaluate(args.directory)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for model, rows in report.items():
        for task, row in rows.items():
            print(f"{model:20} {task:13} n={row['n']} precision={row['precision']:.3f} "
                  f"recall={row['recall']:.3f} F1={row['f1']:.3f}")
