"""Primary three-class regression checks and shared confusion-matrix metrics."""
from collections import Counter
from pathlib import Path

from benchmarks import reference
from benchmarks.evaluate import LABELS, read_data
from benchmarks.fixed import large, medium, small
from benchmarks.legacy import micro, nano, tone

FIXED = {
    "lexicon-154": small,
    "lexicon-364": medium,
    "lexicon-997": large,
    "nano": nano,
    "micro": micro,
    "tone": tone,
}
REGRESSION = ("test", "challenge", "context_test")


def constant_models(train_labels):
    counts = Counter(train_labels)
    majority = max(LABELS, key=counts.__getitem__)
    return {"always-neutral": lambda _: "neutral", "train-majority": lambda _: majority}


def fixed_models():
    models = {name: module.predict for name, module in FIXED.items()}
    models["reference"] = lambda text: reference.analyze(text)["label"]
    return models


def sizes():
    return {name: Path(module.__file__).stat().st_size
            for name, module in {**FIXED, "reference": reference}.items()}


def confusion(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Need equal, nonempty label sequences")
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for y, p in zip(actual, predicted):
        matrix[LABELS.index(y)][LABELS.index(p)] += 1
    return matrix


def summary(matrix):
    total = sum(map(sum, matrix))
    by_label = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        by_label[label] = {
            "support": support,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
        }
    return {
        "n": total, "matrix": matrix, "by_label": by_label,
        "accuracy": sum(matrix[i][i] for i in range(len(LABELS))) / total,
        "macro_f1": sum(v["f1"] for v in by_label.values()) / len(LABELS),
    }


def regression():
    models = constant_models(y for name in ("train", "context_train") for y, _ in read_data(name))
    models.update(fixed_models())
    result = {}
    for split in REGRESSION + ("pooled",):
        files = REGRESSION if split == "pooled" else (split,)
        rows = [row for file in files for row in read_data(file)]
        actual = [y for y, _ in rows]
        result[split] = {name: summary(confusion(actual, [fn(x) for _, x in rows]))
                         for name, fn in models.items()}
    return result


if __name__ == "__main__":
    results = regression()
    print("Local regression only. Per-split macro-F1; final column is pooled accuracy.")
    print(f"{'model':<18} {'bytes':>7}", *(f"{k:>12}" for k in results), "    accuracy")
    budget = sizes()
    for name, report in results["pooled"].items():
        print(f"{name:<18} {budget.get(name, '-'):>7}",
              *(f"{r[name]['macro_f1']:12.3f}" for r in results.values()),
              f"{report['accuracy']:12.3f}")
