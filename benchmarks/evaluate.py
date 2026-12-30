"""Evaluate fixed weights on a labeled TSV file."""
from collections import Counter
from pathlib import Path
from timeit import timeit
import tracemalloc

from benchmarks import reference

LABELS = ("friendly", "neutral", "hostile")


def read_data(split):
    path = Path(__file__).resolve().parents[1] / "datasets" / (split + ".tsv")
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        expected, text = line.split("\t", 1)
        if expected not in LABELS or not text.strip():
            raise ValueError(line)
        rows.append((expected, text))
    return rows


def metrics(pairs):
    counts = Counter(pairs)
    correct = sum(counts[k, k] for k in LABELS)
    f1 = []
    for k in LABELS:
        denominator = sum(counts[k, j] + counts[j, k] for j in LABELS)
        f1.append(2 * counts[k, k] / denominator if denominator else 0)
    return correct / sum(counts.values()), sum(f1) / len(f1)


if __name__ == "__main__":
    from benchmarks.legacy import tone

    rows = read_data("test")
    for name, predict in [("always neutral", lambda text: "neutral"),
                          ("original", lambda text: reference.baseline(text)["label"]),
                          ("compact", tone.predict)]:
        accuracy, macro = metrics((y, predict(x)) for y, x in rows)
        print(f"{name}: accuracy={accuracy:.3f} macro-F1={macro:.3f}")

    def batch():
        for _, text in rows:
            tone.predict(text)

    latency = timeit(batch, number=1000) * 1000 / len(rows)
    tracemalloc.start()
    batch()
    peak = tracemalloc.get_traced_memory()[1]
    print(f"{len(rows)} examples, {latency:.2f} us/text, {peak} peak traced bytes/batch")
    print(Path(tone.__file__).stat().st_size, "source bytes")
