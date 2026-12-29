"""Search only the development set. Maximize macro-F1, then accuracy, then minimize the L1 norm."""
from itertools import product

from benchmarks.evaluate import metrics, read_data
from benchmarks.reference import evidence, label, score


def search():
    rows = [(y, evidence(x)) for y, x in read_data("dev")]
    candidates = list(product(range(5), range(-4, 1), range(-4, 1)))

    def rank(weights):
        accuracy, macro = metrics((y, label(score(hits, weights))) for y, hits in rows)
        return macro, accuracy, -sum(map(abs, weights))

    best = max(candidates, key=rank)
    print(f"{len(candidates)} candidates, dev macro-F1={rank(best)[0]:.3f}")
    print("WEIGHTS =", best)


if __name__ == "__main__":
    search()
