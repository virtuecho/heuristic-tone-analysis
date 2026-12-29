"""Score pairs of authored English replies. Passing requires two correct labels."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re

from benchmarks.evaluate import LABELS
from benchmarks.threeway import fixed_models
from research.frozen import greedy_154, greedy_364, greedy_997, ridge_char, ridge_word

CASES = Path(__file__).resolve().parents[1] / "research/contrasts.tsv"
FAMILIES = ("target", "negation", "attribution", "sense", "sarcasm", "repetition")


def read_cases(path=CASES):
    with path.open(encoding="utf8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    for r in rows:
        if r["family"] not in FAMILIES or any(r[s + "_label"] not in LABELS or not r[s].strip()
                                             for s in ("left", "right")):
            raise ValueError("Invalid contrast case")
        if (r["left_label"] == r["right_label"]) != (r["family"] == "repetition"):
            raise ValueError("Only repetition pairs preserve the label")
        if r["family"] == "target" and bag(r["left"]) != bag(r["right"]):
            raise ValueError("Target pairs require the same multiset of words and punctuation")
    return rows


def bag(text):
    return Counter(re.findall(r"\w+|[^\w\s]", text.lower()))


def models():
    return {**fixed_models(), **{f"always-{label}": (lambda _, y=label: y) for label in LABELS},
            "greedy-154": greedy_154.predict, "greedy-364": greedy_364.predict,
            "greedy-997": greedy_997.predict, "ridge-word": ridge_word.predict,
            "ridge-char": ridge_char.predict}


def score(cases, predict):
    result = {k: dict(pairs=0, passed=0, correct=0, changed=0) for k in (*FAMILIES, "all")}
    for r in cases:
        a, b = predict(r["left"]), predict(r["right"])
        if a not in LABELS or b not in LABELS:
            raise ValueError("Unexpected prediction")
        hits = (a == r["left_label"]) + (b == r["right_label"])
        for key in (r["family"], "all"):
            result[key]["pairs"] += 1
            result[key]["passed"] += hits == 2
            result[key]["correct"] += hits
            result[key]["changed"] += a != b
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--misses", choices=list(models()))
    args = parser.parse_args()
    cases = read_cases()
    if args.misses:
        predict = models()[args.misses]
        for r in cases:
            for side in ("left", "right"):
                actual, predicted = r[side + "_label"], predict(r[side])
                if actual != predicted:
                    print(f"{r['family']:<12} expected={actual:<8} predicted={predicted:<8} {r[side]}")
    else:
        print("Correct pairs by family, followed by correct individual messages.")
        print(f"{'model':<18}", *(f"{k:>11}" for k in (*FAMILIES, "all", "messages")))
        for name, predict in models().items():
            s = score(cases, predict)
            print(f"{name:<18}", *(f"{s[k]['passed']:11d}" for k in (*FAMILIES, "all")),
                  f"{s['all']['correct']:11d}")
