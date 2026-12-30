"""Exploratory length sensitivity of residual classifiers on the same grouped folds."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks import iac
from discovery import train
from discovery.frontier import engine, pareto
from research import combined, estimates
from research.frontier import partition

FACTORS = (1.0, 4.0, 0.5)
RATES = (1, 8, 32)
BASE = "1/standard"


def variants(fit, search):
    for factor in FACTORS:
        frontier = pareto.Frontier(combined.LIMIT)
        for width in combined.WIDTHS:
            results = engine.combined(fit, search, width, 2048.0, combined.WORD_ALPHAS,
                                      ["residual"], short_weight=factor)
            frontier.extend(results["residual"].points())
        base = frontier.at(frontier.limit)
        yield f"{factor:g}/standard", base
        for rate in RATES:
            adjusted = engine.adjust_length(base, search, rate)
            yield f"{factor:g}/{rate}", adjusted.at(adjusted.limit)


def metrics(rows, guesses):
    actual = [r.label() for r in rows]
    draws = estimates.bootstrap([r.discussion for r in rows], actual, guesses)
    stats = estimates.describe(rows, guesses)
    for key, values in stats["models"].items():
        values.pop("by_label")
        values.pop("n")
        values["delta_ci95"] = np.percentile(draws[key] - draws[BASE], [2.5, 97.5]).tolist()
    return stats


def run(directory):
    rows = iac.load(directory)[0]["train"]
    reference = json.loads(Path(__file__).with_name("results").joinpath("combined.json").read_bytes())
    outer, guesses, sizes = [], defaultdict(list), defaultdict(list)
    with threadpool_limits(limits=1):
        for i in range(5):
            fit, search, score = partition(rows, i)
            programs = dict(variants(fit, search))
            if any(p is None for p in programs.values()):
                raise ValueError("No feasible program for one of the twelve settings")
            labels, records = combined.score_fold(programs, search, score)
            if records[BASE]["sha256"] != reference["folds"][i]["residual"]["sha256"]:
                raise ValueError("Reference residual differs from the earlier study")
            outer.extend(score)
            for name, results in labels.items():
                guesses[name].extend(results)
                sizes[name].append(records[name]["bytes"])
        result = dict(all=metrics(outer, guesses), sizes=sizes,
                      predictions_sha256=sha256(json.dumps(guesses, sort_keys=True).encode()).hexdigest())
        for key, short in (("short", True), ("long", False)):
            ids = [i for i, row in enumerate(outer) if (len(row.text.split()) <= 10) == short]
            result[key] = metrics([outer[i] for i in ids], {k: [p[i] for i in ids] for k, p in guesses.items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=train.HOME / "data")
    print(json.dumps(run(parser.parse_args().data), indent=2, sort_keys=True, allow_nan=False))
