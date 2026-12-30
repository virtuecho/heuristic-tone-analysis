"""Exploratory ablation of byte scores, whole words and learned residuals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks import iac
from discovery import train
from discovery.frontier import engine
from discovery.frontier.pareto import Frontier
from research import estimates
from research.frontier import partition

WIDTHS = (157, 251, 321, 367, 509)
WORD_ALPHAS = (64.0, 256.0, 1024.0)
MODES = ("bytes", "words", "independent", "residual")
LIMIT = engine.BUDGET - engine.RELEASE_COST


def select(fit, search):
    fronts = {name: Frontier(LIMIT) for name in MODES}
    for width in WIDTHS:
        modes = MODES if width == WIDTHS[0] else ("bytes", "independent", "residual")
        for name, batch in engine.combined(fit, search, width, 2048.0, WORD_ALPHAS, modes).items():
            fronts[name].extend(batch.points())
    return {name: f.at(LIMIT) for name, f in fronts.items()}


def score_fold(programs, search, score):
    """Only pass the scoring replies to the four fully selected predictors."""
    texts = tuple(row.text for row in search + score)
    outputs, records = {}, {}
    for name, p in programs.items():
        source = engine.rebuild(p.params)
        if source != engine.release(p.source) or len(source.encode()) > engine.BUDGET:
            raise ValueError("Invalid candidate size or recipe")
        labels = engine.predict_source(source, texts)
        if labels != engine.validation_labels(p.params, texts):
            raise ValueError("Reconstructed predictor does not match numeric evaluation")
        inner = estimates.describe(search, {"candidate": labels[:len(search)]})["models"]["candidate"]
        if abs(inner["macro_f1"] - p.score) > 1e-12:
            raise ValueError("Selection score mismatch")
        outputs[name] = labels[len(search):]
        extra = p.params.get("correction", {})
        records[name] = dict(bytes=len(source.encode()), sha256=sha256(source.encode()).hexdigest(),
                             width=p.params["mapping"]["width"], search_macro_f1=p.score,
                             ids=len(p.params["weights"] if name == "words" else extra.get("weights", [])),
                             word_alpha=extra.get("alpha", p.params["alpha"] if name == "words" else None),
                             scale=extra.get("scale"), tree=p.params["tree"], lo=p.params["lo"], hi=p.params["hi"])
    return outputs, records


def describe(rows, guesses):
    data = estimates.describe(rows, guesses)
    draws = estimates.bootstrap([r.discussion for r in rows], [r.label() for r in rows], guesses)
    for name, metric in data["models"].items():
        metric["delta_vs_bytes"] = metric["macro_f1"] - data["models"]["bytes"]["macro_f1"]
        metric["delta_ci95"] = np.percentile(draws[name] - draws["bytes"], [2.5, 97.5]).tolist()
    return data


def run(directory):
    rows = iac.load(directory)[0]["train"]
    if len(rows) != 6157:
        raise ValueError("Expected the original training partition")
    outer, records = [], []
    guesses = {name: [] for name in MODES}
    with threadpool_limits(limits=1):
        for i in range(5):
            fit, search, score = partition(rows, i)
            outputs, record = score_fold(select(fit, search), search, score)
            outer.extend(score)
            records.append(record)
            for name in MODES:
                guesses[name].extend(outputs[name])
        result = dict(folds=records, all=describe(outer, guesses),
                      bootstrap=dict(seed=estimates.SEED, draws=estimates.DRAWS, unit="discussion"))
        for key, short in (("short", True), ("long", False)):
            ids = [i for i, row in enumerate(outer) if (len(row.text.split()) <= 10) == short]
            result[key] = describe([outer[i] for i in ids], {k: [pred[i] for i in ids] for k, pred in guesses.items()})
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=train.HOME / "data")
    print(json.dumps(run(parser.parse_args().data), indent=2, sort_keys=True, allow_nan=False))
