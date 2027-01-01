"""Grouped experiments on the inputs to one byte-limited vector program."""
import argparse
import json
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits

from discovery import train
from discovery.frontier import axes, engine, features
from research import vectors
from research.frontier import partition

TOKEN_MAPS = {"words": "word-trim", "split": "split-word", "tagged": "tagged-pair", "pairs": "split-pair"}


def reference(fit, search):
    base = engine.refit_tables(fit, search)
    return vectors.with_floor(vectors.sequential(fit, search, base), search)


def table(fit, search, kind, **overrides):
    corpus = engine._corpus(tuple(r.text for r in fit + search), kind)
    width = 2 * features.ID_SPACE if kind in features.TAGGED_PAIRS else features.ID_SPACE
    options = dict(width=width, alpha=256., modes=("pair",), sizes=(40, 64, 80), gains=(.5,),
                   lengths=vectors.LENGTHS, scores_api=True, limit=engine.BUDGET-engine.RELEASE_COST)
    grid = axes.search(corpus, fit, search, kind=kind, **(options | overrides))["pair"]
    program = grid.at(grid.limit)
    if program is None:
        raise ValueError(f"No scored table fits for {kind}")
    return program


def tokens(fit, search):
    winners = {vectors.FLOOR: reference(fit, search)}
    for name, kind in TOKEN_MAPS.items():
        for binary in (False, True):
            key = name + ("once" if binary else "") + "-1024"
            winners[key] = table(fit, search, kind, presence=binary)
    return winners


def coverage(program, score):
    """Measure lookup coverage only after the fold winners are frozen."""
    recipe = program.params
    active = dict(recipe["codes"])
    mapping = recipe["mapping"]
    by_class = dict.fromkeys(vectors.LABELS, 0)
    for row in score:
        if len(row.text.split()) <= 10:
            ids = features.hashes(row.text, mapping["kind"])
            if any(key % mapping["width"] in active for key in ids):
                by_class[row.label()] += 1
    return by_class


def fold_job(task):
    i, directory, rows, study = task
    fit, search, score = partition(rows, i)
    with threadpool_limits(limits=1):
        winners = study(fit, search)
        predictions, records = vectors.evaluate((winners, {}), search, score)
        for name, program in winners.items():
            if name != vectors.FLOOR:
                records[name]["short_hits"] = coverage(program, score)
    print(f"Completed fold {i}", file=sys.stderr, flush=True)
    return predictions, records


def token_pairs():
    pairs = []
    for name in TOKEN_MAPS:
        pairs.append((name+"once", name))
        for suffix in ("", "once"):
            pairs.append((name+suffix, "floor"))
    for suffix in ("", "once"):
        pairs.extend([(a+suffix, b+suffix) for a, b in
                      (("split", "words"), ("pairs", "tagged"), ("pairs", "split"), ("tagged", "words"))])
    return pairs


STUDIES = {"tokens": (tokens, token_pairs)}


def run(directory, workers, name):
    study, comparisons = STUDIES[name]
    pairs = [(a+"-1024", b+"-1024") for a, b in comparisons()]
    return vectors.run(directory, workers, study, job=fold_job, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=train.HOME / "data")
    parser.add_argument("--workers", type=train.positive, default=min(5, train.available_cpus()))
    parser.add_argument("--study", choices=STUDIES, default="tokens")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.workers, args.study), indent=2, sort_keys=True, allow_nan=False))
