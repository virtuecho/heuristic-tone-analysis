"""Grouped experiments on the inputs to one byte-limited vector program."""
import argparse
from hashlib import sha256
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
    width = features.id_space(kind)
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


def selectors(fit, search):
    winners = {vectors.FLOOR: reference(fit, search)}
    for selector in ("rank", "refit", "forward", "dual"):
        key = "split" if selector == "rank" else selector
        winners[key+"-1024"] = table(fit, search, "split-word", selector=selector)
    return winners


def positions(fit, search):
    winners = {vectors.FLOOR: reference(fit, search), "split-1024": table(fit, search, "split-word")}
    for kind in features.POSITIONS:
        winners[kind + "-1024"] = table(fit, search, kind)
    return winners


def swap_ends(recipe):
    """Swap the reading of front/back slots without inspecting a single test label."""
    def reverse(key):
        group, low = divmod(key, features.ID_SPACE)
        return low if group == 0 else (3-group) * features.ID_SPACE + low

    return dict(recipe, codes=sorted([reverse(k), c] for k, c in recipe["codes"]))


def measure_position(recipe, texts, predictions):
    ids = [key // features.ID_SPACE for key, _ in recipe["codes"]]
    fields = dict(group_sizes=[ids.count(k) for k in range(recipe["mapping"]["width"] // features.ID_SPACE)])
    if len(fields["group_sizes"]) == 3:
        swapped = swap_ends(recipe)
        labels = engine.validation_labels(swapped, texts)
        source = engine.rebuild(swapped)
        if len(source.encode()) > engine.BUDGET or labels != engine.predict_source(source, texts):
            raise ValueError("Invalid swapped program")
        fields["changed"] = sum(a != b for a, b in zip(labels, predictions, strict=True))
        record = dict(bytes=len(source.encode()), sha256=sha256(source.encode()).hexdigest(), scores_api=True)
        return fields, (labels, record)
    return fields, None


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
            if "selector" in program.params:
                records[name]["selector"] = program.params["selector"]
            kind = program.params["mapping"]["kind"]
            if kind in features.POSITIONS:
                texts = tuple(r.text for r in score)
                info, swapped = measure_position(program.params, texts, predictions[name])
                records[name].update(info)
                if swapped is not None:
                    other = name.replace("edges", "swap")
                    predictions[other], records[other] = swapped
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


def position_pairs():
    pairs = [("split", "floor")]
    for k in ("1", "3"):
        pairs.extend([("edges"+k, "pooled"+k), ("edges"+k, "split"),
                      ("edges"+k, "floor"), ("edges"+k, "swap"+k), ("pooled"+k, "split")])
    return pairs


def selector_pairs():
    return [(a, b) for a in ("refit", "forward", "dual") for b in ("floor", "split")] + [
        ("dual", "forward"), ("dual", "refit"), ("forward", "refit")]


STUDIES = {"tokens": (tokens, token_pairs), "positions": (positions, position_pairs),
           "selectors": (selectors, selector_pairs)}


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
