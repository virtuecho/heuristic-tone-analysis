"""Grouped experiments on the inputs to one byte-limited vector program."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from discovery import train
from discovery.frontier import axes, band, engine, features, linear, pareto, residual, style, word_width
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


def ablations(fit, search):
    from research.joint import paired_f1

    original = reference(fit, search)
    base = engine.direct_lookup(original)
    spec = base.params["style"]
    texts = tuple(r.text for r in search)
    d, w = style.coordinates(spec, engine.margin(base.params, texts), texts).T
    truth = linear.targets(search)
    labels = [r.label() for r in search]
    prefix = style.prefix(base.params)
    grids = {name: pareto.Frontier(engine.BUDGET-engine.RELEASE_COST) for name in ("fixed", "shift", "gain")}
    for name in ("shift", "gain"):
        grids[name].add(base)
    for factor in (0, 1, 2, 4, 8):
        offsets = factor*w // 2
        shift = band.calibrate(d, labels, offsets=offsets)
        widths = np.maximum(0, offsets + shift)
        score = paired_f1(d, widths[None, :], truth)[0]
        choice = dict(spec)
        if factor and "evidence" in spec:
            extra = spec["evidence"]
            adjusted = [min(0, -((-e)*factor // 2 + shift)) for e in extra["values"]]
            choice["evidence"] = dict(extra, values=adjusted)
        else:
            choice.pop("evidence", None)
            table = [[x, min(0, -((-e)*factor // 2 + shift))] for x, e in spec["points"]]
            choice.update(compact=True, points=table)
        params = dict(base.params, style=choice, calibration=[factor, shift])
        program = pareto.Program(style.render(prefix, choice), float(score), params)
        grids["gain"].add(program)
        if factor == 0:
            grids["fixed"].add(program)
        elif factor == 2:
            grids["shift"].add(program)
    return {vectors.FLOOR: original, **{k+"-1024": g.at(g.limit) for k, g in grids.items()}}


def ramps(fit, search):
    from research.joint import paired_f1

    original = reference(fit, search)
    base = engine.direct_lookup(original)
    texts = tuple(r.text for r in search)
    spec = base.params["style"]
    d, w = style.coordinates(spec, engine.margin(base.params, texts), texts).T
    active = engine.word_sums(base.params["correction"], texts) != 0
    lengths = np.array([len(t.split()) for t in texts])
    truth = linear.targets(search)
    prefix = style.prefix(base.params)
    names = ("shared", "missing", "active", "separate")
    grids = {name: pareto.Frontier(engine.BUDGET - engine.RELEASE_COST) for name in names}
    for grid in grids.values():
        grid.add(base)
    rates = [0] + [sign * 2**i for i in range(7) for sign in (1, -1)]
    pairs = [(a, b) for a in rates for b in rates if a or b]
    slope = np.asarray(pairs)[:, active.astype(int)]
    for k in (4, 7, 11, 16, 24, 32):
        widths = np.maximum(0, w + slope*np.maximum(0, k-lengths))
        for (a, b), f1 in zip(pairs, paired_f1(d, widths, truth), strict=True):
            if f1 <= base.score + 1e-12:
                continue
            choice = dict(spec, ramp=[k, a, b])
            program = pareto.Program(style.render(prefix, choice), float(f1), dict(base.params, style=choice))
            grids["separate"].add(program)
            if a == b:
                grids["shared"].add(program)
            elif not b:
                grids["missing"].add(program)
            elif not a:
                grids["active"].add(program)
    return {vectors.FLOOR: original, **{k+"-1024": g.at(g.limit) for k, g in grids.items()}}


def mixtures(fit, search):
    winners = {vectors.FLOOR: reference(fit, search)}
    for split, name in ((False, "trimmed"), (True, "mixed")):
        for once in (False, True):
            params = engine.refit_tables(fit, search, split=split, presence=once)
            base = engine.direct_lookup(params)
            front = engine.style_search(fit, search, base, modes=("separate",), scores_api=True,
                                        require_scores=True, **engine.RELEASE_GRID)["separate"]
            best = front.at(front.limit)
            if best is None:
                raise ValueError("No scored style model fits this fold")
            key = name + ("once" if once else "") + "-1024"
            winners[key] = vectors.with_floor(best, search)
    return winners


def residuals(fit, search):
    original = reference(fit, search)
    base = engine.direct_lookup(original)
    texts = tuple(r.text for r in fit + search)
    fronts = residual.search(base, engine._corpus(texts, "word-trim"), engine.margin(base.params, texts),
                             fit, search, engine.BUDGET - engine.RELEASE_COST)
    models = {name + "-1024": grid.at(grid.limit) for name, grid in fronts.items()}
    return {vectors.FLOOR: original, **models}


def widths(fit, search):
    from research.joint import paired_f1

    original = reference(fit, search)
    params = engine.direct_lookup(original).params
    spec = dict(params["style"], compact=True)
    spec.pop("evidence", None)
    base = dict(params, style=spec)
    texts = tuple(r.text for r in fit + search)
    directions, den = word_width.inputs(base, texts, engine.margin(base, texts))
    x = word_width.counts(base, engine._corpus(texts, "word-trim"))
    n = len(fit)
    width = word_width.band(base)
    truth = linear.targets(search)

    def candidate(recipe, delta=None):
        source = style.render(style.prefix(recipe), spec) if delta is None else word_width.render(recipe)
        bands = np.full(len(search), width) if delta is None else np.maximum(0, width + 16*delta // den[n:])
        score = paired_f1(directions[n:], bands[None, :], truth)[0]
        return pareto.Program(source, float(score), recipe)

    fixed = candidate(base)
    models = {vectors.FLOOR: original, "constant-1024": fixed}
    for name in ("neutrality", "conditional"):
        weights = word_width.coefficients(x[:n], linear.targets(fit), base["correction"]["alpha"],
                                          directions[:n] if name == "conditional" else None)
        grid = pareto.Frontier(engine.BUDGET-engine.RELEASE_COST)
        grid.add(fixed)
        for peak in word_width.PEAKS:
            codes = word_width.quantized(weights, peak)
            recipe = dict(base, word_width=dict(method=name, peak=peak, weights=codes))
            grid.add(candidate(recipe, x[n:] @ codes))
        models[name+"-1024"] = grid.at(grid.limit)
    return models


def verify_directions(winners, records, score, *, peaks=False):
    texts = tuple(r.text for r in score)
    original = None
    for key, p in winners.items():
        _, pairs = engine.predict_source(engine.rebuild(p.params), texts, with_scores=True)
        if original is None:
            original = pairs
        if any(a[0] != b[0] for a, b in zip(original, pairs, strict=True)):
            raise ValueError("Width calibration changed a frozen direction")
        records[key]["width_changes"] = sum(a[1] != b[1] for a, b in zip(original, pairs, strict=True))
        if peaks:
            records[key]["peak"] = p.params.get("word_width", {}).get("peak", 0)


def losses(fit, search):
    winners = {vectors.FLOOR: reference(fit, search)}
    for loss in ("ridge", "logistic"):
        for binary, joint, suffix in ((False, False, ""), (True, False, "once"), (False, True, "joint")):
            name = ("split" if loss == "ridge" else "logit") + suffix
            winners[name+"-1024"] = table(fit, search, "split-word", loss=loss, presence=binary,
                                          joint_rank=joint)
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
        if study is mixtures:
            for name, p in winners.items():
                mapping = features.correction_map(p.params["correction"])
                records[name]["tokens"] = dict(kind=mapping.kind, presence=mapping.presence)
        if study in (widths, ramps, ablations):
            verify_directions(winners, records, score, peaks=study is widths)
        for name, program in winners.items():
            if "axes" in program.params:
                records[name]["short_hits"] = coverage(program, score)
            for field in ("selector", "loss", "calibration"):
                if field in program.params:
                    records[name][field] = program.params[field]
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


def width_pairs():
    return [("constant", "floor"), ("neutrality", "constant"), ("conditional", "constant"),
            ("neutrality", "floor"), ("conditional", "floor"), ("conditional", "neutrality")]


def residual_pairs():
    return [(key, "floor") for key in residual.MODES] + [("coupled", "direction"), ("coupled", "width")]


def loss_pairs():
    return [("logit"+suffix, base) for suffix in ("", "once", "joint")
            for base in ("split"+suffix, "floor")] + [("logitjoint", "logit"), ("splitjoint", "split")]


def mixture_pairs():
    return [(a, "floor") for a in ("trimmed", "mixed", "trimmedonce", "mixedonce")] + [
        ("mixed", "trimmed"), ("mixedonce", "trimmedonce"), ("mixedonce", "mixed"), ("trimmedonce", "trimmed")]


def ramp_pairs():
    return [(name, "floor") for name in ("shared", "missing", "active", "separate")] + [
        ("separate", "shared"), ("missing", "shared"), ("active", "shared")]


def ablation_pairs():
    return [("floor", "fixed"), ("shift", "floor"), ("gain", "floor"), ("gain", "fixed"), ("gain", "shift")]


STUDIES = {
    "ablations": (ablations, ablation_pairs),
    "ramps": (ramps, ramp_pairs),
    "mixtures": (mixtures, mixture_pairs),
    "losses": (losses, loss_pairs),
    "tokens": (tokens, token_pairs),
    "positions": (positions, position_pairs),
    "selectors": (selectors, selector_pairs),
    "widths": (widths, width_pairs),
    "residuals": (residuals, residual_pairs),
}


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
