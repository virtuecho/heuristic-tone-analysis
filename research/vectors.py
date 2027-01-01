"""Matched, discussion-grouped comparison of scalar and vector codebooks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks import iac, threeway
from benchmarks.evaluate import LABELS
from discovery import train
from discovery.frontier import axes, engine, features, linear, pareto, style, vector_codec
from research import estimates, joint, word_band
from research.frontier import partition

CAPS = (1024, 4096)
LENGTHS = (0, 1, 24)
SIZES = (48, 80, 112, 144, 256, 768)
MODES = vector_codec.MODES
BASELINE = "release-refit"
# Freeze the original comparison when the live training proposal changes.
GRID_677954 = dict(smooth=18, scales=(61, 70, 107, 16, 109, 84))
GRID_685742 = dict(smooth=17, scales=(123, 28, 69, 86, 116, 80))
PREVIOUS = "r677954-1024"
CURRENT = "r685742-1024"
FLOOR = "floor-1024"
JOINT = {PREVIOUS: "joint677954-1024", CURRENT: "joint685742-1024"}
SMOOTHED = ("ridge-1024", "style-1024", "bothsoft-1024")
COVERAGE = {"sqrt-1024": .5, "quarter-1024": .25}
ORDER_MAPS = {"words": "word-trim", "ordered": "word-pair", "unordered": "unordered-pair"}
TAGGED_MAPS = {"tagged": "tagged-pair", "taggedunordered": "tagged-unordered"}


def configurations():
    for kind in vector_codec.KINDS:
        if kind == "trigram":
            for width in (375, 509, 1021, 2039):
                yield kind, width, 2048.
        else:
            for width in (4096, 65536):
                yield kind, width, 256.


def select(fit, search):
    """Outer replies and the original development group are unavailable here."""
    limit = max(CAPS) - engine.RELEASE_COST
    fronts = {mode: pareto.Frontier(limit) for mode in MODES}
    texts = tuple(r.text for r in fit + search)
    lengths = np.array([len(r.text.split()) for r in search])
    truth = linear.targets(search)
    floating = {}
    for kind, width, alpha in configurations():
        corpus = engine._corpus(texts, kind)
        batches = axes.search(corpus, fit, search, kind=kind, width=width, alpha=alpha, modes=MODES,
                              sizes=SIZES, gains=(.5,), lengths=LENGTHS, limit=limit)
        for mode, batch in batches.items():
            fronts[mode].extend(batch.points())
        # Unbounded controls retain all eligible coordinates at float precision.
        keep, _, w, b = axes.projection(corpus, fit, kind, width, alpha, 1., False)
        w[:, 1] *= .5
        sums = b[:, keep] @ w
        for mode, cols in (("float-line", 1), ("float-pair", 2)):
            for length in LENGTHS:
                values = sums[:, :cols]
                if length:
                    values = 16 * values / (lengths[:, None] + length)
                evidence = values[:, 1] if cols == 2 else 0
                f1, shift, cut = axes.calibrate(values[:, 0], evidence, truth)
                if mode not in floating or floating[mode][0]["search"] < f1:
                    record = dict(kind=kind, width=width, alpha=alpha, length=length, search=f1,
                                  cuts=[shift, cut], coordinates=len(keep))
                    floating[mode] = record, keep, w[:, :cols]
    winners = {BASELINE: engine.refit_tables(fit, search)}
    for cap in CAPS:
        for mode in MODES:
            winners[f"{mode}-{cap}"] = fronts[mode].at(cap-engine.RELEASE_COST)
    return winners, floating


def evaluate(selected, search, score):
    """Verify every selected release in isolated Python before counting its decisions."""
    winners, floating = selected
    texts = tuple(r.text for r in search + score)
    actual = [r.label() for r in search]
    outputs, records = {}, {}
    cache = {}
    for name, p in winners.items():
        is_band = "band" in p.params
        source = engine.release(word_band.render(p.params)) if is_band else engine.rebuild(p.params)
        size = len(source.encode())
        cap = 1024 if name == BASELINE else int(name.split("-")[1])
        if size > cap or source != engine.release(p.source):
            raise ValueError("Unreproducible candidate or unexpected size")
        if source not in cache:
            labels = engine.predict_source(source, (*texts, "", "  "))
            predict = word_band.labels if is_band else engine.validation_labels
            if labels[-2:] != ["neutral", "neutral"] or labels[:-2] != predict(p.params, texts):
                raise ValueError("Standalone and batch predictions differ")
            cache[source] = labels[:-2]
        labels = cache[source]
        params = p.params
        records[name] = dict(bytes=size, sha256=sha256(source.encode()).hexdigest(), search=p.score,
                             **params["mapping"], size=params.get("size"), length=params.get("length"),
                             cuts=params.get("cuts", [params.get("lo"), params.get("hi")]))
        if params.get("scores_api"):
            records[name].update(scores_api=True, joint_rank=params.get("joint_rank", False))
        if "rounding" in params:
            records[name]["rounding"] = params["rounding"]
        if "short_weight" in params:
            records[name]["short_weight"] = params["short_weight"]
        if "state" in params:
            records[name].update(state=params["state"], state_codes=params["state_codes"])
        if "short_cuts" in params:
            records[name]["short_cuts"] = params["short_cuts"]
        if "style" in params:
            records[name]["style"] = params["style"]
        if is_band:
            records[name]["band"] = params["band"]
        outputs[name] = labels
    for name, (record, keep, w) in floating.items():
        x = features.Corpus(texts, record["kind"]).counts(record["width"])
        values = x[:, keep] @ w
        if record["length"]:
            values = 16 * values / (np.array([len(t.split()) for t in texts])[:, None] + record["length"])
        outputs[name] = [LABELS[i] for i in axes.decisions(values, *record["cuts"])]
        records[name] = record
    for name, labels in outputs.items():
        observed = threeway.summary(threeway.confusion(actual, labels[:len(search)]))["macro_f1"]
        if abs(observed - records[name]["search"]) > 1e-12:
            raise ValueError(f"Inner score mismatch for {name}")
        outputs[name] = labels[len(search):]
    return outputs, records


def rating_targets(fit):
    """Fractional class membership for fitting only. Keep the original evaluation bands."""
    r = np.array([row.rating for row in fit])
    friendly = np.clip((r-.75)*2, 0, 1)
    hostile = np.clip((-r-.75)*2, 0, 1)
    return np.column_stack((friendly, 1-friendly-hostile, hostile))


def sequential(fit, search, base, *, grid=GRID_685742, labels=None):
    front = engine.style_search(fit, search, base, modes=("separate",), scores_api=True,
                                fit_targets=labels, **grid)["separate"]
    return front.at(front.limit)


def with_floor(current, search):
    front = engine.length_floors(current, search)
    best = front.at(front.limit)
    if best is None:
        raise ValueError("No denominator candidate fits with the scores interface")
    return best


def select_teachers(fit, search, directory):
    from research import teachers

    def refit(**options):
        base = engine.refit_tables(fit, search, **options)
        return with_floor(sequential(fit, search, base), search)

    return {FLOOR: refit(),
            "unigram-1024": refit(response=teachers.crossfit(fit, 1)),
            "bigram-1024": refit(response=teachers.crossfit(fit, 2)),
            "uncertainty-1024": refit(factors=teachers.uncertainty(fit, directory))}, {}


def strict_refit(fit, search, base):
    if base is None:
        return None
    front = engine.style_search(fit, search, base, modes=("separate",), require_scores=True,
                                **GRID_685742)["separate"]
    selected = front.at(front.limit)
    return with_floor(selected, search) if selected else None


def select_rounding(fit, search):
    base = engine.refit_tables(fit, search)
    control = strict_refit(fit, search, base)
    models = {FLOOR: with_floor(sequential(fit, search, base), search), "strictfit-1024": control}
    for objective in ("ridge", "score"):
        adjusted = engine.refit_tables(fit, search, rounding=objective)
        models[objective + "round-1024"] = strict_refit(fit, search, adjusted) or control
    return models, {}


def select_scaling(fit, search):
    def refit(byte=None, word=None):
        base = engine.refit_tables(fit, search, byte_scale=byte, word_scale=word)
        return strict_refit(fit, search, base)

    rate = 1 / np.maximum(5, [1 + len(r.text.split()) for r in fit])
    root = np.sqrt(rate)
    original = with_floor(sequential(fit, search, engine.refit_tables(fit, search)), search)
    return {FLOOR: original, "strictfit-1024": refit(),
            "normbyte-1024": refit(byte=rate), "normword-1024": refit(word=rate),
            "normboth-1024": refit(rate, rate), "normroot-1024": refit(root, root)}, {}


def select_order(fit, search, maps=ORDER_MAPS | TAGGED_MAPS, rankings=(False, True)):
    """Control adjacency and word order while measuring both integer score axes."""
    base = engine.refit_tables(fit, search)
    winners = {FLOOR: with_floor(sequential(fit, search, base), search)}
    texts = tuple(row.text for row in fit + search)
    for name, kind in maps.items():
        corpus = engine._corpus(texts, kind)
        width = 2*features.ID_SPACE if kind in features.TAGGED_PAIRS else features.ID_SPACE
        for joint_rank in rankings:
            front = axes.search(corpus, fit, search, kind=kind, width=width, alpha=256.,
                                modes=("pair",), sizes=(40, 64, 80), gains=(.5,), lengths=LENGTHS,
                                limit=engine.BUDGET-engine.RELEASE_COST,
                                scores_api=True, joint_rank=joint_rank)["pair"]
            key = name + ("both" if joint_rank else "") + "-1024"
            winners[key] = front.at(front.limit)
    return winners, {}


def pair_usage(fit, search, winners, records):
    """Count ID collisions and coverage on the fitting rows, without retaining strings."""
    texts = tuple(row.text for row in fit + search)

    def counts(kind, width=features.ID_SPACE):
        corpus = engine._corpus(texts, kind)
        return np.bincount(corpus.ids[:corpus.offsets[len(fit)]] % width, minlength=width)

    words = counts("word-trim")
    for name, kind in (ORDER_MAPS | TAGGED_MAPS).items():
        word_counts = np.pad(words, (0, features.ID_SPACE)) if kind in features.TAGGED_PAIRS else words
        pairs = counts(kind, len(word_counts)) - word_counts
        for suffix in ("-1024", "both-1024"):
            key = name + suffix
            ids = [i for i, code in winners[key].params["codes"]]
            word, pair = word_counts[ids] > 0, pairs[ids] > 0
            records[key]["ids"] = dict(words=int(sum(word & ~pair)), pairs=int(sum(pair & ~word)),
                                       both=int(sum(pair & word)))


def select_states(fit, search, subgroup=False):
    winners, _ = select_order(fit, search, {"tagged": "tagged-pair"}, (False,))
    corpus = engine._corpus(tuple(r.text for r in fit + search), "tagged-pair")
    arms = [(s, s, 0.) for s in features.STATES]
    if subgroup:
        arms = [("marks", "marks", 0.)]
        for suffix, weight in (("quarter", .25), ("equal", .5)):
            arms.extend([("marks" + suffix, "marks", weight), ("tagged" + suffix, None, weight)])
    for name, state, weight in arms:
        grid = axes.search(corpus, fit, search, kind="tagged-pair", width=2*features.ID_SPACE,
                           alpha=256., modes=("pair",), sizes=(40, 64, 80), gains=(.5,), lengths=LENGTHS,
                           limit=engine.BUDGET-engine.RELEASE_COST, scores_api=True, state=state,
                           short_weight=weight)["pair"]
        winners[name + "-1024"] = grid.at(grid.limit)
    return winners, {}


def select_short(fit, search):
    """Freeze the selected tagged table, then shrink each short-reply bias."""
    winners, _ = select_order(fit, search, {"tagged": "tagged-pair"}, (False,))
    base = winners["tagged-1024"]
    texts = tuple(row.text for row in search)
    points, short = axes.coordinates(base.params, engine._corpus(texts, "tagged-pair"), texts)
    truth = [r.label() for r in search]
    cuts = np.array(base.params["cuts"])
    grid = pareto.Frontier(engine.BUDGET - engine.RELEASE_COST)
    grid.add(base)
    fixed = {(2, 4): "halfshift", (4, 2): "halfcut", (2, 2): "halfboth"}
    for i in range(5):
        for j in range(5):
            adjusted = np.trunc(cuts * [i, j] / 4).astype(int)
            if np.array_equal(cuts, adjusted):
                candidate = base
            else:
                params = dict(base.params, short_cuts=adjusted.tolist())
                thresholds = np.where(short, adjusted[:, None], cuts[:, None])
                idx = axes.decisions(points, *thresholds, neutral_ties=True)
                score = threeway.summary(threeway.confusion(truth, [LABELS[k] for k in idx]))
                candidate = pareto.Program(vector_codec.render(params), score["macro_f1"], params)
                grid.add(candidate)
            if (i, j) in fixed:
                winners[fixed[i, j] + "-1024"] = candidate if candidate.size <= grid.limit else base
    winners["tunedcuts-1024"] = grid.at(grid.limit)
    return winners, {}


def check_short(score, winners, result):
    outputs, records = result
    params = winners["tagged-1024"].params
    codes = dict(params["codes"])
    covered = [0, 0, 0]
    for i, row in enumerate(score):
        if len(row.text.split()) > 10:
            reference = outputs["tagged-1024"][i]
            if any(v[i] != reference for k, v in outputs.items() if k != FLOOR):
                raise ValueError("Short adjustment changed a long reply")
        elif any(key in codes for key in features.hashes(row.text, "tagged-pair")):
            covered[LABELS.index(row.label())] += 1
    records["tagged-1024"]["covered_short"] = covered


def select_style(fit, search, study="style"):
    base = engine.refit_tables(fit, search)
    if study in ("ratings", "coverage", "word-band", "floors"):
        fits = [(CURRENT, base, None)]
        if study == "ratings":
            y = rating_targets(fit)
            soft = engine.refit_tables(fit, search, response=y[:, 0] - y[:, 2])
            fits.extend([(SMOOTHED[0], soft, None), (SMOOTHED[1], base, y), (SMOOTHED[2], soft, y)])
        elif study == "coverage":
            for name, power in COVERAGE.items():
                fits.append((name, engine.refit_tables(fit, search, frequency_power=power), None))
        winners = {name: sequential(fit, search, tables, labels=labels) for name, tables, labels in fits}
        if study == "word-band":
            winners.update(word_band.select(winners[CURRENT], search))
        if study == "floors":
            winners[FLOOR] = with_floor(winners[CURRENT], search)
        return winners, {}
    if study in ("releases", "joint"):
        winners = {BASELINE: base}
        for name, grid in ((PREVIOUS, GRID_677954), (CURRENT, GRID_685742)):
            winners[name] = sequential(fit, search, base, grid=grid)
            if study == "joint":
                front = joint.search(base, fit, search, **grid)
                winners[JOINT[name]] = front.at(front.limit)
        return winners, {}
    if study in ("separate", "scores"):
        # Replay the proposal grid at round 677954. Each fold must relearn
        # the features, both tables, offsets and evidence on its own data.
        fronts = engine.style_search(fit, search, base, modes=(*style.MODES, "separate"),
                                     scores_api=study == "scores", **GRID_677954)
    else:
        fronts = engine.style_search(fit, search, base, signals=study == "channels")
    winners = {BASELINE: base, **{f"{mode}-1024": f.at(f.limit) for mode, f in fronts.items()}}
    return winners, {}


def fold_job(task):
    i, directory, rows, adjust = task
    fit, search, score = partition(rows, i)
    with threadpool_limits(limits=1):
        if adjust == "teachers":
            selected = select_teachers(fit, search, directory)
        elif adjust in ("states", "subgroup"):
            selected = select_states(fit, search, adjust == "subgroup")
        elif adjust == "rounding":
            selected = select_rounding(fit, search)
        elif adjust == "scaling":
            selected = select_scaling(fit, search)
        elif adjust == "short":
            selected = select_short(fit, search)
        elif adjust == "order":
            selected = select_order(fit, search)
        elif adjust:
            selected = select_style(fit, search, adjust)
        else:
            selected = select(axes.annotate(fit, directory), search)
        result = evaluate(selected, search, score)
        if adjust == "short":
            check_short(score, selected[0], result)
        if adjust == "order":
            pair_usage(fit, search, selected[0], result[1])
        if adjust == "coverage":
            texts = tuple(row.text for row in score)
            short = np.array([len(t.split()) <= 10 for t in texts])
            for name, program in selected[0].items():
                weights = program.params["correction"]["weights"]
                sums = engine.validation_sums(engine.WORD_COUNTS, weights, texts)
                result[1][name]["word_nonzero"] = dict(all=int(np.count_nonzero(sums)),
                                                       short=int(np.count_nonzero(sums[short])))
    print(f"Completed fold {i}", file=sys.stderr, flush=True)
    return result


def comparisons(outputs):
    if "both-1024" in outputs:
        pairs = [(f"{name}-1024", BASELINE) for name in style.MODES]
        pairs.extend([("both-1024", "direction-1024"), ("both-1024", "evidence-1024")])
        if "separate-1024" in outputs:
            pairs.extend(("separate-1024", name) for name in outputs if name != "separate-1024")
    elif PREVIOUS in outputs:
        pairs = [(CURRENT, PREVIOUS), (CURRENT, BASELINE), (PREVIOUS, BASELINE)]
        if JOINT[CURRENT] in outputs:
            pairs.extend((candidate, sequential) for sequential, candidate in JOINT.items())
    elif CURRENT in outputs:
        pairs = [(name, CURRENT) for name in outputs if name != CURRENT]
    elif FLOOR in outputs:
        pairs = [(name, FLOOR) for name in outputs if name != FLOOR]
        if "bigram-1024" in outputs:
            pairs.append(("bigram-1024", "unigram-1024"))
        if "strictfit-1024" in outputs:
            pairs.extend((name, "strictfit-1024") for name in outputs if name.startswith("norm") or name.endswith("round-1024"))
        if "marksquarter-1024" in outputs:
            pairs.extend((base + suffix + "-1024", base + "-1024")
                         for base in ("marks", "tagged") for suffix in ("quarter", "equal"))
        if "halfboth-1024" in outputs or "surface-1024" in outputs:
            pairs.extend((name, "tagged-1024") for name in outputs if name not in (FLOOR, "tagged-1024"))
        if "ordered-1024" in outputs:
            for suffix in ("-1024", "both-1024"):
                pairs.extend(("ordered" + suffix, control + suffix) for control in ("words", "unordered"))
            pairs.extend((name + "both-1024", name + "-1024") for name in ORDER_MAPS)
            for suffix in ("-1024", "both-1024"):
                pairs.extend([("tagged" + suffix, "ordered" + suffix),
                              ("taggedunordered" + suffix, "unordered" + suffix)])
    else:
        pairs = [("pair-1024", "line-1024"), ("pair-1024", "grid-1024"), ("multi-1024", "pair-1024"),
                 ("pair-1024", BASELINE), ("multi-1024", BASELINE), ("float-pair", "float-line")]
        pairs.extend((f"{m}-4096", f"{m}-1024") for m in MODES)
    return pairs


def summarize(rows, outputs, pairs=None):
    truth = [r.label() for r in rows]
    groups = [r.discussion for r in rows]
    draws = estimates.bootstrap(groups, truth, outputs)
    models = {}
    for name, predictions in outputs.items():
        result = threeway.summary(threeway.confusion(truth, predictions))
        models[name] = dict(matrix=result["matrix"], macro_f1=result["macro_f1"], accuracy=result["accuracy"])
    if pairs is None:
        pairs = comparisons(outputs)
    diffs = {}
    for a, b in pairs:
        diffs[f"{a} - {b}"] = dict(delta=models[a]["macro_f1"] - models[b]["macro_f1"],
                                    ci95=np.percentile(draws[a]-draws[b], [2.5, 97.5]).tolist())
    return dict(n=len(rows), discussions=len(set(groups)), models=models, paired=diffs)


def run(directory, workers, adjust=False, *, job=fold_job, pairs=None):
    rows = iac.load(directory)[0]["train"]
    if len(rows) != 6157:
        raise ValueError("Expected the pinned IAC training partition")
    tasks = [(i, directory, rows, adjust) for i in range(5)]
    if workers == 1:
        folds = list(map(job, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, 5), mp_context=multiprocessing.get_context("spawn")) as pool:
            folds = list(pool.map(job, tasks))
    ordered = [r for i in range(5) for r in partition(rows, i)[2]]
    outputs = {name: [v for predictions, _ in folds for v in predictions[name]] for name in folds[0][0]}
    short = [i for i, r in enumerate(ordered) if len(r.text.split()) <= 10]
    return dict(folds=[record for _, record in folds], all=summarize(ordered, outputs, pairs),
                short=summarize([ordered[i] for i in short], {k: [v[i] for i in short] for k, v in outputs.items()}, pairs),
                bootstrap=dict(unit="discussion", draws=estimates.DRAWS, seed=estimates.SEED),
                labels=LABELS, predictions_sha256=sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=train.HOME / "data")
    parser.add_argument("--workers", type=train.positive, default=min(5, train.available_cpus()))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--style", dest="adjust", action="store_const", const="style",
                       help="Compare state-dependent shifts on fixed tables.")
    study.add_argument("--channels", dest="adjust", action="store_const", const="channels",
                       help="Require at least one observation of byte or word contributions.")
    study.add_argument("--separate", dest="adjust", action="store_const", const="separate",
                       help="Replay the two-stage search settings of round 677954.")
    study.add_argument("--scores", dest="adjust", action="store_const", const="scores",
                       help="Charge two-stage candidates for the optional scores interface before selection.")
    study.add_argument("--releases", dest="adjust", action="store_const", const="releases",
                       help="Refit the last two released search grids on the same discussions.")
    study.add_argument("--joint", dest="adjust", action="store_const", const="joint",
                       help="Compare simultaneous and sequential calibration for both release grids.")
    study.add_argument("--ratings", dest="adjust", action="store_const", const="ratings",
                       help="Compare hard and fractional fitting targets at fixed evaluation thresholds.")
    study.add_argument("--coverage", dest="adjust", action="store_const", const="coverage",
                       help="Weight word ID selection by fitting document frequency.")
    study.add_argument("--word-band", dest="adjust", action="store_const", const="word-band",
                       help="Use the word sum to control neutral width on a frozen direction.")
    study.add_argument("--floors", dest="adjust", action="store_const", const="floors",
                       help="Learn a minimum length denominator after both style adjustments.")
    study.add_argument("--teachers", dest="adjust", action="store_const", const="teachers",
                       help="Compare cross-fitted teachers and uncertainty weights to the floor procedure.")
    study.add_argument("--order", dest="adjust", action="store_const", const="order",
                       help="Compare ordered and unordered pairs with two-axis ID ranking.")
    study.add_argument("--short", dest="adjust", action="store_const", const="short",
                       help="Adjust the two biases for short replies on a fixed tagged table.")
    study.add_argument("--scaling", dest="adjust", action="store_const", const="scaling",
                       help="Compare length normalization during fitting at fixed weighted feature energy.")
    study.add_argument("--states", dest="adjust", action="store_const", const="states",
                       help="Share the word and phrase codebook with a writing-style observation.")
    study.add_argument("--subgroup", dest="adjust", action="store_const", const="subgroup",
                       help="Give short replies a separate vote in choosing the two cuts.")
    study.add_argument("--rounding", dest="adjust", action="store_const", const="rounding",
                       help="Compare nearest and quadratic integer rounding under the same source budget.")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.workers, args.adjust), indent=2, sort_keys=True, allow_nan=False))
