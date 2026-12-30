"""Discussion-grouped comparison on the original IAC training partition only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import random
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks import iac, threeway
from benchmarks.evaluate import LABELS
from discovery import train
from discovery.frontier import checkpoint, engine, linear, multiclass
from discovery.frontier.features import ID_SPACE, INDEXED, Map
from discovery.frontier.pareto import CAPS, Frontier
from research import estimates

ROUNDS = 96
TRIALS = 96
SEED = 20261230
PRIMARY = "cli/1024/"
ARMS = (("original", False, False), ("diverse", True, False), ("expanded", True, True))
INTERFACES = {"cli": engine.release, "function": engine.inference}


def partition(rows, fold):
    fit, search, score = [], [], []
    for row in rows:
        group = train.fold_id(row.discussion)
        if group == fold:
            score.append(row)
        elif group == (fold + 1) % 5:
            search.append(row)
        else:
            fit.append(row)
    return fit, search, score


def population(fit, search, diverse, indexed):
    parents = []
    frontier = Frontier()
    formulas = 0
    for i in range(ROUNDS):
        rng = random.Random(f"tone-v1:{SEED}:{i}")
        mapping, alpha = engine.proposal(i, parents, rng, indexed=indexed)
        batch, count = engine.explore(mapping, alpha, fit, search, rng, parents, trials=TRIALS)
        frontier.extend(batch.points())
        formulas += count
        best = batch.at(engine.BUDGET - engine.RELEASE_COST)
        if best:
            parent = dict(mapping=best.params["mapping"], tree=best.params["tree"], alpha=alpha,
                          score=best.score, bytes=best.size + engine.RELEASE_COST)
            parents = checkpoint.select_parents(parents, parent, diverse=diverse)
    return frontier, dict(formulas=formulas, parent_maps=len({checkpoint.checksum(p["mapping"]) for p in parents}))


def matched(fit, search):
    """Compare tree proposals on identical maps, ridge fits and successful trial counts."""
    results = {name: Frontier() for name in ("random", "evolved")}
    total = 0
    for i, params in enumerate(engine.INITIAL):
        def run(evolve, trials):
            rng = random.Random(f"tone-v1:{SEED}:{i}")
            return engine.explore(Map(*params), 32.0, fit, search, rng, evolve=evolve, trials=trials)
        a, na = run(False, TRIALS)
        b, nb = run(True, TRIALS)
        # A generator may exhaust its proposal limit for a near-full program.
        # Keep only maps where both searches completed their assigned trials.
        if na == nb == TRIALS:
            results["random"].extend(a.points())
            results["evolved"].extend(b.points())
            total += na
    if not total:
        raise ValueError("No maps completed the paired trial budget")
    return results, total


def select(fit, search):
    results = linear.search(fit, search)
    results.update(multiclass.search(fit, search))
    paired, count = matched(fit, search)
    results.update(paired)
    stats = {"paired_formulas_each": count}
    sparse = Frontier()
    for kind in INDEXED:
        for presence in (False, True):
            for alpha in (16.0, 256.0):
                batch, _ = engine.explore(Map(kind, ID_SPACE, presence), alpha, fit, search,
                                          random.Random(SEED), trials=0)
                sparse.extend(batch.points())
    results["indexed"] = sparse
    for name, diverse, indexed in ARMS:
        results[name], stats[name] = population(fit, search, diverse, indexed)
    return results, stats


def evaluate(fronts, search, score):
    """All selections are fixed. Check emitted source against its internal selection score."""
    predictions, curves, cache = {}, {}, {}
    inputs = [row.text for row in search + score] + ["", "  "]
    truth = [row.label() for row in search]
    for interface, render in INTERFACES.items():
        overhead = len(render(engine.HEADER).encode()) - len(engine.HEADER)
        curves[interface] = {}
        for name, frontier in fronts.items():
            curves[interface][name] = [[p.size + overhead, round(p.score, 9)] for p in frontier.points()
                                       if p.size + overhead <= max(CAPS)]
            for cap in CAPS:
                p = frontier.at(cap - overhead)
                if not p:
                    continue
                source = render(p.source)
                if len(source.encode()) != p.size + overhead or p.size + overhead > cap:
                    raise ValueError("Wrong byte cost")
                if source not in cache:
                    labels = engine.predict_source(source, inputs)
                    if len(labels) != len(inputs) or labels[-2:] != ["neutral", "neutral"]:
                        raise ValueError("Invalid standalone output")
                    selected = threeway.summary(threeway.confusion(truth, labels[:len(search)]))
                    cache[source] = selected["macro_f1"], labels[len(search):-2]
                value, labels = cache[source]
                if abs(p.score - value) > 1e-12:
                    raise ValueError(f"Score mismatch for {interface}/{cap}/{name}")
                predictions[f"{interface}/{cap}/{name}"] = labels
    return predictions, curves


def fold_job(task):
    fold, rows = task
    fit, search, score = partition(rows, fold)
    with threadpool_limits(limits=1):
        fronts, stats = select(fit, search)
    predictions, curves = evaluate(fronts, search, score)
    controls = threeway.fixed_models()
    controls.update(threeway.constant_models([r.label() for r in fit]))
    for name, predict in controls.items():
        predictions[name] = [predict(r.text) for r in score]
    report = dict(fold=fold, sizes=list(map(len, [fit, search, score])), search_frontiers=curves, **stats)
    print(f"Completed fold {fold}", file=sys.stderr, flush=True)
    return report, predictions


def pooled(rows, folds):
    outer = [row for fold in range(5) for row in partition(rows, fold)[2]]
    actual = [row.label() for row in outer]
    predictions = [p for _, p in folds]
    common = set.intersection(*map(set, predictions))
    labels = {key: [item for p in predictions for item in p[key]] for key in sorted(common)}
    clusters = [r.discussion for r in outer]
    samples = estimates.bootstrap(clusters, actual, labels)

    def interval(values):
        return np.percentile(values, [2.5, 97.5]).round(7).tolist()

    metrics = {}
    for key, guesses in labels.items():
        result = threeway.summary(threeway.confusion(actual, guesses))
        metrics[key] = dict(matrix=result["matrix"], macro_f1=round(result["macro_f1"], 7),
                            accuracy=round(result["accuracy"], 7), ci95=interval(samples[key]),
                            f1=[round(result["by_label"][k]["f1"], 7) for k in LABELS])
    pairs = [(PRIMARY + a, PRIMARY + b) for a, b in [
        ("diverse", "original"), ("expanded", "diverse"), ("expanded", "original"),
        ("evolved", "random"), ("indexed", "word"), ("indexed", "linear"), ("char", "char8")]]
    pairs += [(PRIMARY + name, "tone") for name in ("linear", "hashed-logistic", "original", "expanded", "indexed")]
    comparisons = {}
    for a, b in pairs:
        comparisons[a + " - " + b] = dict(delta=round(metrics[a]["macro_f1"] - metrics[b]["macro_f1"], 7),
                                           ci95=interval(samples[a] - samples[b]))
    return dict(replies=len(outer), discussions=len(set(clusters)), labels=LABELS,
                bootstrap=dict(unit="discussion", draws=estimates.DRAWS, seed=estimates.SEED),
                rounds=ROUNDS, trials=TRIALS, seed=SEED, caps=CAPS, controls=threeway.sizes(),
                folds=[report for report, _ in folds], metrics=metrics, paired=comparisons,
                predictions_sha256=sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest())


def run(directory, workers):
    rows = iac.load(directory)[0]["train"]
    if len(rows) != 6157:
        raise ValueError("Expected 6,157 original training replies")
    tasks = [(i, rows) for i in range(5)]
    if workers == 1:
        folds = list(map(fold_job, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, 5), mp_context=multiprocessing.get_context("spawn")) as pool:
            folds = list(pool.map(fold_job, tasks))
    return pooled(rows, folds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=train.HOME / "data")
    parser.add_argument("--workers", type=train.positive, default=min(5, train.available_cpus()))
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.workers), indent=2, sort_keys=True, allow_nan=False))
