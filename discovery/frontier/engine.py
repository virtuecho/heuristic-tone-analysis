"""One resumable generation of integer program search. No deployed file is written."""
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
import random
import subprocess
import sys

import numpy as np

from benchmarks.evaluate import LABELS
from benchmarks.threeway import confusion, summary
from discovery.frontier import formulas
from discovery.frontier.encoding import complete, quantize, shortest
from discovery.frontier.features import Corpus, KINDS, Map
from discovery.frontier.linear import BITS, CLIPPING, fit_ridge, targets
from discovery.frontier.pareto import CAPS, EMPTY_GUARD, Frontier, calibrated

BUDGET = max(CAPS)
CLI = """if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
"""
INITIAL = (("bigram", 383, False), ("char3", 509, True), ("letter", 97, False),
           ("word", 251, True), ("trigram", 769, False), ("byte", 53, False),
           ("char4", 383, True), ("word-sum", 149, False))

# Each process sees the same texts over many rounds. Cache only input-derived
# features, never fitted weights, validation scores or mutable count matrices.
_corpus = lru_cache(maxsize=len(KINDS))(Corpus)
_columns = lru_cache(maxsize=2)(formulas.columns)
_validation = lru_cache(maxsize=4)(Corpus)


def release(source):
    """Count the actual public interface, including training dispatch and CLI."""
    header = "def predict(t):"
    if header not in source:
        raise ValueError("Missing inference header")
    return "import sys\n" + source.replace(header, "def predict(text):\n t=text\n ", 1) + CLI


def expression(prefix, tree):
    if tree == formulas.ROOT:
        return prefix
    header = "def predict(t):"
    return prefix.replace(header, header + "s=t.strip();", 1) + ";n=" + formulas.render(tree)


def rebuild(recipe):
    """Reconstruct only from numeric data and whitelisted grammar tokens."""
    mapping = Map(**recipe["mapping"])
    prefix, _ = shortest(mapping, recipe["weights"], recipe["bits"])
    prefix = expression(prefix, recipe["tree"])
    lo, hi = recipe["lo"], recipe["hi"]
    if not lo < 0 <= hi:
        prefix = prefix.replace("def predict(t):", "def predict(t):" + EMPTY_GUARD, 1)
    return release(complete(prefix, lo, hi))


def predict_source(source, texts):
    # Execute the generated standard-library program outside the trainer's interpreter.
    runner = "__name__='candidate'\n" + source + "\nimport json\nprint(json.dumps([predict(t) for t in json.load(sys.stdin)]))"
    output = subprocess.check_output([sys.executable, "-I", "-S", "-c", runner],
                                     input=json.dumps(texts), text=True, timeout=120)
    return json.loads(output)


def proposal(index, parents, rng):
    if index < len(INITIAL):
        kind, width, presence = INITIAL[index]
        return Map(kind, width, presence), 32.0
    if parents and rng.random() < 0.65:
        parent = rng.choice(parents)
        params = parent["mapping"]
        kind = params["kind"] if rng.random() < 0.85 else rng.choice(KINDS)
        width = max(5, min(2700, params["width"] + rng.randint(-61, 61)))
        presence = params["presence"] ^ (rng.random() < 0.2)
        alpha = np.clip(parent["alpha"] * 2 ** rng.uniform(-2, 2), 0.25, 2048)
    else:
        kind = rng.choice(KINDS)
        width = round(2 ** rng.uniform(3, 11.3))
        presence = rng.choice((False, True))
        alpha = 2 ** rng.uniform(-2, 11)
    return Map(kind, width, presence), round(float(alpha), 5)


def rank(program):
    return -program.score, program.size, program.source


def explore(mapping, alpha, train, search, rng, parents=(), evolve=True, trials=96):
    """Fit on train. Select quantization and expression on search. Never read dev here."""
    corpus = _corpus(tuple(r.text for r in (*train, *search)), mapping.kind)
    x = corpus.counts(mapping.width)
    if mapping.presence:
        x.data[:] = 1
    weights = fit_ridge(x[:len(train)], targets(train), mapping.presence, alpha)
    valid, truth = x[len(train):], targets(search)
    frontier = Frontier()
    seen = set()
    for bits in BITS:
        for clip in (*CLIPPING, rng.uniform(0.10, 0.95)):
            q = quantize(weights, bits, clip)
            key = bits, q.tobytes()
            if key in seen or not q.any():
                continue
            seen.add(key)
            prefix, codec = shortest(mapping, q, bits)
            if len(complete(prefix, -1, 0)) > BUDGET:
                continue
            recipe = dict(mapping=asdict(mapping), alpha=alpha, bits=bits, clip=clip, codec=codec,
                          tree=formulas.ROOT, weights=q.tolist())
            frontier.extend(calibrated(prefix, valid @ q, truth, recipe))
    header = "def predict(t):"
    interface_bytes = len(release(header).encode()) - len(header)
    base = frontier.at(BUDGET - interface_bytes)
    if base is None:
        return frontier, 0
    recipe = base.params
    q = np.array(recipe["weights"], dtype=np.int64)
    prefix, _ = shortest(mapping, q, recipe["bits"])
    columns = _columns(tuple(r.text for r in search)).copy()
    columns[formulas.ROOT] = (valid @ q).astype(np.int64)
    pool = [p["tree"] for p in parents] if evolve else []
    scored, tested = [], set()
    for _ in range(trials * 8):
        if len(scored) >= trials:
            break
        tree = formulas.propose(rng, pool, evolve)
        code = formulas.render(tree)
        if code in tested or not formulas.uses_score(tree):
            continue
        tested.add(code)
        body = expression(prefix, tree)
        if len(complete(body, -1, 0)) > BUDGET:
            continue
        try:
            signal = formulas.values(tree, columns)
        except OverflowError:
            continue
        programs = list(calibrated(body, signal, truth, dict(recipe, tree=tree)))
        programs = [p for p in programs if p.size <= BUDGET]
        if not programs:
            continue
        frontier.extend(programs)
        scored.append(min(programs, key=rank))
        if evolve:
            pool = [p.params["tree"] for p in sorted(scored, key=rank)[:12]]
    return frontier, len(scored)


def validation_labels(recipe, texts):
    """Evaluate additive byte and letter models without rebuilding a sparse matrix."""
    mapping = recipe["mapping"]
    if mapping["presence"] or mapping["kind"] not in ("byte", "letter", "bigram", "trigram"):
        return None
    corpus = _validation(texts, mapping["kind"])
    weights = np.asarray(recipe["weights"], dtype=np.int64)
    terms = weights[corpus.ids % len(weights)]
    # The sentinel makes an empty final row a legal reduceat index.
    sums = np.add.reduceat(np.append(terms, 0), corpus.offsets[:-1])
    sums[np.diff(corpus.offsets) == 0] = 0
    try:
        values = formulas.values(recipe["tree"], dict(_columns(texts), score=sums))
    except OverflowError:
        return None  # Use arbitrary-precision Python for unusually long replies.
    indices = (values > recipe["lo"]).astype(int) + (values > recipe["hi"])
    return [LABELS[2-i] if text.strip() else "neutral" for i, text in zip(indices, texts)]


def verify_winner(candidate, validation):
    """Always verify a prospective checkpoint with isolated standard-library Python."""
    source = rebuild(candidate["recipe"])
    if sha256(source.encode()).hexdigest() != candidate["sha256"] or len(source.encode()) > BUDGET:
        raise RuntimeError("Selected source differs from the worker's result")
    labels = predict_source(source, [r.text for r in validation])
    if summary(confusion([r.label() for r in validation], labels)) != candidate["validation"]:
        raise RuntimeError("Compiled predictor disagrees with validation. Previous checkpoint preserved.")


def generation(index, seed, parents, train, search, validation, trials=96, evolve=True):
    rng = random.Random(f"tone-v1:{seed}:{index}")
    mapping, alpha = proposal(index, parents if evolve else [], rng)
    frontier, formulas_tested = explore(mapping, alpha, train, search, rng, parents, evolve, trials)
    feasible = [p for p in frontier.points() if len(release(p.source).encode()) <= BUDGET]
    report = dict(mapping=asdict(mapping), alpha=alpha, formulas=formulas_tested,
                  evaluated=frontier.tried, ceilings={str(cap): round(p.score, 8)
                  for cap in CAPS if (p := frontier.at(cap)) is not None})
    if not feasible:
        return report, None
    winner = min(feasible, key=rank)
    source = release(winner.source)
    if source != rebuild(winner.params):
        raise RuntimeError("Recipe does not reproduce selected source")
    texts = tuple(r.text for r in validation)
    predicted = validation_labels(winner.params, texts)
    inputs = [r.text for r in search]
    if predicted is None:
        inputs.extend(texts)
    inputs.extend(["", "   "])
    labels = predict_source(source, inputs)
    if len(labels) != len(inputs) or labels[-2:] != ["neutral", "neutral"]:
        raise RuntimeError("Candidate violated the public interface")
    search_score = summary(confusion([r.label() for r in search], labels[:len(search)]))["macro_f1"]
    if abs(search_score - winner.score) > 1e-12:
        raise RuntimeError("Compiled score disagrees with the selection score")
    if predicted is None:
        predicted = labels[len(search):-2]
    quality = summary(confusion([r.label() for r in validation], predicted))
    candidate = dict(recipe=winner.params, round=index + 1, bytes=len(source.encode()),
                     sha256=sha256(source.encode()).hexdigest(), search_macro_f1=search_score,
                     validation=quality)
    return report, candidate
