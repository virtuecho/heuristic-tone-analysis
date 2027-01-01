"""One resumable generation of integer program search. No deployed file is written."""
from copy import deepcopy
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
from discovery.frontier import axes, formulas, residual, style, vector_codec, word_width
from discovery.frontier.encoding import complete, portable_recipe, quantize, restore_prefix, shortest
from discovery.frontier.features import (
    Corpus, ID_SPACE, INDEXED, KINDS, Map, SPLIT_MAPS, TAGGED_PAIRS, WORD_COUNTS, correction_map, id_space,
)
from discovery.frontier.linear import BITS, CLIPPING, fit_ridge, indexed_tables, refine_rounding, row_weights, targets
from discovery.frontier.schedule import INITIAL, round_plan
from discovery.frontier.pareto import CAPS, EMPTY_GUARD, Frontier, Program, calibrated

BUDGET = max(CAPS)
ANCHOR_WIDTH = 375
ANCHOR_ALPHA = 3579.93415
# Round 685742's proposal, without its fitted weights or selected features.
RELEASE_GRID = dict(smooth=17, scales=(123, 28, 69, 86, 116, 80))
CLI = """if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
"""

# These caches are keyed only by text, so keep fitted values out of them.
_corpus = lru_cache(maxsize=len(set(KINDS + INDEXED + vector_codec.KINDS)))(Corpus)
_columns = lru_cache(maxsize=2)(formulas.columns)
_validation = lru_cache(maxsize=4)(Corpus)


def inference(source):
    """The importable predictor, including the public keyword argument."""
    args = ",scores=False" if "def predict(t,scores=False):" in source else ""
    header = f"def predict(t{args}):"
    if header not in source:
        raise ValueError("Missing inference header")
    return source.replace(header, f"def predict(text{args}):\n t=text\n ", 1)


def release(source):
    """Count the actual public interface, including training dispatch and CLI."""
    return "import sys\n" + inference(source) + CLI


HEADER = "def predict(t):"
RELEASE_COST = len(release(HEADER).encode()) - len(HEADER)


def expression(prefix, tree):
    if tree == formulas.ROOT:
        return prefix
    header = "def predict(t):"
    return prefix.replace(header, header + "s=t.strip();", 1) + ";n=" + formulas.render(tree)


def rebuild(recipe):
    """Reconstruct only from numeric data and whitelisted grammar tokens."""
    if "word_width" in recipe:
        return release(word_width.render(recipe))
    if "axes" in recipe:
        return release(vector_codec.render(recipe))
    if "style" in recipe:
        return release(style.render(style.prefix(recipe), recipe["style"]))
    if "rate" in recipe.get("correction", {}) and recipe["tree"] != formulas.ROOT:
        raise ValueError("Rate normalization requires an additive margin")
    prefix = expression(restore_prefix(recipe), recipe["tree"])
    lo, hi = recipe["lo"], recipe["hi"]
    if not lo < 0 <= hi:
        prefix = prefix.replace("def predict(t):", "def predict(t):" + EMPTY_GUARD, 1)
    return release(complete(prefix, lo, hi))


def predict_source(source, texts, *, with_scores=False):
    # Execute the generated standard-library program outside the trainer's interpreter.
    runner = "__name__='candidate'\n" + source + "\nimport json,sys\nrows=json.load(sys.stdin)\n"
    runner += "labels=[predict(t) for t in rows]\npairs=None\n"
    if "def predict(text,scores=False):" in source:
        if with_scores:
            runner += "pairs=[]\n"
        runner += """for t,label in zip(rows,labels):
 d,w=predict(t,scores=True)
 if type(d) is not int or type(w) is not int or w<0:
  raise ValueError('Expected integer direction and nonnegative neutral width')
 if label!=('neutral' if abs(d)<=w else 'friendly' if d>0 else 'hostile'):
  raise ValueError('Scores disagree with the public prediction')
"""
        if with_scores:
            runner += " pairs.append((d,w))\n"
    runner += "print(json.dumps([labels,pairs]))" if with_scores else "print(json.dumps(labels))"
    output = subprocess.check_output([sys.executable, "-I", "-S", "-c", runner],
                                     input=json.dumps(texts), text=True, timeout=120)
    return json.loads(output)


def proposal(index, parents, rng, *, indexed=False):
    if index < len(INITIAL):
        kind, width, presence = INITIAL[index]
        return Map(kind, width, presence), 32.0
    if indexed and (index - len(INITIAL)) % 6 == 0:
        if index == len(INITIAL):
            return Map("word-trim", ID_SPACE, False), 256.0
        return Map(rng.choice(INDEXED), ID_SPACE, rng.choice((False, True))), round(2 ** rng.uniform(4, 11), 5)
    if parents and rng.random() < 0.65:
        parent = rng.choice(parents)
        params = parent["mapping"]
        kind = params["kind"] if rng.random() < 0.85 else rng.choice(KINDS)
        if params["width"] == ID_SPACE and kind in INDEXED:
            width = ID_SPACE
        else:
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


def correction_proposal(parents, rng):
    """Vary the two regularizers separately, periodically starting a new map."""
    previous = [p for p in parents if "correction" in p]
    if previous and rng.random() < 0.5:
        parent = rng.choice(previous)
        width = max(128, min(560, parent["mapping"]["width"] + rng.randint(-61, 61)))
        alpha = min(4096.0, max(256.0, parent["alpha"] * 2 ** rng.uniform(-1, 1)))
        extra = parent["correction"]
        strength = min(4096.0, max(16.0, extra["alpha"] * 2 ** rng.uniform(-2, 2)))
        residual = extra["residual"] ^ (rng.random() < 0.2)
    else:
        width = rng.randint(128, 560)
        alpha = 2048.0
        strength = 2 ** rng.uniform(5, 11)
        residual = rng.choice((True, False))
    return width, round(alpha, 5), round(strength, 5), "residual" if residual else "independent"


def fitted_tables(mapping, x, y, alpha, rng):
    """Use only fitting rows for support screening, coefficient ranking and weights."""
    if mapping.indexed:
        for pairs in indexed_tables(x, y, mapping.presence, alpha):
            yield 8, 1.0, pairs
        return
    weights = fit_ridge(x, y, mapping.presence, alpha)
    seen = set()
    for bits in BITS:
        for clip in (*CLIPPING, rng.uniform(0.10, 0.95)):
            q = quantize(weights, bits, clip)
            key = bits, q.tobytes()
            if key in seen or not q.any():
                continue
            seen.add(key)
            yield bits, clip, q.tolist()


def weight_vector(mapping, weights):
    if not mapping.indexed:
        return np.asarray(weights, dtype=np.int64)
    q = np.zeros(mapping.width, dtype=np.int64)
    ids, values = zip(*weights)
    q[list(ids)] = values
    return q


def explore(mapping, alpha, train, search, rng, parents=(), evolve=True, trials=96):
    """Fit on train. Select quantization and expression on search. Never read dev here."""
    corpus = _corpus(tuple(r.text for r in (*train, *search)), mapping.kind)
    x = corpus.counts(mapping.width)
    if mapping.presence:
        x.data[:] = 1
    valid, truth = x[len(train):], targets(search)
    frontier = Frontier()
    for bits, clip, weights in fitted_tables(mapping, x[:len(train)], targets(train), alpha, rng):
        prefix, codec = shortest(mapping, weights, bits)
        if len(complete(prefix, -1, 0)) > BUDGET:
            continue
        recipe = dict(mapping=asdict(mapping), alpha=alpha, bits=bits, clip=clip, codec=codec,
                      tree=formulas.ROOT, weights=weights)
        frontier.extend(calibrated(prefix, valid @ weight_vector(mapping, weights), truth, recipe))
    base = frontier.at(BUDGET - RELEASE_COST)
    if base is None or not trials:
        return frontier, 0
    recipe = base.params
    q = weight_vector(mapping, recipe["weights"])
    prefix, _ = shortest(mapping, recipe["weights"], recipe["bits"])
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


def additive_programs(mapping, weights, bits, alpha, signal, truth, lengths, correction=None):
    """Compare a raw margin and an integer length adjustment with the same weights."""
    prefix, codec = shortest(mapping, weights, bits, correction=correction)
    recipe = dict(mapping=asdict(mapping), weights=weights, bits=bits, alpha=alpha, clip=1.0, codec=codec)
    if correction is not None:
        recipe["correction"] = correction
    for tree in (formulas.ROOT, ("ratio", "score", "words")):
        body = expression(prefix, tree)
        if len(complete(body, -1, 0)) + RELEASE_COST > BUDGET:
            continue
        scores = formulas.values(tree, dict(score=signal, words=lengths))
        yield from calibrated(body, scores, truth, dict(recipe, tree=tree))


def combined(train, search, width, alpha, word_alphas, modes, *, short_weight=1.0):
    """Learn one additive score from overlapping bytes and sparse whole words."""
    texts = tuple(r.text for r in (*train, *search))
    n = len(train)
    y, truth = targets(train), targets(search)
    lengths = _columns(tuple(r.text for r in search))["words"]
    results = {key: Frontier(BUDGET - RELEASE_COST) for key in modes}
    mapping = Map("trigram", width, False)
    x = _corpus(texts, mapping.kind).counts(width)
    factors = None
    if short_weight != 1.0:
        factors = np.where(_columns(texts[:n])["words"] <= 10, short_weight, 1.0)
    coefficients = fit_ridge(x[:n], y, False, alpha, factors=factors)
    weights = quantize(coefficients, 4, 1.0)
    byte_score = (x[n:] @ weights).astype(np.int64)
    if "bytes" in modes:
        results["bytes"].extend(additive_programs(mapping, weights.tolist(), 4, alpha, byte_score, truth, lengths))
    words = _corpus(texts, WORD_COUNTS.kind).counts(WORD_COUNTS.width)
    a, b = words[:n], words[n:]
    for residual in (False, True):
        mode = "residual" if residual else "independent"
        include_words = not residual and "words" in modes
        if mode not in modes and not include_words:
            continue
        offset = x[:n] @ coefficients if residual else None
        sizes = (12, 24, 48, 64, 96, 128) if include_words else (12, 24, 48, 64)
        for strength in word_alphas:
            for pairs in indexed_tables(a, y, False, strength, sizes, offset=offset, factors=factors):
                word_score = (b @ weight_vector(WORD_COUNTS, pairs)).astype(np.int64)
                if include_words:
                    results["words"].extend(additive_programs(WORD_COUNTS, pairs, 8, strength,
                                                              word_score, truth, lengths))
                if mode not in modes or len(pairs) > 64:
                    continue
                for scale in (1, 2, 4, 8):
                    extra = dict(weights=pairs, scale=scale, alpha=strength, residual=residual)
                    if short_weight != 1.0:
                        extra["short_weight"] = short_weight
                    signal = scale * byte_score + word_score
                    results[mode].extend(additive_programs(mapping, weights.tolist(), 4, alpha, signal,
                                                           truth, lengths, extra))
    return results


def count_sums(corpus, weights):
    """Sum repeated bucket hits directly, without rebuilding a sparse matrix."""
    terms = weights[corpus.ids % len(weights)]
    # The sentinel makes an empty final row a legal reduceat index.
    sums = np.add.reduceat(np.append(terms, 0), corpus.offsets[:-1])
    sums[np.diff(corpus.offsets) == 0] = 0
    return sums


def validation_sums(mapping, table, texts, *, cache=_validation):
    corpus = cache(texts, mapping.kind)
    weights = weight_vector(mapping, table)
    if mapping.presence:
        x = corpus.counts(mapping.width, presence=True)
        return (x @ weights).astype(np.int64)
    return count_sums(corpus, weights)


def word_sums(extra, texts, *, cache=_validation):
    return validation_sums(correction_map(extra), extra["weights"], texts, cache=cache)


def margin(recipe, texts):
    sums = validation_sums(Map(**recipe["mapping"]), recipe["weights"], texts)
    if extra := recipe.get("correction"):
        sums = sums * extra["scale"] + word_sums(extra, texts)
        if "rate" in extra:
            sums = sums * 16 // (_columns(texts)["words"] + extra["rate"])
    return sums


def adjust_length(base, search, rate):
    """Freeze both tables, then calibrate only the two cuts for a new denominator."""
    extra = dict(base.params["correction"], rate=rate)
    recipe = dict(base.params, tree=formulas.ROOT, correction=extra)
    mapping = Map(**recipe["mapping"])
    prefix, recipe["codec"] = shortest(mapping, recipe["weights"], recipe["bits"], correction=extra)
    scores = margin(recipe, tuple(r.text for r in search))
    frontier = Frontier(BUDGET - RELEASE_COST)
    frontier.extend(calibrated(prefix, scores, targets(search), recipe))
    return frontier


def fit_length_budget(bases, search, rate):
    """Try smaller non-dominated tables only when normalization exceeds the budget."""
    tried = bases.tried
    seen = set()
    for base in reversed(list(bases.points())):
        # One round shares the trigram table. Recalibration discards the old
        # cuts and expression, so identical word contributions need one pass.
        extra = base.params["correction"]
        key = extra["scale"], tuple(map(tuple, extra["weights"]))
        if key in seen:
            continue
        seen.add(key)
        adjusted = adjust_length(base, search, rate)
        tried += adjusted.tried
        if adjusted.entries:
            adjusted.tried = tried
            return adjusted
    empty = Frontier(bases.limit)
    empty.tried = tried
    return empty


def validation_labels(recipe, texts):
    """Reuse the same tokenization for all validation passes on a map."""
    if "axes" in recipe:
        return axes.labels(recipe, _validation(texts, recipe["mapping"]["kind"]), texts)
    sums = margin(recipe, texts)
    if "update" in recipe.get("style", {}):
        return residual.labels(recipe["style"], sums, texts, _validation(texts, "word-trim"))
    if "word_width" in recipe:
        return word_width.labels(recipe, texts, sums, _validation(texts, "word-trim"))
    features = dict(_columns(texts), score=sums)
    if "minimum" in recipe.get("style", {}):
        # The ratio adds one. Keep the original text for all style observations.
        features["words"] = np.maximum(features["words"], recipe["style"]["minimum"] - 1)
    try:
        values = formulas.values(recipe["tree"], features)
    except OverflowError:
        return None  # Use arbitrary-precision Python for unusually long replies.
    if "style" in recipe:
        spec = recipe["style"]
        channels = None
        if "ramp" in spec or any(k in style.SIGNALS for k in style.inputs(spec)):
            word = word_sums(recipe["correction"], texts)
            channels = sums - word, word
        return style.labels(spec, values, texts, channels)
    indices = (values > recipe["lo"]).astype(int) + (values > recipe["hi"])
    return [LABELS[2-i] if text.strip() else "neutral" for i, text in zip(indices, texts)]


def checked_predictions(source, recipe, texts, *, full=False):
    """Score all rows in bulk. Check the complete export before saving a winner."""
    batch = validation_labels(recipe, texts)
    if full or batch is None or len(texts) <= 32:
        indices = range(len(texts))
    else:
        # Check a reproducible spread of rows, including both endpoints.
        indices = [i * (len(texts)-1) // 31 for i in range(32)]
    inputs = [texts[i] for i in indices] + ["", "   "]
    if full:
        labels, pairs = predict_source(source, inputs, with_scores=True)
    else:
        labels, pairs = predict_source(source, inputs), None
    if len(labels) != len(inputs) or labels[-2:] != ["neutral", "neutral"]:
        raise RuntimeError("Candidate violated the public interface")
    if batch is not None and labels[:-2] != [batch[i] for i in indices]:
        raise RuntimeError("Export disagrees with batch predictions. Previous checkpoint preserved.")
    if full:
        return labels[:-2], pairs[:-2] if pairs is not None else None
    return (labels[:-2] if batch is None else batch), None


def verify_winner(candidate, validation, *, search=()):
    """Compare every selected prediction to isolated Python before checkpointing."""
    source = rebuild(candidate["recipe"])
    if (sha256(source.encode()).hexdigest() != candidate["sha256"]
            or len(source.encode()) != candidate["bytes"] or candidate["bytes"] > BUDGET):
        raise RuntimeError("Selected source differs from the worker's result")
    texts = tuple(r.text for r in (*search, *validation))
    labels, pairs = checked_predictions(source, candidate["recipe"], texts, full=True)
    if search:
        search_f1 = summary(confusion([r.label() for r in search], labels[:len(search)]))["macro_f1"]
        if abs(search_f1 - candidate["search_macro_f1"]) > 1e-12:
            raise RuntimeError("Compiled score disagrees with search. Previous checkpoint preserved.")
        labels = labels[len(search):]
        if pairs is not None:
            pairs = pairs[len(search):]
    if summary(confusion([r.label() for r in validation], labels)) != candidate["validation"]:
        raise RuntimeError("Compiled predictor disagrees with validation. Previous checkpoint preserved.")
    return labels, pairs


def refit_tables(fit, search, width=ANCHOR_WIDTH, alpha=ANCHOR_ALPHA, strength=42.56561, size=24, scale=4,
                 *, response=None, frequency_power=0., factors=None, byte_scale=None, word_scale=None, rounding=None,
                 split=False, presence=False):
    """Refit the two tables and the cuts. Defaults reproduce round 345618."""
    texts = tuple(r.text for r in fit + search)
    y, n = targets(fit), len(fit)
    x = _corpus(texts, "trigram").counts(width)
    coef = fit_ridge(x[:n], y, False, alpha, response=response, factors=factors, row_scale=byte_scale)
    if rounding is None:
        w = quantize(coef, 4, 1.)
    else:
        if byte_scale is not None or rounding not in ("ridge", "score"):
            raise ValueError("Expected raw counts and a known rounding objective")
        penalty = alpha if rounding == "ridge" else 0.
        w, stats = refine_rounding(x[:n], coef, row_weights(x[:n], y, False, factors), penalty)
    options = {}
    if split:
        options["split"] = True
    if presence:
        options["presence"] = True
    mapping = correction_map(options)
    z = _corpus(texts, mapping.kind).counts(ID_SPACE, presence=presence)
    words = next(indexed_tables(z[:n], y, presence, strength, sizes=(size,), response=response,
                                frequency_power=frequency_power, factors=factors, row_scale=word_scale), None)
    if not words:
        return None
    extra = dict(weights=words, alpha=strength, residual=False, scale=scale, **options)
    signal = x[n:] @ w * scale + z[n:] @ weight_vector(mapping, words)
    lengths = np.array([len(r.text.split()) for r in search])
    programs = additive_programs(Map("trigram", width, False), w.tolist(), 4, alpha,
                                 signal.astype(np.int64), targets(search), lengths, extra)
    base = min((p for p in programs if p.params["tree"] != "score"), key=rank, default=None)
    if rounding and base:
        details = dict(objective=rounding, **stats)
        return Program(base.source, base.score, dict(base.params, rounding=details))
    return base


@lru_cache(maxsize=1)
def _fixed_tables(fit, search):
    """One entry per process, keyed by complete frozen rows including both sets of labels."""
    return refit_tables(fit, search)


def style_search(fit, search, base, *, signals=False, **options):
    texts = tuple(r.text for r in search)
    recipe = base.params
    if signals:
        both = tuple(r.text for r in fit) + texts
        extra = recipe["correction"]
        b = count_sums(_corpus(both, "trigram"), np.asarray(recipe["weights"], dtype=np.int64)) * extra["scale"]
        m = word_sums(extra, both, cache=_corpus)
        n = len(fit)
        options.update(fit_channels=(b[:n], m[:n]), search_channels=(b[n:], m[n:]))
        sums = b[n:] + m[n:]
    else:
        sums = margin(recipe, texts)
    scores = sums * 16 // (_columns(texts)["words"] + 1)
    return style.search(base, scores, fit, search, BUDGET - RELEASE_COST, **options)


def length_floors(program, search, *, frontier=None):
    """Keep the two axes fixed and select a denominator floor on search alone."""
    front = frontier if frontier is not None else Frontier(BUDGET - RELEASE_COST)
    recipe = program.params
    spec = dict(recipe["style"], scores_api=True)
    spec.pop("minimum", None)
    texts = tuple(r.text for r in search)
    truth = [row.label() for row in search]
    raw = margin(recipe, texts)
    lengths = _columns(texts)["words"] + 1
    channels = None
    if "ramp" in spec or any(k in style.SIGNALS for k in style.inputs(spec)):
        word = word_sums(recipe["correction"], texts)
        channels = raw - word, word
    for minimum in style.MINIMUMS:
        if minimum == 2 and frontier is not None and recipe["style"] == spec:
            continue  # The existing frontier already contains this exact program.
        choice = spec if minimum == 2 else dict(spec, minimum=minimum)
        params = dict(recipe, style=choice)
        prefix = style.prefix(params)
        source = style.render(prefix, choice)
        if len(source.encode()) > front.limit:
            choice = dict(choice, compact=True)
            params = dict(recipe, style=choice)
            source = style.render(prefix, choice)
        scores = raw * 16 // np.maximum(lengths, minimum)
        predicted = style.labels(choice, scores, texts, channels)
        score = summary(confusion(truth, predicted))["macro_f1"]
        front.add(Program(source, score, params))
    return front


def direct_lookup(program):
    """Try a lossless table layout without changing any fitted values or decisions."""
    if program is None or program.params.get("bits") != 4 or program.params.get("codec") == "huffman":
        return program
    params = dict(program.params, codec="huffman")
    params.pop("deflate", None)
    if "style" in params:
        source = style.render(style.prefix(params), params["style"])
    else:
        body = expression(restore_prefix(params), params["tree"])
        source = complete(body, params["lo"], params["hi"])
    alternative = Program(source, program.score, params)
    return alternative if alternative.size < program.size else program


def style_round(block, rng, fit, search, *, adapt_lengths=True):
    """Refit an anchor or explore nearby tables before conditioning its boundaries."""
    if block < 2 or rng.random() < .45:
        # Keep candidate mutations and future checkpoint changes out of the cache.
        width, alpha = ANCHOR_WIDTH, ANCHOR_ALPHA
        base = deepcopy(_fixed_tables(tuple(fit), tuple(search)))
    else:
        width = rng.randint(160, 400)
        alpha = round(2**rng.uniform(9, 13), 5)
        strength = round(2**rng.uniform(4, 10), 5)
        size = rng.choice((12, 16, 24, 32, 40))
        scale = rng.choice((1, 2, 4, 8))
        base = refit_tables(fit, search, width, alpha, strength, size, scale)
    signals = block % 2 == 1
    name = "channels" if signals else "style"
    frontier = Frontier(BUDGET - RELEASE_COST)
    if base is not None and block == 0:
        # Give a new run a chance to reproduce the release in round 14.
        name = "style-separate"
        frontier = style_search(fit, search, base, modes=("separate",), scores_api=True,
                                require_scores=adapt_lengths,
                                **RELEASE_GRID)["separate"]
    elif base is not None:
        if adapt_lengths:
            base = direct_lookup(base)
        mode = "both" if block == 1 else rng.choice(("both", "separate", "separate", "evidence"))
        if mode == "separate":
            name += "-separate"
        smooth = 10 if block < 2 else rng.randint(1, 80)
        scales = style.SCALES if block < 2 else tuple(rng.sample(range(1, 129), 6))
        frontier = style_search(fit, search, base, modes=(mode,), smooth=smooth, scales=scales,
                                signals=signals, scores_api=True, require_scores=adapt_lengths)[mode]
    if adapt_lengths and name.endswith("-separate"):
        best = frontier.at(frontier.limit)
        if best and "style" in best.params:
            # Keep the original frontier, including any smaller fallback programs.
            length_floors(best, search, frontier=frontier)
            name += "-floor"
    if adapt_lengths and block == 0:
        # Refit with the original capacity first. Repacking after selection
        # preserves the frozen decisions, including old threshold ties.
        original = frontier.at(frontier.limit)
        smaller = direct_lookup(original)
        if smaller is not original:
            frontier.add(smaller)
        name = "floor-refit"
    return asdict(Map("trigram", width, False)), alpha, name, frontier


def vector_round(step, rng, parents, train, search):
    """Explore two outputs using the same search-only parent scores as scalar rounds."""
    rated = isinstance(train[0], axes.RatedReply)
    modes = ("pair", "grid", "pair", "multi" if rated else "pair")
    mode = modes[step % len(modes)]
    # Paired controls change order and ranking in slot four. Slot six
    # shares a codebook with one observed writing state. Slot seven
    # splits punctuation, with the same length unit as the other slots.
    cycle, slot = divmod(step, 8)
    joint_rank = False
    state = None
    presence = False
    if slot == 7:
        mode = "pair"
        kind = ("split-word", "pooled1", "split-pair")[cycle % 3]
        presence = kind == "split-pair"
        width = id_space(kind)
        alpha = 256. if cycle < 3 else round(2**rng.uniform(3, 11), 5)
        balance, power, gain = 1., .35, .5
    elif slot in (4, 6):
        if slot == 4:
            kind = TAGGED_PAIRS[cycle % 2]
            joint_rank = bool(cycle // 2 % 2)
        else:
            kind = "tagged-pair"
            state = ("marks", "surface", "brief")[cycle % 3]
        width, alpha = 2 * ID_SPACE, 256. if step < 32 else round(2**rng.uniform(3, 11), 5)
        balance, power, gain = 1., .35, .5
    elif step < len(modes):
        kind = ("prefix3", "prefix4", "trigram", "word-pair")[step]
        width, alpha = (375, 2048.) if kind == "trigram" else (4096, 256.)
        balance, power, gain = 1., .35, .5
    elif parents and rng.random() < .55:
        p = rng.choice(parents)
        kind = p["mapping"]["kind"]
        width = p["mapping"]["width"]
        presence = p["mapping"]["presence"]
        state = p.get("state")
        joint_rank = p.get("joint_rank", False)
        if kind == "trigram":
            width = min(660, max(96, width + rng.randint(-61, 61)))
        elif kind not in (*TAGGED_PAIRS, *SPLIT_MAPS) and rng.random() < .35:
            width = rng.randint(2048, 4096)
        alpha = round(min(8192., max(4., p["alpha"] * 2**rng.uniform(-1, 1))), 5)
        balance = round(min(1.5, max(0., p["balance"] + rng.uniform(-.2, .2))), 4)
        power = round(min(1., max(0., p["power"] + rng.uniform(-.15, .15))), 4)
        gain = round(min(2., max(.0625, p["gain"] * 2**rng.uniform(-1, 1))), 4)
    else:
        kind = rng.choice(vector_codec.KINDS)
        dense = kind == "trigram"
        width = rng.randint(96, 660) if dense else rng.choice((4096, 65536, rng.randint(2048, 4096)))
        alpha = round(2**rng.uniform(8 if dense else 3, 13 if dense else 11), 5)
        balance = rng.choice((.5, .75, 1., 1.25))
        power = rng.choice((0., .2, .35, .5, .75))
        gain = rng.choice((.125, .25, .5, .75, 1.))
    corpus = _corpus(tuple(r.text for r in (*train, *search)), kind)
    sizes = (32, 48, 64, 80, 96, 112, 144) if width <= 4096 else (24, 40, 64, 80, 96)
    name = "vq-" + mode
    if kind in (*TAGGED_PAIRS, *SPLIT_MAPS):
        sizes = (40, 64, 80)
        name += "-" + (state or kind) + ("-both" if joint_rank else "")
        if presence:
            name += "-once"
    frontier = axes.search(corpus, train, search, kind=kind, width=width, alpha=alpha, modes=(mode,),
                           sizes=sizes, gains=(gain,), lengths=(0, 1, 24), balance=balance,
                           power=power, limit=BUDGET - RELEASE_COST, scores_api=True,
                           joint_rank=joint_rank, state=state, presence=presence)[mode]
    return dict(kind=kind, width=width, presence=presence), alpha, name, frontier


def generation(index, seed, parents, train, search, validation, trials=96, evolve=True, *,
               refit=False, adapt_lengths=True):
    rng = random.Random(f"tone-v1:{seed}:{index}")
    family, step, pool = round_plan(index, parents) if evolve else ("scalar", 0, [])
    if family == "vector":
        mapping, alpha, mode, frontier = vector_round(step, rng, pool, train, search)
        formulas_tested = 0
    elif family == "style":
        mapping, alpha, mode, frontier = style_round(0 if refit else step, rng, train, search,
                                                    adapt_lengths=adapt_lengths)
        formulas_tested = 0
    elif family == "combined":
        width, alpha, strength, mode = correction_proposal(pool, rng)
        mapping = asdict(Map("trigram", width, False))
        # Every third combined round measures a separate calibration. Only its
        # final program may enter validation, even if its inner score falls.
        adjust = step % 3 == 2
        if adjust:
            mode = "residual"
        frontier = combined(train, search, width, alpha, (strength,), (mode,),
                            short_weight=0.5 if adjust else 1.0)[mode]
        if adjust:
            mode = "length"
            frontier = fit_length_budget(frontier, search, 32)
        formulas_tested = 0
    else:
        spec, alpha = proposal(index, pool, rng, indexed=evolve)
        mapping = asdict(spec)
        mode = "indexed" if spec.indexed else "dense"
        frontier, formulas_tested = explore(spec, alpha, train, search, rng, pool, evolve,
                                            0 if spec.indexed else trials)
    winner = frontier.at(BUDGET - RELEASE_COST)
    report = dict(mapping=mapping, alpha=alpha, mode=mode, formulas=formulas_tested,
                  evaluated=frontier.tried, ceilings={str(cap): round(p.score, 8)
                  for cap in CAPS if (p := frontier.at(cap - RELEASE_COST)) is not None})
    if winner is None:
        return report, None
    source = release(winner.source)
    if len(source.encode()) > BUDGET or source != rebuild(winner.params):
        raise RuntimeError("Recipe does not reproduce selected source")
    texts = tuple(r.text for r in (*search, *validation))
    labels, _ = checked_predictions(source, winner.params, texts)
    search_score = summary(confusion([r.label() for r in search], labels[:len(search)]))["macro_f1"]
    if abs(search_score - winner.score) > 1e-12:
        raise RuntimeError("Batch score disagrees with the selection score")
    predicted = labels[len(search):]
    quality = summary(confusion([r.label() for r in validation], predicted))
    candidate = dict(recipe=portable_recipe(winner.params), round=index + 1, bytes=len(source.encode()),
                     sha256=sha256(source.encode()).hexdigest(), search_macro_f1=search_score,
                     validation=quality)
    return report, candidate
