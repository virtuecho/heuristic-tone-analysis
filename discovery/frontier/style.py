"""Estimate separate direction and non-neutrality shifts from observable reply style."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from benchmarks.evaluate import LABELS
from discovery.frontier.axes import decisions
from discovery.frontier.encoding import restore_prefix
from discovery.frontier.linear import targets
from discovery.frontier.pareto import EMPTY_GUARD, Frontier, Program
from discovery.frontier.vector_codec import integer

# Only fixed expressions can enter an exported program. No word vocabulary.
MARKS = {"question": "?", "bang": "!", "quote": '"', "comma": ",", "lines": "\n", "colon": ":"}
TESTS = {name: f"{mark!r} in s" for name, mark in MARKS.items()}
TESTS.update(short="len(s.split())<=10", medium="len(s.split())<=32", period="s.endswith('.')",
             upper="s[:1].isupper()", digits="any(map(str.isdigit,s))")
SIGNALS = {"positive": "m>0", "negative": "m<0", "active": "m!=0",
           "opposed": "b*m<0", "aligned": "b*m>0", "dominant": "abs(m)>abs(b)"}
EXPRESSIONS = TESTS | SIGNALS
MODES = ("direction", "evidence", "both")
SCALES = (4, 8, 16, 32, 64, 128)
# A nonempty reply already has at least two in its denominator.
MINIMUMS = range(2, 12)


@lru_cache(maxsize=4)
def columns(texts):
    clean = [s.strip() for s in texts]
    data = {k: [m in s for s in clean] for k, m in MARKS.items()}
    lengths = np.array([len(s.split()) for s in clean])
    data.update(short=lengths <= 10, medium=lengths <= 32, period=[s.endswith(".") for s in clean],
                upper=[s[:1].isupper() for s in clean], digits=[any(map(str.isdigit, s)) for s in clean])
    return {name: np.array(v, dtype=np.int64) for name, v in data.items()}


def states(features, names):
    return sum(features[k].astype(np.int64, copy=False) << i for i, k in enumerate(names))


def observations(texts, channels):
    x = columns(tuple(texts))
    if channels is None:
        return x
    b, m = channels
    return dict(x, positive=m > 0, negative=m < 0, active=m != 0,
                opposed=b*m < 0, aligned=b*m > 0, dominant=abs(m) > abs(b))


def effects(state, count, y, smooth):
    """Class log-lifts over independence with additive shrinkage of small cells."""
    if y.ndim == 1:
        obs = np.bincount(state * 3 + y, minlength=count*3).reshape(count, 3)
    else:
        obs = np.stack([np.bincount(state, w, minlength=count) for w in y.T], axis=1)
    expected = obs.sum(axis=1, keepdims=True) * obs.sum(axis=0) / len(y)
    f, n, h = np.log((obs + smooth) / (expected + smooth)).T
    return (f-h)/2, (f+h)/2 - n


def points(lo, hi, d, e, mode, scale):
    # d moves both boundaries together. e changes their separation.
    if mode == "direction":
        e = 0
    elif mode == "evidence":
        d = 0
    low = lo + np.rint((e-d)*scale).astype(np.int64)
    high = hi + np.rint((-e-d)*scale).astype(np.int64)
    if np.any(low >= high):
        return None
    # Double the integer score so half-integer centers require no floating point.
    return np.column_stack((-low-high-1, low-high+1))


def prefix(recipe):
    if tuple(recipe["tree"]) != ("ratio", "score", "words"):
        raise ValueError("Expected the length-normalized base")
    body = restore_prefix(recipe)
    body = body.replace("def predict(t):", "def predict(t):s=t.strip();", 1)
    spec = recipe.get("style", {})
    if "update" in spec:
        from discovery.frontier.features import WORD_COUNTS

        _, key, words = WORD_COUNTS.expression()
        old = f"m=sum(R.get({key},0) for {words});t=t.strip().lower().encode();"
        if old not in body or any(k in SIGNALS for k in inputs(spec)):
            raise ValueError("Token adjustment requires a separate trimmed word table")
        new = f"t=s.lower();j=[{key} for w in t.split()];m=sum(R.get(i,0)for i in j);t=t.encode();"
        body = body.replace(old, new, 1)
    if "minimum" not in spec:
        # Keep older checkpoints byte-for-byte reproducible.
        return body + ";n=n*16//(len(s.split())+1);"
    minimum = integer(spec["minimum"], MINIMUMS.start + 1, MINIMUMS.stop - 1)
    body = body.replace("t=t.strip().lower()", "t=s.lower()", 1)
    return body + f";n=n*16//max({minimum},len(s.split())+1);"


def inputs(spec):
    return (*spec["features"], *spec.get("evidence", {}).get("features", ()))


def index_expression(names):
    if len(names) not in (1, 2) or any(k not in EXPRESSIONS for k in names):
        raise ValueError("Unknown style state")
    mask = EXPRESSIONS[names[0]]
    if len(names) == 2:
        mask = f"({mask})+2*({EXPRESSIONS[names[1]]})"
    empty = sum(1 << i for i, k in enumerate(names) if k in ("short", "medium"))
    return mask, empty


def lookup(values, mask):
    return str(values).replace(" ", "") + "[" + mask + "]"


def separate_code(shift, width):
    return f"d=2*n+{shift};e={width};"


def finish(body, code, guarded, scores_api, *, compact=False):
    guard = EMPTY_GUARD if guarded else ""
    diagnostic = ""
    header = "def predict(t):"
    if scores_api:
        header = "def predict(t,scores=False):"
        diagnostic = "(d,-e)if scores else"
        guard = guard.replace("return'neutral'", "return(0,0)if scores else'neutral'")
        if guarded and compact:
            # Blank inputs can safely reach this point in a length-normalized
            # style program. Reset both scores before the shared return.
            guard = "\n "
            code += "\n if not s:d=e=0\n "
    body = body.replace("def predict(t):", header + guard, 1)
    return body + code + "return" + diagnostic + "('neutral','friendly','hostile')[(abs(d)+e>0)*(1+(d<0))]\n"


def min_evidence(spec):
    """Negated narrowest half-width. An additive width step cannot go below it."""
    if "evidence" in spec:
        return max(spec["evidence"]["values"])
    return max(v for _, v in spec["points"])


def render(body, spec):
    names = spec["features"]
    mask, empty = index_expression(names)
    if spec["mode"] not in MODES or len(spec["points"]) != 2**len(names):
        raise ValueError("Invalid style table")
    table = [(integer(d, -2**31, 2**31-1), integer(e, -2**31, 0)) for d, e in spec["points"]]
    d, e = table[empty]
    if any(k in ("opposed", "aligned", "dominant") for k in inputs(spec)):
        body = body.replace(";n=n*16", ";b=n-m;n=n*16", 1)
    compact = spec.get("compact", False)
    if extra := spec.get("evidence"):
        second, blank = index_expression(extra["features"])
        if spec["mode"] != "direction" or len(extra["values"]) != 2**len(extra["features"]):
            raise ValueError("Invalid evidence table")
        evidence = [integer(v, -2**31, 0) for v in extra["values"]]
        e = evidence[blank]
        code = separate_code(lookup([a for a, _ in table], mask), lookup(evidence, second))
    elif compact and all(w == e for _, w in table):
        code = separate_code(lookup([a for a, _ in table], mask), str(e))
    else:
        code = f"d,e={lookup(table, mask)};d+=2*n;"
    if "update" in spec or "ramp" in spec:
        code = code.replace(" in s", "in s").replace("(any(map(str.isdigit,s)))", "any(map(str.isdigit,s))")
    if "update" in spec:
        update = spec["update"]
        key = integer(update["key"], 0, 65535)
        delta = integer(update["direction"], -2**31, 2**31-1)
        width = integer(update["width"], min_evidence(spec), 2**31-1)
        code += f"r={key} in j;"
        if delta:
            code += f"d+={delta}*r;"
        if width:
            code += f"e-={width}*r;"
    if "ramp" in spec:
        if "update" in spec or not spec.get("scores_api") or "m=sum(" not in body:
            raise ValueError("A length ramp needs both word and byte scores")
        k, zero, active = spec["ramp"]
        k = integer(k, 1, 32)
        zero, active = integer(zero, -64, 64), integer(active, -64, 64)
        slope = str(zero) if zero == active else f"({zero},{active})[m!=0]"
        # Blank text has zero margin. Keep its original width as well.
        body = body.replace("t=t.strip().lower()", "t=s.lower()", 1)
        body = body.replace("len(s.split())+1", "l+1", 1)
        body = body.replace(";n=n*16", ";l=len(s.split())or 32;n=n*16", 1)
        change = f"e-{slope}*max(0,{k}-l)"
        if min(zero, active) < 0:
            change = f"min(0,{change})"
        code += f"e={change};"
    return finish(body, code, abs(d) + e > 0, spec.get("scores_api"), compact=compact)


def coordinates(spec, margins, texts):
    """Recover the unadjusted two coordinates, including the original rounding."""
    fields = columns(texts)
    table = np.asarray(spec["points"])[states(fields, spec["features"])]
    den = np.maximum(1 + np.array([len(t.split()) for t in texts]), spec.get("minimum", 1))
    d = 2*(16*margins // den) + table[:, 0]
    e = table[:, 1]
    if extra := spec.get("evidence"):
        e = np.asarray(extra["values"])[states(fields, extra["features"])]
    return np.column_stack((d, -e))


def classify(scores, table, index, evidence=None):
    values = table[index]
    values[:, 0] += 2*scores
    if evidence is not None:
        values[:, 1] = evidence
    return decisions(values, 0, 0)


def labels(spec, scores, texts, channels=None):
    x = observations(texts, channels)
    evidence = None
    if extra := spec.get("evidence"):
        evidence = np.array(extra["values"])[states(x, extra["features"])]
    index = states(x, spec["features"])
    table = np.array(spec["points"])
    if "ramp" in spec:
        if evidence is None:
            evidence = table[index, 1]
        k, zero, active = spec["ramp"]
        length = np.array([len(t.split()) for t in texts])
        delta = np.where(x["active"], active, zero) * np.maximum(0, k-length)
        evidence = np.minimum(0, evidence - np.where(length, delta, 0))
    pred = classify(scores, table, index, evidence)
    return [LABELS[i] if text.strip() else "neutral" for text, i in zip(texts, pred)]


def search(base, scores, fit, search_rows, limit, *, modes=MODES, scales=SCALES, smooth=10,
           fit_channels=None, search_channels=None, scores_api=False, fit_targets=None, require_scores=False):
    """Select small two-coordinate offsets. The base weights and cuts stay fixed."""
    separate = "separate" in modes
    initial = [mode for mode in MODES if mode in modes or (separate and mode == "direction")]
    fronts = {mode: Frontier(limit) for mode in initial}
    if not require_scores:
        for front in fronts.values():
            front.add(base)
    recipe = base.params
    body = prefix(recipe)
    fit_x = observations(tuple(row.text for row in fit), fit_channels)
    search_x = observations(tuple(row.text for row in search_rows), search_channels)
    y = targets(fit) if fit_targets is None else fit_targets
    truth = targets(search_rows)
    total = np.bincount(truth, minlength=3)

    def add(front, spec, pred):
        hits = np.bincount(truth[truth == pred], minlength=3)
        score = float((2*hits / np.maximum(total + np.bincount(pred, minlength=3), 1)).mean())
        if require_scores:
            # Historical procedures charged only the second stage for scores.
            # Keep both stages reproducible when the first one wins.
            spec = dict(spec, scores_api=True)
        source = render(body, spec)
        if require_scores and len(source.encode()) > limit:
            spec = dict(spec, compact=True)
            source = render(body, spec)
        front.add(Program(source, score, dict(recipe, style=spec)))

    for length in (1, 2):
        for names in combinations(fit_x, length):
            if fit_channels is not None and not any(k in SIGNALS for k in names):
                continue
            d, e = effects(states(fit_x, names), 2**length, y, smooth)
            index = states(search_x, names)
            for mode in initial:
                for scale in scales:
                    table = points(recipe["lo"], recipe["hi"], d, e, mode, scale)
                    if table is None:
                        continue
                    pred = classify(scores, table, index)
                    spec = dict(mode=mode, features=list(names), points=table.tolist(), scale=scale, smooth=smooth)
                    add(fronts[mode], spec, pred)
    if separate:
        # Select the first axis on search, then learn a distinct observation
        # for the neutral band. Keep the first stage as a fallback.
        first = fronts["direction"].at(limit)
        front = fronts["separate"] = Frontier(limit)
        front.extend(fronts["direction"].points())
        front.tried = fronts["direction"].tried
        if first is not None and "style" in first.params:
            spec = first.params["style"]
            table = np.array(spec["points"])
            index = states(search_x, spec["features"])
            unused = [k for k in fit_x if k not in spec["features"]]
            for length in (1, 2):
                for names in combinations(unused, length):
                    _, e = effects(states(fit_x, names), 2**length, y, smooth)
                    second = states(search_x, names)
                    for scale in scales:
                        v = table[0, 1] + 2*np.rint(e*scale).astype(np.int64)
                        if v.max() > 0 or v.max() == v.min():
                            continue
                        extra = dict(features=list(names), values=v.tolist(), scale=scale)
                        pred = classify(scores, table, index, v[second])
                        candidate = dict(spec, evidence=extra)
                        if scores_api:
                            candidate["scores_api"] = True
                        add(front, candidate, pred)
    return {mode: fronts[mode] for mode in modes}
