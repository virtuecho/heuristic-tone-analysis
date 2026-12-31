"""Test a length-normalized word contribution to the neutral band on a frozen direction."""
import numpy as np

from benchmarks.evaluate import LABELS
from discovery.frontier import engine, style
from discovery.frontier.linear import targets
from discovery.frontier.pareto import Frontier, Program
from research.joint import paired_f1

GAINS = tuple(sign * 2**i for i in range(7) for sign in (-1, 1))


def render(recipe):
    spec, band = recipe["style"], recipe["band"]
    values = [d for d, _ in spec["points"]]
    width = -spec["points"][0][1]
    mask, blank = style.index_expression(spec["features"])
    body = style.prefix(recipe)
    term = str(-width)
    gain = band["gain"]
    if gain:
        # Share the length denominator between both coordinates.
        body = body.replace("n=n*16//(len(s.split())+1);", "l=len(s.split())+1;n=n*16//l;")
        word = "abs(m)" if band["absolute"] else "m"
        # Keep a negative gain inside the floor division, including its minus sign.
        term = f"-max(0,{width}+{gain:d}*{word}//l)"
    code = style.separate_code(style.lookup(values, mask), term)
    return style.finish(body, code, abs(values[blank]) > width, True)


def inputs(recipe, texts):
    spec = recipe["style"]
    length = np.array([len(t.split()) + 1 for t in texts])
    word = engine.validation_sums(engine.WORD_COUNTS, recipe["correction"]["weights"], texts)
    states = style.states(style.columns(texts), spec["features"])
    direction = 2 * (16 * engine.margin(recipe, texts) // length) + np.array(spec["points"])[states, 0]
    return direction, word, length


def widths(recipe, word, length):
    band = recipe["band"]
    initial = -recipe["style"]["points"][0][1]
    x = abs(word) if band["absolute"] else word
    return np.maximum(0, initial + band["gain"] * x // length)


def labels(recipe, texts):
    direction, word, length = inputs(recipe, texts)
    width = widths(recipe, word, length)
    return [LABELS[1] if not t.strip() or abs(d) <= w else LABELS[0] if d > 0 else LABELS[2]
            for t, d, w in zip(texts, direction, width)]


def select(current, search):
    spec = dict(current.params["style"], scores_api=True)
    spec.pop("evidence", None)
    if spec["mode"] != "direction" or len({e for _, e in spec["points"]}) != 1:
        raise ValueError("Expected a first-stage direction with a fixed initial band")
    base = dict(current.params, style=spec)
    direction, word, length = inputs(base, tuple(row.text for row in search))
    choices = [dict(gain=0, absolute=False)]
    choices.extend(dict(gain=k, absolute=a) for a in (False, True) for k in GAINS)
    recipes = [dict(base, band=option) for option in choices]
    bands = np.stack([widths(r, word, length) for r in recipes])
    scores = paired_f1(direction, bands, targets(search))
    programs = [Program(render(r), float(s), r) for r, s in zip(recipes, scores)]
    front = Frontier(engine.BUDGET - engine.RELEASE_COST)
    front.extend(programs)
    if programs[0].size > front.limit:
        raise ValueError("Fixed-width control exceeds the release budget")
    return {"fixed-1024": programs[0], "wordband-1024": front.at(front.limit)}
