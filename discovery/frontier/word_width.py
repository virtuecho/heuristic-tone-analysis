"""A separate neutrality coefficient on the same IDs as a frozen word correction."""
from base64 import b85encode
import struct

import numpy as np

from benchmarks.evaluate import LABELS
from discovery.frontier import encoding, features, style
from discovery.frontier.linear import balanced
from discovery.frontier.pareto import EMPTY_GUARD
from discovery.frontier.vector_codec import integer

PEAKS = (4, 8, 16, 32, 64, 127)


def coefficients(counts, y, penalty, direction=None):
    """Fit only on selected words. Intercept and nuisance columns have no penalty."""
    controls = [np.ones(len(y))]
    if direction is not None:
        controls.extend([direction, np.abs(direction)])
    design = np.column_stack([*controls, counts])
    target = 3. * (y == 1) - 1
    scale = np.sqrt(balanced(y))
    ridge = np.zeros((counts.shape[1], design.shape[1]))
    ridge[:, len(controls):] = np.sqrt(penalty) * np.eye(counts.shape[1])
    weights = np.linalg.lstsq(np.vstack((design*scale[:, None], ridge)),
                              np.r_[target*scale, np.zeros(len(ridge))], rcond=None)[0]
    return weights[len(controls):]


def quantized(weights, peak):
    return np.rint(weights * peak / max(np.abs(weights).max(), 1e-12)).astype(int).tolist()


def band(recipe):
    spec = recipe["style"]
    if (spec["mode"] != "direction" or "evidence" in spec
            or len({w for d, w in spec["points"]}) != 1):
        raise ValueError("Expected a fixed initial width")
    return integer(-spec["points"][0][1], 0, 2**31-1)


def inputs(recipe, texts, margins):
    spec = recipe["style"]
    indices = style.states(style.columns(texts), spec["features"])
    lengths = np.array([1 + len(s.split()) for s in texts])
    den = np.maximum(spec.get("minimum", 2), lengths)
    direction = 2 * (16 * margins // den) + np.asarray(spec["points"])[indices, 0]
    return direction, den


def counts(recipe, corpus):
    ids = [key for key, _ in recipe["correction"]["weights"]]
    return corpus.counts(features.ID_SPACE)[:, ids].toarray().astype(np.int64)


def labels(recipe, texts, margins, corpus):
    direction, den = inputs(recipe, texts, margins)
    width = counts(recipe, corpus) @ recipe["word_width"]["weights"]
    width = np.maximum(0, band(recipe) + 16 * width // den)
    return [LABELS[1] if not s.strip() or abs(d) <= w else LABELS[0] if d > 0 else LABELS[2]
            for s, d, w in zip(texts, direction, width, strict=True)]


def render(recipe):
    """Only numeric fields and whitelisted templates enter the exported source."""
    spec = recipe["style"]
    width = band(recipe)
    if (recipe["codec"] != "huffman" or recipe["mapping"]["kind"] != "trigram"
            or recipe["mapping"]["presence"] is not False
            or tuple(recipe["tree"]) != ("ratio", "score", "words")
            or any(k not in style.TESTS for k in spec["features"])):
        raise ValueError("Expected a length-normalized byte model with observable style inputs")
    shifts = [integer(d, -2**31, 2**31-1) for d, _ in spec["points"]]
    mask, blank = style.index_expression(spec["features"])
    if len(shifts) != 1 << len(spec["features"]):
        raise ValueError("Incomplete direction table")
    minimum = integer(spec.get("minimum", 2), 2, 11)
    size = integer(recipe["mapping"]["width"], 1, 65536)
    if len(recipe["weights"]) != size:
        raise ValueError("Incomplete byte weights")
    correction = recipe["correction"]
    if features.correction_map(correction) != features.WORD_COUNTS:
        raise ValueError("Width weights require trimmed token counts")
    factor = integer(correction["scale"], 1, 8)
    stream = encoding.direct_table(recipe["weights"], recipe["bits"], recipe.get("deflate"))
    data = bytearray()
    last = -1
    for (key, d), e in zip(correction["weights"], recipe["word_width"]["weights"], strict=True):
        last = integer(key, last+1, 65535)
        data.extend(struct.pack("<Hbb", last, integer(d, -127, 127), integer(e, -127, 127)))
    encoded = b85encode(data).decode("ascii")
    prefix = "import base64,struct,zlib\n" + stream.declaration
    prefix += f"R={{k:v for k,*v in struct.iter_unpack('<Hbb',base64.b85decode('{encoded}'))}}\n"
    guard = EMPTY_GUARD if abs(shifts[blank]) > width else ""
    guard = guard.replace("return'neutral'", "return(0,0)if scores else'neutral'")
    _, key, _ = features.WORD_COUNTS.expression()
    _, index, loop = features.Map("trigram", size, False).expression()
    mask = mask.replace(" in s", "in s").replace("(any(map(str.isdigit,s)))", "any(map(str.isdigit,s))")
    return (prefix + "def predict(t,scores=False):" + guard + "s=t.strip();t=s.lower();"
            f"m,e=map(sum,zip((0,0),*(R.get({key},(0,0))for w in t.split())));"
            f"t=t.encode();n=sum(W[{index}]-7 for {loop})*{factor}+m;"
            f"l=max({minimum},len(s.split())+1);d=2*(n*16//l)+{style.lookup(shifts, mask)};"
            f"e=max(0,{width}+e*16//l);return(d,e)if scores else"
            "('neutral','friendly','hostile')[(abs(d)>e)*(1+(d<0))]\n")
