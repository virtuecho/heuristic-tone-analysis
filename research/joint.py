"""Compare joint and sequential calibration without changing the live search schedule."""
from itertools import combinations

import numpy as np

from discovery.frontier import engine, style
from discovery.frontier.linear import targets
from discovery.frontier.pareto import Frontier, Program


def paired_f1(direction, widths, truth):
    """Score one direction against several half-widths, keeping ties neutral."""
    positive = direction > widths
    negative = direction < -widths
    friendly = positive.sum(axis=1)
    hostile = negative.sum(axis=1)
    neutral = len(truth) - friendly - hostile
    f, n, h = np.bincount(truth, minlength=3)
    return np.mean([
        2*(positive & (truth == 0)).sum(axis=1) / np.maximum(f + friendly, 1),
        2*((~positive & ~negative) & (truth == 1)).sum(axis=1) / np.maximum(n + neutral, 1),
        2*(negative & (truth == 2)).sum(axis=1) / np.maximum(h + hostile, 1),
    ], axis=0)


def search(base, fit, search_rows, *, scales, smooth):
    """Search all disjoint pairs under the byte cap, including the scores API."""
    recipe = base.params
    limit = engine.BUDGET - engine.RELEASE_COST
    texts = tuple(r.text for r in search_rows)
    lengths = np.array([len(t.split()) for t in texts])
    scores = engine.margin(recipe, texts) * 16 // (lengths + 1)
    body = style.prefix(recipe)
    fit_x = style.columns(tuple(row.text for row in fit))
    search_x = style.columns(texts)
    y, truth = targets(fit), targets(search_rows)
    directions, widths = [], []
    flags = {name: 1 << i for i, name in enumerate(style.TESTS)}
    for length in (1, 2):
        for names in combinations(style.TESTS, length):
            d, e = style.effects(style.states(fit_x, names), 2**length, y, smooth)
            index = style.states(search_x, names)
            mask, blank = style.index_expression(names)
            bits = sum(flags[k] for k in names)
            # Different gains can round to identical tables for the same tests.
            seen_d, seen_w = set(), set()
            for scale in scales:
                table = style.points(recipe["lo"], recipe["hi"], d, e, "direction", scale)
                shift = table[:, 0]
                width = table[0, 1] + 2*np.rint(e*scale).astype(np.int64)
                if shift.min() != shift.max() and tuple(shift) not in seen_d:
                    seen_d.add(tuple(shift))
                    spec = dict(mode="direction", features=list(names), points=table.tolist(),
                                scale=scale, smooth=smooth, scores_api=True)
                    directions.append((bits, len(style.lookup(shift.tolist(), mask)), abs(shift[blank]),
                                       2*scores + shift[index], spec))
                if width.min() != width.max() and width.max() <= 0 and tuple(width) not in seen_w:
                    seen_w.add(tuple(width))
                    extra = dict(features=list(names), values=width.tolist(), scale=scale)
                    widths.append((bits, len(style.lookup(extra["values"], mask)), -width[blank], -width[index], extra))

    front = Frontier(limit)
    if not widths or not directions:
        return front
    # Each lookup contributes its own ASCII bytes. The blank guard is the
    # only code whose presence depends on both coordinates.
    costs = np.array([len(style.finish(body, style.separate_code("", ""), guard, True).encode())
                      for guard in (False, True)])
    masks, lengths, blank_width, values, extras = zip(*widths)
    masks, lengths, blank_width = map(np.asarray, (masks, lengths, blank_width))
    values = np.stack(values)
    tried = 0
    for bits, size, blank, direction, spec in directions:
        sizes = size + lengths + costs[(blank > blank_width).astype(int)]
        legal = np.flatnonzero(((masks & bits) == 0) & (sizes <= limit))
        tried += len(legal)
        # Bound temporary matrices for a large private search split.
        batch = max(1, 262144 // len(truth))
        for start in range(0, len(legal), batch):
            ids = legal[start:start+batch]
            scores_at_width = paired_f1(direction, values[ids], truth)
            for i, score in zip(ids, scores_at_width):
                current = front.entries.get(sizes[i])
                if current is not None and current.score > score:
                    continue
                model = dict(spec, evidence=extras[i])
                program = Program(style.render(body, model), float(score), dict(recipe, style=model))
                if program.size != sizes[i]:
                    raise ValueError("Joint program size differs from the emitted source")
                front.add(program)
    front.tried = tried
    return front
