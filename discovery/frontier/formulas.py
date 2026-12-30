"""Bounded integer expression trees, plus matched random and evolutionary proposals."""
import numpy as np

# Leaves are abstract statistics. A tree contains no code or text fragments.
TERMS = {"score": "n", "chars": "len(s)", "words": "len(s.split())", "unique": "len(set(s))",
         "upper": "sum(map(str.isupper,s))", "question": "s.count('?')", "bang": "s.count('!')"}
OPS = ("+", "-", "*", "ratio")
ROOT = "score"
LIMIT = 2**29


def columns(texts):
    clean = [t.strip() for t in texts]
    return {
        "chars": np.array(list(map(len, clean))),
        "words": np.array([len(t.split()) for t in clean]),
        "unique": np.array([len(set(t)) for t in clean]),
        "upper": np.array([sum(map(str.isupper, t)) for t in clean]),
        "question": np.array([t.count("?") for t in clean]),
        "bang": np.array([t.count("!") for t in clean]),
    }


def render(tree, depth=0):
    if depth > 3:
        raise ValueError("Expression too deep")
    if isinstance(tree, str):
        return TERMS[tree]
    op, x, y = tree
    a, b = render(x, depth + 1), render(y, depth + 1)
    if op not in OPS:
        raise ValueError("Unknown operation")
    return f"({a}*16//(abs({b})+1))" if op == "ratio" else f"({a}{op}{b})"


def values(tree, features):
    if isinstance(tree, str):
        out = features[tree]
    else:
        op, x, y = tree
        a = values(x, features)
        b = values(y, features)
        if op == "+":
            out = a + b
        elif op == "-":
            out = a - b
        elif op == "*":
            out = a * b
        elif op == "ratio":
            out = a * 16 // (np.abs(b) + 1)
        else:
            raise ValueError("Unknown operation")
    # Reject oversized intermediates before they can overflow int64 on the next operation.
    if out.max() > LIMIT or out.min() < -LIMIT:
        raise OverflowError("Tree exceeds the evaluation range")
    return out


def random_tree(rng, depth=3):
    if not depth or rng.random() < 0.42:
        return rng.choice(tuple(TERMS))
    return (rng.choice(OPS), random_tree(rng, depth - 1), random_tree(rng, depth - 1))


def propose(rng, parents, evolve=True):
    """Keep a score leaf. Crossover can reuse either parent's subexpression."""
    if not evolve or not parents or rng.random() < 0.35:
        left, right = ROOT, random_tree(rng, 2)
    else:
        parent = rng.choice(parents)
        donor = rng.choice(parents)
        left = ROOT if isinstance(parent, str) else parent[1]
        right = rng.choice(tuple(TERMS)) if isinstance(donor, str) else donor[2]
        if rng.random() < 0.5:
            left = (rng.choice(OPS), ROOT, random_tree(rng, 1))
        else:
            right = random_tree(rng, 2)
    if rng.random() < 0.33:
        left, right = right, left
    return (rng.choice(OPS), left, right)


def uses_score(tree):
    return tree == ROOT if isinstance(tree, str) else uses_score(tree[1]) or uses_score(tree[2])
