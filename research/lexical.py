"""Fit independent, byte-limited decision lists on labeled training text."""
from itertools import permutations
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from benchmarks.evaluate import LABELS
from benchmarks.threeway import confusion, summary

BUDGETS = (154, 364, 997)
TOKEN = r"\b[a-z]+\b"


def render(order, first, second):
    """Compile two whole-word tests and a fallback. Input supplies no syntax."""
    if sorted(order) != [0, 1, 2] or not first or not second:
        raise ValueError("Need three distinct classes and two word groups")
    if not all(re.fullmatch("[a-z]+", word) for word in (*first, *second)):
        raise ValueError("Only lowercase ASCII words are allowed")
    a, b, c = (LABELS[i] for i in order)
    return (
        "import re\ndef predict(t):s=re.search;t=t.lower();return "
        f"s(r'\\b({'|'.join(first)})\\b',t)and'{a}'or "
        f"s(r'\\b({'|'.join(second)})\\b',t)and'{b}'or'{c}'\n"
    )


def training_path(x, words, y, order, penalty, budget):
    """Add a word where it improves training macro-F1 most per cost.

    A first-group word can override either a second-group match or the
    fallback. A second-group word only affects fallback predictions.
    """
    first, second, fallback = order
    current = np.full_like(y, fallback)
    actual = np.eye(3, dtype=np.int32)[y]
    support = actual.sum(axis=0)
    size = len(render(order, ["a"], ["b"])) - 2
    groups = [[], []]
    used = np.zeros(len(words), dtype=bool)
    lengths = np.array([len(w) for w in words])
    features = x.T.tocsr()
    while size < budget:
        predicted = np.eye(3, dtype=np.int32)[current]
        tp = (actual * predicted).sum(axis=0)
        denom = support + predicted.sum(axis=0)
        base = np.mean(2 * tp / denom)
        affected = features @ (actual * predicted[:, [fallback]])
        best, choice = 0, None
        for group, target in ((1, second), (0, first)):
            if group == 1:
                from_second = np.zeros_like(affected)
            else:
                from_second = features @ (actual * predicted[:, [second]])
            # Columns correspond to true labels, rows to candidate words.
            moved = affected + from_second
            new_tp = np.tile(tp, (len(words), 1))
            new_denom = np.tile(denom, (len(words), 1))
            for old, counts in ((fallback, affected), (second, from_second)):
                new_tp[:, old] -= counts[:, old]
                new_denom[:, old] -= counts.sum(axis=1)
            new_tp[:, target] += moved[:, target]
            new_denom[:, target] += moved.sum(axis=1)
            costs = lengths + bool(groups[group])
            gain = ((2 * new_tp / new_denom).mean(axis=1) - base) / costs**penalty
            gain[used | (size + costs > budget)] = -np.inf
            j = int(gain.argmax())
            if gain[j] > best + 1e-12:
                best = gain[j]
                choice = group, target, j, int(costs[j])
        if choice is None:
            return
        group, target, j, cost = choice
        used[j] = True
        groups[group].append(words[j])
        size += cost
        hits = features.indices[features.indptr[j]:features.indptr[j + 1]]
        if target == second:
            hits = hits[current[hits] == fallback]
        current[hits] = target
        if all(groups):
            source = render(order, *groups)
            if len(source.encode()) != size:
                raise RuntimeError("Byte accounting mismatch")
            yield source


def select(train, dev, budgets=BUDGETS, min_df=12):
    """Select among twelve paths per ceiling. Use only training vocabulary."""
    vectorizer = CountVectorizer(token_pattern=TOKEN, binary=True, min_df=min_df, dtype=np.int32)
    x = vectorizer.fit_transform(r.text for r in train)
    words = vectorizer.get_feature_names_out().tolist()
    y = np.array([LABELS.index(r.label()) for r in train])
    if len(set(y)) != 3:
        raise ValueError("All three labels are required for training")
    truth = [r.label() for r in dev]
    chosen, trials = {}, []
    for order in permutations(range(3)):
        for penalty in (0.0, 1.0):
            candidates = {}
            for source in training_path(x, words, y, order, penalty, max(budgets)):
                for cap in budgets:
                    if len(source) <= cap:
                        candidates[cap] = source
            for cap, source in candidates.items():
                # Only render() produces executable text. Vocabulary is validated there.
                namespace = {}
                exec(source, namespace)
                predictions = [namespace["predict"](r.text) for r in dev]
                score = summary(confusion(truth, predictions))["macro_f1"]
                trials.append(dict(budget=cap, order=[LABELS[i] for i in order],
                                   penalty=penalty, bytes=len(source), macro_f1=score))
                key = (score, -len(source))
                if cap not in chosen or key > chosen[cap][0]:
                    chosen[cap] = key, source
    if set(chosen) != set(budgets):
        raise ValueError("Training did not produce both groups under every budget")
    return {f"greedy-{cap}": source for cap, (_, source) in chosen.items()}, trials
