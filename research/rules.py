"""Readable controls for the 997-byte model. No training or threshold changes."""
import re

from discovery.compact import seeds
from benchmarks.legacy.tone import W


def deployed():
    return {cue: index - 6 for index, group in enumerate(W) for cue in group.split("|") if cue}


def rule(weights, *, quotes=True, negation=True):
    patterns = {}
    for weight in set(weights.values()):
        cues = "|".join(sorted(k for k, v in weights.items() if v == weight))
        patterns[weight] = re.compile(r"\b(" + cues + r")((?<=\w{3})(s|es|in|ing|ed|ers?))?\b")

    def predict(text):
        text = text.lower()
        if quotes:
            text = re.sub(r'"[^"]*"|“[^”]*”', " ", text)
        text = " " + re.sub("[^a-z]+", " ", text)
        if negation:
            text = re.sub(r" (not|never|\w+n t) ((an?|so|very) )?\w+", "", text)
        score = sum(weight for weight, pattern in patterns.items() if pattern.search(text))
        return "friendly" if score > 1 else "hostile" if score < -2 else "neutral"

    return predict


def ablations():
    weights, initial = deployed(), seeds()
    # "a fool" was pruned when "fool" joined the same group. Distinguish
    # deleting additions from rebuilding the exact original seed table.
    return {
        "no-quote-mask": rule(weights, quotes=False),
        "no-negation-mask": rule(weights, negation=False),
        "no-addressee": rule({k: v for k, v in weights.items() if v != -1}),
        "no-additions": rule({k: v for k, v in weights.items() if k in initial}),
        "original-seeds": rule(initial),
        "only-additions": rule({k: v for k, v in weights.items() if k not in initial}),
    }
