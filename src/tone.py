"""Classify English tone offline using only the standard library."""
import argparse
import json
import re

WEIGHTS = (2, -1, -3)
RULES = {
    "courtesy": r"please|thanks|thank you|could you|would you|kindly|respectfully|sorry|i appreciate|great job|well done|nice work|good point",
    "pressure": r"do it now|hurry up|right now|you must|stop wasting my time",
    "attack": r"shut up|get lost|go away|idiots?|morons?|losers?|jerks?|you suck|screw you|nobody asked you|(?:you are|you're|are you|you sound|you look|you seem) (?:so |really )?(?:stupid|useless|pathetic|dumb|an idiot)",
}
PATTERNS = {key: re.compile(r"\b(?:" + rule + r")\b") for key, rule in RULES.items()}


def evidence(text):
    normalized = " ".join(text.casefold().replace("’", "'").split())
    hits = {}
    for name, pattern in PATTERNS.items():
        for match in pattern.finditer(normalized):
            prefix = normalized[:match.start()]
            if name == "attack" and re.search(r"\b(?:not|aren't|isn't|never)(?: an?| such an?)? $", prefix):
                continue
            hits[name] = match.group()
            break
    return hits


def score(hits, weights):
    return sum(weight for name, weight in zip(RULES, weights) if name in hits)


def label(value):
    return "friendly" if value > 0 else "hostile" if value < 0 else "neutral"


def analyze(text):
    hits = evidence(text)
    value = score(hits, WEIGHTS)
    return {"label": label(value), "score": value, "evidence": hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify the tone of an English message offline.")
    parser.add_argument("text", help="English text to classify")
    print(json.dumps(analyze(parser.parse_args().text)))
