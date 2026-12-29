"""Score English requests with an exported experimental politeness model."""
import argparse
import json
import re
from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "politeness.json"


def features(text):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?|[!?.:,;]+", text.casefold().replace("’", "'"))
    words = ["^", *tokens, "$"]
    cues = set(tokens)
    for n in (2, 3):
        cues.update(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))
    return cues


def score(cues, weights):
    return sum(weights.get(cue, 0) for cue in cues)


def band(value, thresholds):
    low, high = thresholds
    return -1 if value < low else 1 if value > high else 0


def predict(text, model):
    return band(score(features(text), model["weights"]), model["thresholds"])


def explain(text, model):
    weights = model["weights"]
    hits = {c: weights[c] for c in sorted(features(text)) if c in weights}
    value = sum(hits.values())
    thresholds = model["thresholds"]
    label = {-1: "impolite", 0: "neutral", 1: "polite"}[band(value, thresholds)]
    return {"label": label, "score": value, "thresholds": thresholds, "evidence": hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--explain", action="store_true", help="Print cue weights and thresholds")
    parser.add_argument("text")
    args = parser.parse_args()
    model = json.loads(args.model.read_text(encoding="utf8"))
    result = explain(args.text, model)
    print(json.dumps(result) if args.explain else result["label"])
