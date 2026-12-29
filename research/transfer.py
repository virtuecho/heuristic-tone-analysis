"""Evaluate the locked IAC predictors on the UCC hostility label only."""
import argparse
import json
from pathlib import Path

from benchmarks import reference, ucc
from benchmarks.compact import binary

ROOT = Path(__file__).resolve().parent
FREEZE = ROOT / "results/development.json"


def compare(comments, predictions):
    decisions = {k: [label == "hostile" for label in labels] for k, labels in predictions.items()}
    decisions["always-hostile"] = [True] * len(comments)
    decisions["reference-attack"] = [reference.attack(c.text)["label"] == "attack" for c in comments]
    if any(len(p) != len(comments) for p in decisions.values()):
        raise ValueError("Misaligned UCC predictions")
    subsets = {
        "all": range(len(comments)),
        "sarcastic": [i for i, c in enumerate(comments) if c.sarcastic],
        "not-sarcastic": [i for i, c in enumerate(comments) if not c.sarcastic],
        "confidence-0.8": [i for i, c in enumerate(comments) if c.confidence >= 0.8],
    }
    report = {}
    for name, indices in subsets.items():
        truth = [comments[i].hostile for i in indices]
        scores = {k: binary(truth, [p[i] for i in indices]) for k, p in decisions.items()}
        report[name] = dict(n=len(indices), hostile=sum(truth), models=scores)
    return report


def run(directory):
    from research import study
    development, models = study.fit(*study.iac.load(directory))
    frozen = FREEZE.read_bytes()
    study.check_freeze(development, json.loads(frozen))
    comments, counts = ucc.load(directory)
    predictions = study.predict(comments, *models)
    report = compare(comments, predictions)
    return {"source_sha256": ucc.CHECKSUM, "freeze_sha256": study.digest(frozen),
            "manifest_sha256": study.digest(ucc.OVERLAP.read_bytes()), "screening": counts,
            "scores": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    result = run(args.directory)
    with args.output.open("x", encoding="utf8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    print(result["screening"])
    for model, scores in result["scores"]["all"]["models"].items():
        print(f"{model:<20} P={scores['precision']:.3f} R={scores['recall']:.3f} F1={scores['f1']:.3f}")
