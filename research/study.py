"""Fit on training data, lock development choices, then run the frozen comparison."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy
import scipy
import sklearn

from benchmarks import iac, threeway
from benchmarks.evaluate import LABELS
from research import classical, estimates, hashed, lexical, rules
from research.relocation import archived_inputs

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    "research/PROTOCOL.md", "research/requirements.txt", "research/study.py", "research/estimates.py",
    "research/classical.py", "research/hashed.py", "research/lexical.py", "research/rules.py",
    "benchmarks/legacy/tone.py", "benchmarks/legacy/micro.py", "benchmarks/legacy/nano.py", "discovery/compact.py", "discovery/context.py",
    "benchmarks/attacks.py", "benchmarks/politeness.py", "benchmarks/evaluate.py",
    "benchmarks/threeway.py", "benchmarks/reference.py", "benchmarks/iac.py", "benchmarks/iac_overlap.json",
    "benchmarks/fixed/small.py", "benchmarks/fixed/medium.py", "benchmarks/fixed/large.py",
    *(f"datasets/{name}.tsv" for name in iac.LOCAL),
]


def digest(data):
    return sha256(data).hexdigest()


def standalone(source, texts):
    """Run only locally compiled programs, with no site packages or project imports."""
    runner = "\nimport json,sys\nprint(json.dumps([predict(x) for x in json.load(sys.stdin)]))"
    output = subprocess.check_output([sys.executable, "-I", "-S", "-c", source + runner],
                                     input=json.dumps(texts), text=True)
    return json.loads(output)


def predict(rows, simple, batch, programs):
    texts = [r.text for r in rows]
    result = {name: [fn(x) for x in texts] for name, fn in simple.items()}
    plain = rules.rule(rules.deployed())
    if [plain(x) for x in texts] != result["tone"]:
        raise ValueError("The unmodified ablation engine disagrees with the shipped model")
    result.update({name: list(model.predict(texts)) for name, model in batch.items()})
    result.update({name: standalone(source, texts) for name, source in programs.items()})
    return result


def fit(groups, counts):
    train, dev = groups["train"], groups["dev"]
    labels = [r.label() for r in train]
    fixed = {**threeway.constant_models(labels), **threeway.fixed_models(), **rules.ablations()}
    models = classical.fit(train)
    dimensions = {k: len(v[0].vocabulary_) for k, v in models.items()}
    programs, paths = lexical.select(train, dev)
    numeric, controls, variants = hashed.select(train, dev)
    programs.update(numeric)
    models.update(controls)
    predictions = predict(dev, fixed, models, programs)
    selected = {}
    for name in programs:
        kind, suffix = name.split("-")
        choices = ([v for v in paths if v["budget"] == int(suffix)] if kind == "greedy"
                   else [v for v in variants if v["kind"] == suffix])
        selected[name] = max(choices, key=lambda v: (v["macro_f1"], -v["bytes"]))
    development = estimates.describe(dev, predictions)
    for name, choice in selected.items():
        if development["models"][name]["macro_f1"] != choice["macro_f1"]:
            raise ValueError(f"Standalone score mismatch for {name}")
    report = {
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "input_sha256": {p: digest((ROOT / p).read_bytes()) for p in INPUTS},
        "matrix_order": LABELS, "partition": counts,
        "train": {"labels": dict(Counter(labels)), "discussions": len({r.discussion for r in train})},
        "feature_counts": dimensions, "source_bytes": {**threeway.sizes(),
            **{k: len(v.encode()) for k, v in programs.items()}},
        "program_sha256": {k: digest(v.encode()) for k, v in programs.items()},
        "prediction_sha256": {k: digest(" ".join(v).encode()) for k, v in predictions.items()},
        "selected": selected, "dev": development,
        "trials": {"decision_lists": paths, "ridge": variants},
    }
    return report, (fixed, models, programs)


def check_freeze(report, frozen):
    frozen = {**frozen, "input_sha256": archived_inputs(frozen.get("input_sha256", {}))}
    for key in ("input_sha256", "partition", "selected", "program_sha256", "prediction_sha256"):
        if report[key] != frozen.get(key):
            raise ValueError(f"Development freeze mismatch in {key}. Test access cancelled.")


def run(directory, freeze=None, export=None):
    groups, counts = iac.load(directory)
    development, models = fit(groups, counts)
    if freeze is not None:
        data = freeze.read_bytes()
        check_freeze(development, json.loads(data))
    if export is not None:
        export.mkdir(parents=True, exist_ok=True)
        for name, source in models[2].items():
            (export / (name.replace("-", "_") + ".py")).write_bytes(source.encode())
    if freeze is None:
        return development
    groups, _ = iac.load(directory, include_test=True)
    rows = groups["test"]
    predictions = predict(rows, *models)
    return {"freeze_sha256": digest(data), "matrix_order": LABELS,
            **estimates.held_out(rows, predictions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Write aggregate JSON to a new file.")
    parser.add_argument("--freeze", type=Path, help="Explicitly score test after verifying this development file.")
    parser.add_argument("--export", type=Path, help="Export the five selected standalone programs.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    report = run(args.directory, args.freeze, args.export)
    with args.output.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    section = "primary" if args.freeze else "dev"
    print(section, report[section]["n"], "responses")
    for name, row in report[section]["models"].items():
        print(f"{name:20} macro-F1={row['macro_f1']:.4f} accuracy={row['accuracy']:.4f}")


if __name__ == "__main__":
    main()
