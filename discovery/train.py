"""Continuous, resumable local search for the single tone predictor."""
import argparse
from hashlib import sha256
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from discovery.frontier import checkpoint

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".tone"
ENV = HOME / "env"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
DEFAULT_SEED = 20261230


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return number


def arguments(argv):
    parser = argparse.ArgumentParser(prog="python3 src/tone.py --train", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--setup", action="store_true", help="Install training packages and cache IAC, then exit.")
    mode.add_argument("--status", action="store_true", help="Read the last completed checkpoint and exit.")
    parser.add_argument("--rounds", type=positive, help="Run this many additional rounds. Default: continuous.")
    parser.add_argument("--minutes", type=float, help="Stop at a round boundary after this many minutes.")
    parser.add_argument("--data", type=Path, default=HOME / "data", help="IAC directory or three labeled TSVs.")
    parser.add_argument("--run-dir", type=Path, default=HOME / "run", help="Keep one independent run per folder.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("Use a positive, finite number of minutes.")
    if (args.setup or args.status) and (args.rounds or args.minutes):
        parser.error("Setup and status do not run training rounds.")
    return args


def setup(directory):
    from research.download import fetch, sources

    if not PYTHON.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / "research/requirements.txt")],
                   check=True)
    directory.mkdir(parents=True, exist_ok=True)
    for source in sources():
        fetch(directory, *source)
    print("Local setup complete. Start with python3 src/tone.py --train")


def inputs(directory):
    from benchmarks.evaluate import LABELS
    from benchmarks.iac import Response, load, text_key

    if (directory / "train.tsv").exists():
        groups = []
        seen = set()
        for split in ("train", "search", "dev"):
            rows = []
            path = directory / f"{split}.tsv"
            for i, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
                label, sep, text = line.partition("\t")
                key = text_key(text)
                if not sep or label not in LABELS or not key or key in seen:
                    raise ValueError(f"Invalid or duplicate example in {path} on line {i}")
                seen.add(key)
                rows.append(Response(split, str(i), text, 1 - LABELS.index(label), False))
            groups.append(rows)
    else:
        all_rows, _ = load(directory)
        fit, search = [], []
        for row in all_rows["train"]:
            code = sha256(("frontier-v1:" + row.discussion).encode()).hexdigest()
            (search if int(code[:8], 16) % 5 == 0 else fit).append(row)
        groups = [fit, search, all_rows["dev"]]
    if any({r.label() for r in rows} != set(LABELS) for rows in groups):
        raise ValueError("Each split needs examples of all three classes.")
    return groups


def signature(groups, seed):
    from discovery.frontier.engine import BUDGET

    inputs_hash = checkpoint.checksum([[(r.label(), r.text) for r in group] for group in groups])
    return dict(seed=seed, budget=BUDGET, data=inputs_hash, sizes=list(map(len, groups)))


def status(state, directory):
    if state is None:
        print(f"No completed rounds in {directory}")
        return
    message = f"rounds={state['rounds']} evaluated={state['evaluated']} improvements={state['improvements']}"
    best = state["best"]
    if best:
        message += (f" best_round={best['round']} validation_macro_f1={best['validation']['macro_f1']:.5f}"
                    f" bytes={best['bytes']}")
    print(message, flush=True)


def train(args):
    from discovery.frontier import engine

    directory = args.run_dir
    with checkpoint.exclusive(directory):
        groups = inputs(args.data)
        identity = signature(groups, args.seed)
        state = checkpoint.read(directory)
        if state is None:
            state = checkpoint.fresh(identity)
        elif state["signature"] != identity:
            raise ValueError("Training data, seed or budget changed. Use a new --run-dir.")
        if state["best"]:
            model = engine.rebuild(state["best"]["recipe"])
            if sha256(model.encode()).hexdigest() != state["best"]["sha256"]:
                raise ValueError("Saved model cannot be reproduced by this build. Use a new --run-dir.")
        started = time.monotonic()
        limit = state["rounds"] + args.rounds if args.rounds else None
        print(f"Local training. Checkpoint: {directory / checkpoint.NAME}", flush=True)
        print(f"Fit/search/validation: {identity['sizes']}. Ctrl+C stops without changing tone.py.", flush=True)
        status(state, directory)
        while limit is None or state["rounds"] < limit:
            tick = time.monotonic()
            if args.minutes and tick - started >= args.minutes * 60:
                break
            report, candidate = engine.generation(state["rounds"], args.seed, state["parents"], *groups)
            improved = checkpoint.advance(state, report, candidate, time.monotonic() - tick)
            checkpoint.save(directory, state)
            if improved or state["rounds"] % 20 == 0 or state["rounds"] == 1:
                status(state, directory)
        print("Stopped at a round boundary. The public predictor is unchanged.")
        status(state, directory)


def run(argv=None):
    argv = sys.argv[2:] if argv is None else argv
    args = arguments(argv)
    try:
        if args.status:
            status(checkpoint.read(args.run_dir), args.run_dir)
            return
        if args.setup:
            setup(args.data)
            return
        if PYTHON.is_file() and Path(sys.prefix).resolve() != ENV.resolve():
            os.execv(str(PYTHON), [str(PYTHON), str(ROOT / "src/tone.py"), "--train", *argv])
        if not args.data.is_dir() or any(importlib.util.find_spec(m) is None for m in ("numpy", "scipy", "sklearn")):
            raise ValueError("Setup required. Run python3 src/tone.py --train --setup")
        for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        print("Loading local training packages and data...", flush=True)
        train(args)
    except KeyboardInterrupt:
        print("\nStopped. Resume from the last completed round with the same command.")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Training stopped: {exc}") from exc
