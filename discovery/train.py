"""Continuous, resumable local search for the single tone predictor."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
from itertools import cycle
import math
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from discovery.frontier import checkpoint, schedule

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".tone"
ENV = HOME / "env"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
DEFAULT_SEED = 20261230


def available_cpus():
    count = getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            count = min(count, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, count)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return number


def arguments(argv):
    parser = argparse.ArgumentParser(prog=f"{'py' if os.name == 'nt' else 'python3'} src/tone.py --train",
                                     description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--setup", action="store_true", help="Install training packages and cache IAC, then exit.")
    mode.add_argument("--status", action="store_true", help="Read the last completed checkpoint and exit.")
    mode.add_argument("--review", action="store_true", help="Verify the saved winner against src/tone.py on validation data.")
    parser.add_argument("--rounds", type=positive, help="Run this many additional rounds. Default: continuous.")
    parser.add_argument("--minutes", type=float, help="Stop at a round boundary after this many minutes.")
    parser.add_argument("--workers", type=positive, default=available_cpus(),
                        help="Search processes (default: all available CPUs, %(default)s here). Use 1 for serial training.")
    parser.add_argument("--data", type=Path, default=HOME / "data", help="IAC directory or three labeled TSVs.")
    parser.add_argument("--run-dir", type=Path, default=HOME / "run", help="Keep one independent run per folder.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("Use a positive, finite number of minutes.")
    if (args.setup or args.status or args.review) and (args.rounds or args.minutes):
        parser.error("Setup, status and review do not run training rounds.")
    return args


def setup(directory):
    from research.download import fetch, sources

    if sys.version_info < (3, 12) and not PYTHON.is_file():
        command = "py -3.13" if os.name == "nt" else "python3.13"
        raise ValueError(f"Training needs Python 3.12 or later. Run {command} src/tone.py --train --setup")
    if not PYTHON.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / "research/requirements.txt")],
                   check=True)
    directory.mkdir(parents=True, exist_ok=True)
    for source in sources():
        fetch(directory, *source)
    command = f'& "{PYTHON}"' if os.name == "nt" else "python3"
    print(f"Local setup complete. Start with {command} src/tone.py --train")


def fold_id(discussion):
    prefix = sha256(("frontier-v1:" + discussion).encode()).hexdigest()[:8]
    return int(prefix, 16) % 5


def inputs(directory):
    from benchmarks.evaluate import LABELS
    from benchmarks.iac import Response, load, text_key

    if (directory / "train.tsv").exists():
        groups = []
        seen = set()
        for split in ("train", "search", "dev"):
            rows = []
            path = directory / f"{split}.tsv"
            for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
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
            (search if fold_id(row.discussion) == 0 else fit).append(row)
        groups = [fit, search, all_rows["dev"]]
    if any({r.label() for r in rows} != set(LABELS) for rows in groups):
        raise ValueError("Each split needs examples of all three classes.")
    return groups


def signature(groups, seed):
    from discovery.frontier.engine import BUDGET

    inputs_hash = checkpoint.checksum([[(r.label(), r.text) for r in group] for group in groups])
    return dict(seed=seed, budget=BUDGET, data=inputs_hash, sizes=list(map(len, groups)))


def status(state, directory, *, details=False):
    if state is None:
        print(f"No completed rounds in {directory}")
        return
    message = f"rounds={state['rounds']} evaluated={state['evaluated']} improvements={state['improvements']}"
    best = state["best"]
    if best:
        message += (f" best_round={best['round']} validation_macro_f1={best['validation']['macro_f1']:.5f}"
                    f" bytes={best['bytes']} rounds_since_best={state['rounds'] - best['round']}")
    print(message, flush=True)
    if not details:
        return
    refit = schedule.refit_index(state)
    if refit is not None:
        print(f"floor_refit_round={refit + 1} rounds_until_refit={refit + 1 - state['rounds']}")
    if best:
        release = ROOT / "src" / "tone.py"
        matches = sha256(release.read_bytes()).hexdigest() == best["sha256"]
        recipe = best["recipe"]
        mapping = recipe["mapping"]
        mode = mapping["kind"]
        if "axes" in recipe:
            mode += "+" + recipe["axes"]
            if mapping["presence"]:
                mode += "+once"
            if "state" in recipe:
                mode += "+" + recipe["state"]
            print(f"output_axes={len(recipe['book'])} codes={len(recipe['codes'])} "
                  f"shift={recipe['cuts'][0]} neutral_cut={recipe['cuts'][1]} "
                  f"rank={'both' if recipe.get('joint_rank') else 'direction'}")
        elif extra := recipe.get("correction"):
            mode += "+residual" if extra["residual"] else "+independent"
            if "rate" in extra:
                mode += "+length"
        elif recipe.get("codec") == "indexed":
            mode += "+indexed"
        if spec := recipe.get("style"):
            if "minimum" in spec:
                print(f"minimum_denominator={spec['minimum']}")
            extra = spec.get("evidence", {})
            mode += "+separate" if extra else "+" + spec["mode"]
            if extra:
                print(f"evidence_inputs={','.join(extra['features'])}")
            levels = set(extra.get("values", [v for _, v in spec["points"]]))
            print(f"state_inputs={','.join(spec['features'])} states={len(spec['points'])} "
                  f"direction_levels={len(set(d for d, e in spec['points']))} "
                  f"evidence_levels={len(levels)}")
        print(f"best_map={mode} width={mapping['width']} matches_src_tone_py={str(matches).lower()}")
        matrix = best["validation"]["matrix"]
        correct = sum(row[i] for i, row in enumerate(matrix))
        total = sum(map(sum, matrix))
        if total:
            print(f"validation_accuracy={correct / total:.5f} validation_correct={correct}/{total}")
        print(f"validation_hostile_found={matrix[2][2]}/{sum(matrix[2])} "
              f"false_alarms={matrix[0][2] + matrix[1][2]}")
    if state.get("methods"):
        print(f"Validation by method since round {state['methods_from_round']}:")
        for name, stats in sorted(state["methods"].items()):
            count = stats["feasible"]
            line = f"  {name} feasible={count}/{stats['rounds']}"
            if count:
                line += (f" mean_macro_f1={stats['total_f1'] / count:.5f} best_macro_f1={stats['best']:.5f}"
                         f" best_round={stats['best_round']} bytes={stats['bytes']}")
            print(line)


def compare_predictions(name, rows, published, saved, *, reference="src/tone.py"):
    """Report aggregate changes only. Custom TSVs provide no discussion groups."""
    from research.estimates import describe

    same = published == saved
    outputs = {"both": saved} if same else {"tone": published, "saved": saved}
    result = describe(rows, outputs, intervals=not same)
    if same:
        print(f"{name} n={len(rows)} changed=0")
    else:
        after = result["models"]["saved"]
        changes = after["changes_vs_tone"]
        wrong = changes["changed"] - changes["fixed"] - changes["lost"]
        print(f"{name} n={len(rows)} changed={changes['changed']} fixed={changes['fixed']} "
              f"lost={changes['lost']} changed_but_wrong={wrong}")
    for model, metrics in result["models"].items():
        label = {"tone": reference, "saved": "checkpoint", "both": "both"}[model]
        matrix = metrics["matrix"]
        correct = sum(row[i] for i, row in enumerate(matrix))
        print(f"  {label} macro_f1={metrics['macro_f1']:.6f} accuracy={metrics['accuracy']:.2%} "
              f"correct={correct}/{len(rows)} hostile_found={matrix[2][2]}/{sum(matrix[2])} "
              f"false_alarms={matrix[0][2] + matrix[1][2]}")
    if not same and result["discussions"] > 1:
        lo, hi = after["delta_ci95"]
        print(f"  delta_macro_f1={after['delta_vs_tone']:+.6f} paired_ci95=[{lo:+.6f},{hi:+.6f}] "
              f"discussions={result['discussions']}")


def compare_scores(published, saved):
    if published is None or saved is None:
        print(f"scores_api published={str(published is not None).lower()} checkpoint={str(saved is not None).lower()}")
        return
    direction = width = both = 0
    for (old_d, old_w), (new_d, new_w) in zip(published, saved, strict=True):
        direction += old_d != new_d
        width += old_w != new_w
        both += old_d != new_d and old_w != new_w
    print(f"scores n={len(saved)} direction_changed={direction} half_width_changed={width} both_changed={both}")


def score_errors(rows, pairs):
    """Describe saved scores on the observed rows. No fitted lookup table leaves this function."""
    groups = defaultdict(Counter)
    wrong_direction = inside = outside = 0
    for row, (direction, width) in zip(rows, pairs, strict=True):
        label = row.label()
        groups[direction, width][label] += 1
        if label == "neutral":
            outside += abs(direction) > width
        elif direction == 0 or (direction > 0) != (label == "friendly"):
            wrong_direction += 1
        else:
            inside += abs(direction) <= width
    # Within identical score pairs, any deterministic mapping must give
    # every reply the same label. Even an in-sample majority loses the rest.
    minimum = len(rows) - sum(max(counts.values()) for counts in groups.values())
    print(f"checkpoint_errors wrong_direction={wrong_direction} nonneutral_inside={inside} neutral_outside={outside}")
    print(f"checkpoint_pairs distinct={len(groups)} conflicting={sum(len(c) > 1 for c in groups.values())} "
          f"min_errors_from_pairs_alone={minimum}/{len(rows)}")


def review_width(recipe, search_rows, rows, saved, pairs):
    """Compare the saved policy with its best constant width on the search split."""
    from discovery.frontier import band, engine

    _, search_pairs = engine.predict_source(engine.rebuild(recipe), [r.text for r in search_rows],
                                            with_scores=True)
    width = band.calibrate((d for d, _ in search_pairs), (r.label() for r in search_rows))
    baseline = [band.predict(d, width) for d, _ in pairs]
    print(f"fixed_half_width={width} calibrated_on_search={len(search_rows)} directions_held_fixed=true")
    compare_predictions("width_ablation", rows, baseline, saved, reference="fixed_width")


def review(args):
    """Read one atomic snapshot without taking the writer lock or advancing the run."""
    from discovery.frontier import engine

    state = checkpoint.read(args.run_dir)
    if not state or not state["best"]:
        status(state, args.run_dir)
        print("No saved winner to review.")
        return
    groups = inputs(args.data)
    if state["signature"] != signature(groups, args.seed):
        raise ValueError("Training data, seed or budget changed. Check --data, --seed and --run-dir.")
    rows = groups[2]
    best = state["best"]
    saved, saved_scores = engine.verify_winner(best, rows)
    source = (ROOT / "src/tone.py").read_bytes()
    matches = sha256(source).hexdigest() == best["sha256"]
    if matches:
        published, published_scores = saved, saved_scores
    else:
        published, published_scores = engine.predict_source(source.decode("utf8"), [r.text for r in rows],
                                                           with_scores=True)
    status(state, args.run_dir)
    print(f"verified=true matches_src_tone_py={str(matches).lower()} published_bytes={len(source)}")
    compare_scores(published_scores, saved_scores)
    print("Reused validation data. Intervals omit model selection uncertainty.")
    compare_predictions("validation", rows, published, saved)
    if saved_scores is not None:
        score_errors(rows, saved_scores)
        review_width(best["recipe"], groups[1], rows, saved, saved_scores)
    for short, name in ((True, "short"), (False, "longer")):
        indices = [i for i, r in enumerate(rows) if (len(r.text.split()) <= 10) == short]
        if 0 < len(indices) < len(rows):
            compare_predictions(name, [rows[i] for i in indices], [published[i] for i in indices],
                                [saved[i] for i in indices])


def start_worker(groups):
    # Send the data once per process. Only the coordinator handles Ctrl+C and writes files.
    global _groups
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _groups = groups


def worker_round(index, seed, parents, refit):
    from discovery.frontier.engine import generation
    return generation(index, seed, parents, *_groups, refit=refit)


def submit_round(pool, index, seed, parents, refit):
    # Spawned workers must not receive Ctrl+C while still unpickling their inputs.
    # On POSIX the child inherits this mask. The coordinator restores its own
    # mask immediately after submit, so an interrupt during launch is delivered.
    if not hasattr(signal, "pthread_sigmask"):
        return pool.submit(worker_round, index, seed, parents, refit)
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        return pool.submit(worker_round, index, seed, parents, refit)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def worker_slots(stack, workers, groups):
    # ProcessPoolExecutor on Windows accepts at most 61 processes per pool.
    slots = []
    while workers:
        size = min(61, workers) if sys.platform == "win32" else workers
        pool = ProcessPoolExecutor(size, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=start_worker, initargs=(groups,))
        stack.callback(pool.shutdown, cancel_futures=True)
        slots.extend([pool] * size)
        workers -= size
    return cycle(slots)


def search(args, groups, state):
    from discovery.frontier import engine

    workers = min(args.workers, args.rounds or args.workers)
    limit = state["rounds"] + args.rounds if args.rounds else None
    started = time.monotonic()
    print(f"Search workers: {workers}. Ctrl+C stops without changing tone.py.", flush=True)
    pending = {}
    window = 2 * workers if state["parents"] else workers
    # Replay once, at the first scheduled style slot after an upgrade. Only
    # the existence of a completed round matters, never its validation score.
    refit_at = schedule.refit_index(state)
    with ExitStack() as stack:
        slots = worker_slots(stack, workers, groups) if workers > 1 else None
        while limit is None or state["rounds"] < limit:
            tick = time.monotonic()
            if args.minutes and tick - started >= args.minutes * 60:
                break
            index, parents = state["rounds"], state["parents"]
            if slots is None:
                report, candidate = engine.generation(index, args.seed, parents, *groups, refit=index == refit_at)
            else:
                count = window if limit is None else min(window, limit - index)
                for step in range(index, index + count):
                    if step not in pending:
                        pool = schedule.round_plan(step, parents)[2]
                        future = submit_round(next(slots), step, args.seed, pool, step == refit_at)
                        pending[step] = pool, future
                _, ready = pending.pop(index)
                report, candidate = ready.result()
            improved = checkpoint.advance(state, report, candidate, time.monotonic() - tick)
            if improved:
                engine.verify_winner(candidate, groups[2], search=groups[1])
            checkpoint.save(args.run_dir, state)
            if improved or state["rounds"] % 20 == 0 or state["rounds"] == 1:
                status(state, args.run_dir)
            # Retain work only when the entire ordered input population for
            # that round is identical to what a serial run would now use.
            if parents != state["parents"]:
                for step, (prior, future) in list(pending.items()):
                    if prior != schedule.round_plan(step, state["parents"])[2]:
                        future.cancel()
                        del pending[step]
                window = 1
            else:
                # Keep faster workers busy when an earlier, slower round blocks saving.
                window = min(4 * workers, 2 * window)


def train(args):
    from discovery.frontier import engine

    directory = args.run_dir
    with checkpoint.exclusive(directory):
        groups = inputs(args.data)
        identity = signature(groups, args.seed)
        if not (args.data / "train.tsv").exists():
            # The pinned IAC file is verified by digest. Keep the same run
            # signature and never attach extra labels to search or validation.
            from discovery.frontier.axes import annotate
            groups[0] = annotate(groups[0], args.data)
        state = checkpoint.read(directory)
        if state is None:
            state = checkpoint.fresh(identity)
        elif state["signature"] != identity:
            raise ValueError("Training data, seed or budget changed. Use a new --run-dir.")
        if state["best"]:
            best = state["best"]
            best["recipe"] = engine.portable_recipe(best["recipe"])
            model = engine.rebuild(best["recipe"])
            if sha256(model.encode()).hexdigest() != state["best"]["sha256"]:
                raise ValueError("Saved model cannot be reproduced by this build. Use a new --run-dir.")
        print(f"Local training. Checkpoint: {directory / checkpoint.NAME}", flush=True)
        print(f"Fit/search/validation: {identity['sizes']}.", flush=True)
        status(state, directory)
        search(args, groups, state)
        print("Stopped at a round boundary. The public predictor is unchanged.")
        status(state, directory)


def run(argv=None):
    argv = sys.argv[2:] if argv is None else argv
    args = arguments(argv)
    try:
        if args.status:
            status(checkpoint.read(args.run_dir), args.run_dir, details=True)
            return
        if args.setup:
            setup(args.data)
            return
        if PYTHON.is_file() and Path(sys.prefix).resolve() != ENV.resolve():
            cmd = [str(PYTHON), str(ROOT / "src/tone.py"), "--train", *argv]
            if os.name == "nt":
                # CreateProcess needs quoted paths. Keep the console attached to the child.
                child = subprocess.Popen(cmd)
                try:
                    raise SystemExit(child.wait())
                except KeyboardInterrupt:
                    # The console sends Ctrl+C to both processes. Let the writer shut down.
                    raise SystemExit(child.wait())
            os.execv(str(PYTHON), cmd)
        if not args.data.is_dir() or any(importlib.util.find_spec(m) is None for m in ("numpy", "scipy", "sklearn")):
            raise ValueError("Setup required. Run the training command with --setup first.")
        for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        print("Loading local training packages and data...", flush=True)
        if args.review:
            return review(args)
        train(args)
    except KeyboardInterrupt:
        print("\nStopped. Resume from the last completed round with the same command.")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Training stopped: {exc}") from exc
