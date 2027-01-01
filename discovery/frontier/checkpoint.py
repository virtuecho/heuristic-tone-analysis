"""Atomic, bounded local training state. Only JSON data crosses process restarts."""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

from discovery.frontier.schedule import REFIT_VERSION

NAME = "checkpoint.json"
FORMAT = 2


def checksum(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fresh(signature):
    return dict(version=FORMAT, signature=signature, rounds=0, evaluated=0, improvements=0,
                seconds=0.0, best=None, parents=[], recent=[], frontier={}, frontier_from_round=1)


def read(directory):
    path = Path(directory) / NAME
    if not path.exists():
        return None
    data = json.loads(path.read_bytes())
    if data.pop("checksum", None) != checksum(data):
        raise ValueError(f"Corrupt checkpoint. Preserving {path}")
    if data.get("version") not in (1, FORMAT):
        raise ValueError("Incompatible checkpoint format. Choose a new --run-dir.")
    return data


def _replace_checkpoint(tmp, path):
    # Windows readers can briefly prevent replacing an open checkpoint.
    for delay in (0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)
    os.replace(tmp, path)


def save(directory, state):
    path = Path(directory) / NAME
    payload = dict(state, saved_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    payload["checksum"] = checksum(payload)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=directory, delete=False,
                                         prefix=".tone-checkpoint-", suffix=".tmp") as stream:
            tmp = Path(stream.name)
            json.dump(payload, stream, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _replace_checkpoint(tmp, path)
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


@contextmanager
def exclusive(directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Could not lock {directory}. Another trainer may be running.") from exc
        # A hard kill can leave an uncommitted temporary file. The lock is now ours.
        for fragment in directory.glob(".tone-checkpoint-*.tmp"):
            if fragment.is_file():
                fragment.unlink()
        yield


def quality(candidate):
    return (-candidate["validation"]["macro_f1"], candidate["bytes"])


def track_method(state, mode, candidate):
    """Bounded, descriptive counters only. Search never consumes validation statistics."""
    state.setdefault("methods_from_round", state["rounds"])
    stats = state.setdefault("methods", {}).setdefault(mode, dict(rounds=0, feasible=0, total_f1=0.0))
    stats["rounds"] += 1
    if candidate is None:
        return
    stats["feasible"] += 1
    score = candidate["validation"]["macro_f1"]
    stats["total_f1"] += score
    if "best" not in stats or (-score, candidate["bytes"]) < (-stats["best"], stats["bytes"]):
        stats.update(best=score, bytes=candidate["bytes"], best_round=state["rounds"])


def select_parents(parents, parent, *, diverse=False):
    unique = {checksum(p): p for p in [*parents, parent]}
    ranked = sorted(unique.values(), key=lambda p: (-p["score"], p["bytes"]))
    if not diverse or len(ranked) <= 12:
        return ranked[:12]
    # Protect the top six. Give each new map and pooling mode one chance
    # before filling remaining seats in score order.
    def family(p):
        mapping = p["mapping"]
        return (p.get("axes"), mapping.get("kind"), mapping.get("presence"), mapping.get("width") == 65536,
                p.get("correction", {}).get("residual"))

    seen = set(map(family, ranked[:6]))
    chosen = set(range(6))
    for i, p in enumerate(ranked[6:], 6):
        if family(p) not in seen and len(chosen) < 12:
            seen.add(family(p))
            chosen.add(i)
    for i in range(6, len(ranked)):
        if len(chosen) == 12:
            break
        chosen.add(i)
    return [ranked[i] for i in sorted(chosen)]


def advance(state, report, candidate, seconds):
    """Validation chooses the stored winner but never feeds the search population."""
    if state["version"] == 1:
        # Old per-cap scores omit the wrapper. There is no source per cap from
        # which to recover full sizes, so keep those scores separately.
        state["legacy_kernel_frontier"] = state["frontier"]
        state["frontier"] = {}
        state["frontier_from_round"] = state["rounds"] + 1
        state["version"] = FORMAT
    state["rounds"] += 1
    state["seconds"] += seconds
    state["evaluated"] += report["evaluated"]
    if report.get("mode") == "floor-refit":
        state["refit_version"] = REFIT_VERSION
    if "mode" in report:
        track_method(state, report["mode"], candidate)
    for cap, score in report["ceilings"].items():
        state["frontier"][cap] = max(score, state["frontier"].get(cap, 0))
    entry = dict(round=state["rounds"], **report)
    improved = False
    if candidate is not None:
        recipe = candidate["recipe"]
        parent = dict(mapping=recipe["mapping"], alpha=recipe["alpha"],
                      score=candidate["search_macro_f1"], bytes=candidate["bytes"])
        if "axes" in recipe:
            parent.update({k: recipe[k] for k in ("axes", "gain", "balance", "power")})
            for key in ("state", "joint_rank"):
                if key in recipe:
                    parent[key] = recipe[key]
        else:
            parent["tree"] = recipe["tree"]
        if extra := recipe.get("correction"):
            parent["correction"] = {k: extra[k] for k in ("alpha", "residual")}
        state["parents"] = select_parents(state["parents"], parent, diverse=True)
        entry.update(validation=candidate["validation"]["macro_f1"], search=parent["score"],
                     bytes=parent["bytes"])
        if state["best"] is None or quality(candidate) < quality(state["best"]):
            state["best"] = candidate
            state["improvements"] += 1
            improved = True
    state["recent"] = [*state["recent"][-23:], entry]
    return improved
