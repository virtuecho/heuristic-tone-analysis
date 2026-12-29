"""Prepare the pinned FourForums response-only evaluation. Never emit forum text."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from unicodedata import normalize

from benchmarks import attacks, politeness
from benchmarks.evaluate import read_data


REVISION = "95e3d0dc188220935016320ef3da5936a6508a2a"
FILES = {
    "qr_meta.csv": "74a2c78c5fc6b9db05db03fb6fe3f6be1d28f1096f9fc0c87fb25830d5d4ba91",
    "qr_averages.csv": "2a9b82a5a60b81db01f75efa82131c6d2daa0ffb7deb3f46ef918f3ee3c39c1c",
    "qr_resample.csv": "86d22489041f24f53954787bbc32113bdd83f17afcc8ad09186736fee7ba01c2",
}
OVERLAP = Path(__file__).with_name("iac_overlap.json")
LOCAL = ("train", "dev", "test", "challenge", "context_train", "context_test")


def text_key(text):
    return " ".join(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def split(discussion):
    prefix = sha256(("iac-v1:" + discussion).encode()).hexdigest()[:8]
    bucket = int(prefix, 16) % 10
    return "train" if bucket < 6 else "dev" if bucket < 8 else "test"


@dataclass(frozen=True)
class Response:
    discussion: str
    key: str
    text: str
    rating: float
    resampled: bool

    def label(self, threshold=1):
        if threshold <= 0:
            raise ValueError("Use a positive symmetric threshold")
        if self.rating >= threshold:
            return "friendly"
        if self.rating <= -threshold:
            return "hostile"
        return "neutral"


def table(directory, filename, column):
    path = Path(directory) / filename
    if sha256(path.read_bytes()).hexdigest() != FILES[filename]:
        raise ValueError(f"Unexpected IAC file version: {path}")
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            identity = row["discussion_id"], row["key"]
            if identity in rows or not all(identity):
                raise ValueError(f"Missing or duplicate identity in {filename}")
            rows[identity] = row[column]
    return rows


def old_keys(directory):
    for name in LOCAL:
        for _, text in read_data(name):
            yield text_key(text)
    for source in politeness.ARCHIVES:
        for text, _ in politeness.read_archive(directory, source):
            yield text_key(text)
    for _, text, *_ in attacks.records(directory, "attack_annotated_comments.tsv"):
        text = text.replace("NEWLINE_TOKEN", "\n").replace("TAB_TOKEN", "\t").replace("`", '"')
        yield text_key(text)


def partition(texts, ratings, flags, previous, include_test=False):
    if not texts.keys() == ratings.keys() == flags.keys():
        raise ValueError("IAC tables have different keys")
    # Intersect against our candidate responses; do not retain the older corpora.
    candidates = {text_key(t) for t in texts.values()}
    overlaps = {k for k in previous if k and k in candidates}
    seen = set()
    groups = {"train": [], "dev": []}
    if include_test:
        groups["test"] = []
    counts = Counter(total=len(texts))
    for identity in sorted(texts):
        discussion, key = identity
        raw = ratings[identity].strip()
        if not raw:
            counts["missing_rating"] += 1
            continue
        value = float(raw)
        if not math.isfinite(value) or not -5 <= value <= 5:
            raise ValueError("Invalid nicenasty mean")
        if flags[identity] not in ("True", "False"):
            raise ValueError("Unexpected resampling flag")
        text = texts[identity]
        normalized = text_key(text)
        if not normalized:
            counts["empty"] += 1
        elif normalized in overlaps:
            counts["overlap"] += 1
        elif normalized in seen:
            counts["duplicate"] += 1
        else:
            seen.add(normalized)
            name = split(discussion)
            counts[name] += 1
            if name in groups:
                groups[name].append(Response(discussion, key, text, value, flags[identity] == "True"))
    return groups, dict(counts)


def overlap_digests(texts, previous):
    candidates = {text_key(t) for t in texts.values()}
    matches = {k for k in previous if k and k in candidates}
    return sorted(sha256(k.encode()).hexdigest() for k in matches)


def cached_keys(texts, digests):
    keys = {text_key(t) for t in texts.values()}
    matches = {k for k in keys if k and sha256(k.encode()).hexdigest() in digests}
    if len(matches) != len(digests):
        raise ValueError("Overlap manifest contains duplicates or unknown keys")
    return matches


def load(directory, include_test=False, verify_overlap=False):
    texts = table(directory, "qr_meta.csv", "response")
    digests = json.loads(OVERLAP.read_text(encoding="utf-8"))
    if verify_overlap and overlap_digests(texts, old_keys(directory)) != digests:
        raise ValueError("Recomputed overlap manifest differs from the stored digests")
    return partition(
        texts,
        table(directory, "qr_averages.csv", "nicenasty"),
        table(directory, "qr_resample.csv", "resampled"),
        cached_keys(texts, digests),
        include_test,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-overlap", action="store_true", help="Recheck all old corpora.")
    args = parser.parse_args()
    rows, counts = load(args.directory, verify_overlap=args.verify_overlap)
    print(json.dumps(counts, sort_keys=True))
    for name, group in rows.items():
        print(name, len({r.discussion for r in group}), "discussions", dict(Counter(r.label() for r in group)))
