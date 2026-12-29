"""Prepare the official Unhealthy Comments Corpus test file without emitting comments."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

from benchmarks import iac
from research.download import fetch

REVISION = "55934d0079073095af8b69807d235e40c8aceff4"
FILE = "ucc-test.csv"
CHECKSUM = "e657c55978bd67290c1867b04dc64a0ee8c868073979953656349d54cacb1758"
URL = f"https://raw.githubusercontent.com/conversationai/unhealthy-conversations/{REVISION}/corpus/test.csv"
OVERLAP = Path(__file__).with_name("ucc_overlap.json")


@dataclass(frozen=True)
class Comment:
    text: str
    hostile: bool
    sarcastic: bool
    confidence: float


def read(directory):
    path = Path(directory) / FILE
    if sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("UCC checksum mismatch")
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = {row["_unit_id"] for row in rows}
    if "" in ids or len(ids) != len(rows):
        raise ValueError("UCC unit identifiers must be distinct and nonempty")
    return rows


def recompute(directory):
    texts = {row["_unit_id"]: row["comment"] for row in read(directory)}
    responses = iac.table(directory, "qr_meta.csv", "response")
    previous = chain(iac.old_keys(directory), map(iac.text_key, responses.values()))
    return iac.overlap_digests(texts, previous)


def screen(rows, digests):
    texts = {row["_unit_id"]: row["comment"] for row in rows}
    overlap = iac.cached_keys(texts, digests)
    seen = set()
    usable = []
    counts = Counter(total=len(rows), empty=0, overlap=0, duplicate=0)
    for row in rows:
        text = row["comment"]
        key = iac.text_key(text)
        if not key:
            counts["empty"] += 1
        elif key in overlap:
            counts["overlap"] += 1
        elif key in seen:
            counts["duplicate"] += 1
        else:
            seen.add(key)
            conf = float(row["hostile:confidence"])
            if not 0 <= conf <= 1 or any(row[k] not in ("0", "1") for k in ("sarcastic", "hostile")):
                raise ValueError("Invalid UCC annotation")
            usable.append(Comment(text, row["hostile"] == "1", row["sarcastic"] == "1", conf))
    return usable, dict(counts, used=len(usable))


def load(directory):
    return screen(read(directory), json.loads(OVERLAP.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-overlap", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    fetch(args.directory, FILE, CHECKSUM, URL)
    if args.verify_overlap and recompute(args.directory) != json.loads(OVERLAP.read_bytes()):
        parser.error("Recomputed overlap differs from the pinned intersection")
    print(load(args.directory)[1])
