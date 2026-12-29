"""Prepare local blind annotation sheets and score complete, independent responses."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

from benchmarks import contrasts, iac, ucc
from benchmarks.evaluate import LABELS
from benchmarks.threeway import confusion, summary
from research.download import fetch
from research.role_pairs import TEMPLATES, pairs

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "civil.json"
REVISION = "f2970eb3a55777454c94069077cc8d9b5866312d"
SOURCE = f"https://huggingface.co/datasets/google/civil_comments/resolve/{REVISION}/data/validation-00000-of-00001.parquet"
CHECKSUM = "2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03"
READERS = ("A", "B", "C")
SIZE = 150


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def candidates(directory):
    import duckdb

    directory.mkdir(exist_ok=True, parents=True)
    fetch(directory, "civil.parquet", CHECKSUM, SOURCE)
    corpus = duckdb.read_parquet(str(directory / "civil.parquet")).project("text")
    texts = {}
    for (text,) in corpus.fetchall():
        if not re.search(r"\b(you|your)\b", text, flags=re.I):
            continue
        if re.search(r"@|https?://|www\.|\d{5}|[\x00-\x1f]", text, flags=re.I):
            continue
        key = iac.text_key(text)
        if 5 <= len(key.split()) <= 40:
            texts[key] = min(text, texts.get(key, text))
    return texts


def previous(directory):
    yield from iac.old_keys(directory)
    for text in iac.table(directory, "qr_meta.csv", "response").values():
        yield iac.text_key(text)
    for row in ucc.read(directory):
        yield iac.text_key(row["comment"])
    for row in contrasts.read_cases():
        yield from (iac.text_key(row[k]) for k in ("left", "right"))
    for split in TEMPLATES:
        for _, a, b in pairs(split):
            yield iac.text_key(a[0])
            yield iac.text_key(b[0])


def select(texts, overlap, size=SIZE):
    skip = iac.cached_keys(texts, overlap)
    ordered = sorted(texts.keys() - skip, key=lambda k: digest("civil-tone-1:" + k))
    items = {digest(k)[:16]: texts[k] for k in ordered[:size]}
    if len(items) != size:
        raise ValueError("Insufficient distinct items")
    batch = digest(json.dumps(items, sort_keys=True))
    return items, dict(source=CHECKSUM, eligible=len(texts), overlap=overlap, size=size, batch=batch)


def sheets(items, batch, destination):
    template = (HERE / "reader.html").read_text(encoding="utf-8")
    destination.mkdir(parents=True, exist_ok=False)
    for reader in READERS:
        ordered = sorted(items.items(), key=lambda pair: digest(reader + pair[0]))
        payload = json.dumps(dict(reader=reader, batch=batch, rows=ordered)).replace("<", "\\u003c")
        page = template.replace("/*BATCH*/null", payload)
        (destination / f"reader-{reader}.html").write_text(page, encoding="utf-8")


def unique(entries):
    if len(dict(entries)) != len(entries):
        raise ValueError("Duplicate fields or response identifiers")
    return dict(entries)


def consensus(ids, batch, files):
    readers, votes = set(), {key: [] for key in ids}
    for path in files:
        answer = json.loads(path.read_bytes(), object_pairs_hook=unique)
        reader, labels = answer["reader"], answer["labels"]
        if reader not in READERS or reader in readers or answer["batch"] != batch:
            raise ValueError("Wrong batch or repeated reader")
        if set(labels) != set(ids) or any(label not in (*LABELS, "unclear") for label in labels.values()):
            raise ValueError("Every item must have one valid response")
        readers.add(reader)
        for key, label in labels.items():
            votes[key].append(label)
    if readers != set(READERS):
        raise ValueError("Three completed reader sheets are required")
    gold, unanimous = {}, {}
    agreeing = 0
    for key, answers in votes.items():
        agreeing += sum(a == b for a, b in combinations(answers, 2))
        label, count = Counter(answers).most_common(1)[0]
        if label != "unclear" and count >= 2:
            gold[key] = label
            if count == 3:
                unanimous[key] = label
    return gold, unanimous, agreeing / (3 * len(votes))


def evaluate(items, batch, files):
    gold, unanimous, agreement = consensus(items.keys(), batch, files)
    if not gold:
        raise ValueError("No responses with a two-reader substantive majority")
    result = dict(batch=batch, size=len(items), excluded=len(items) - len(gold),
                  pair_agreement_including_unclear=agreement, matrix_order=LABELS)
    for name, labels in (("majority", gold), ("unanimous", unanimous)):
        scores = {}
        if labels:
            for key, fn in contrasts.models().items():
                scores[key] = summary(confusion(list(labels.values()), [fn(items[i]) for i in labels]))
        result[name] = dict(n=len(labels), labels=dict(Counter(labels.values())), models=scores)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-overlap", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path, help="New local folder for the three offline forms.")
    group.add_argument("--score", type=Path, nargs=3, help="Three completed response JSON files.")
    options = parser.parse_args()
    expected = json.loads(MANIFEST.read_bytes())
    pool = candidates(options.directory)
    skipped = (iac.overlap_digests(pool, previous(options.directory))
               if options.verify_overlap else expected["overlap"])
    items, manifest = select(pool, skipped)
    if manifest != expected:
        parser.error("The sample does not match the committed manifest")
    if options.prepare:
        sheets(items, manifest["batch"], options.prepare)
        print("Prepared", len(items), "items per reader. No labels or predictions generated.")
    else:
        result = evaluate(items, manifest["batch"], options.score)
        print(json.dumps(result, indent=2, sort_keys=True))
