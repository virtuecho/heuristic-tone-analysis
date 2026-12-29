"""Rebuild the single-file runtime from trained data, without executing model text."""
import argparse
import base64
import json
from pathlib import Path
import zlib

from discovery.context import fit
from benchmarks import reference


def pack(polite, attack):
    _, phrases, blocks = fit()
    # Preserve the ordering of the hand-written rules and their matching weights.
    models = json.loads(json.dumps([polite, attack], sort_keys=True))
    data = [reference.WEIGHTS, reference.RULES, phrases, sorted(blocks), *models]
    raw = json.dumps(data, separators=(",", ":")).encode()
    payload = base64.b85encode(zlib.compress(raw, 9)).decode()
    lines = ''.join(f'    "{payload[i:i + 100]}"\n' for i in range(0, len(payload), 100))
    source = Path(reference.__file__).read_text(encoding="utf8")
    start = source.index("DATA = (\n") + len("DATA = (\n")
    end = source.index(")\n# End packed data", start)
    return source[:start] + lines + source[end:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("polite", type=Path)
    parser.add_argument("attack", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    polite = json.loads(args.polite.read_text(encoding="utf8"))
    attack = json.loads(args.attack.read_text(encoding="utf8"))
    source = pack(polite, attack)
    with args.output.open("x", encoding="utf8") as file:
        file.write(source)
    print(f"{len(source.encode())} bytes")
