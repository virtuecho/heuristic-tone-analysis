"""Fit and export a small positional score for a controlled two-person task."""
import argparse
import base64
from collections import Counter
from pathlib import Path
import zlib

from benchmarks.evaluate import LABELS
from benchmarks.fixed import directional
from research.role_pairs import baseline, pairs, tokens

RADIUS = 4
OFFSETS = tuple(range(-RADIUS, 0)) + tuple(range(1, RADIUS + 1))


def fit(examples, smooth):
    """Penalize coefficient size and, optionally, changes at adjacent offsets."""
    import numpy as np

    # Only words which vary in these training templates are informative.
    # Keep structural words too. Their learned scores may round to zero.
    vocab = sorted({word for words, _ in examples for word in words if word != "you"})
    cols = {(word, shift): i * len(OFFSETS) + j
            for i, word in enumerate(vocab) for j, shift in enumerate(OFFSETS)}
    x = np.zeros((len(examples), len(cols)))
    y = np.empty(len(examples))
    for n, (words, label) in enumerate(examples):
        anchor = words.index("you")
        for j, word in enumerate(words):
            column = cols.get((word, j - anchor))
            if column is not None:
                x[n, column] += 1
        y[n] = 1 - LABELS.index(label)
    penalty = np.eye(len(cols))
    for word in vocab:
        for offset in OFFSETS:
            if offset + 1 in OFFSETS:
                a, b = cols[word, offset], cols[word, offset + 1]
                penalty[a, a] += smooth
                penalty[b, b] += smooth
                penalty[a, b] -= smooth
                penalty[b, a] -= smooth
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ y).reshape(len(vocab), len(OFFSETS))
    quantized = np.rint(weights * 4).clip(-4, 4).astype(int)
    return {word: row.tolist() for word, row in zip(vocab, quantized) if row.any()}


def render(weights):
    records = []
    for word, row in sorted(weights.items()):
        if len(row) != 8 or not all(isinstance(w, int) and -4 <= w <= 4 for w in row):
            raise ValueError("Expected eight integer position weights per word")
        # An unused middle digit makes the index relative to the anchor.
        digits = "".join(str(w + 4) for w in row[:4] + [0] + row[4:])
        records.append(word + ":" + digits)
    data = base64.b85encode(zlib.compress(" ".join(records).encode(), 9)).decode()
    return (
        "import base64,re,zlib\n"
        f"W=dict(x.split(':') for x in zlib.decompress(base64.b85decode('{data}')).decode().split())\n"
        "def predict(t):\n"
        " a=re.findall('[a-z]+',t.lower())\n"
        " s=sum(int(W[a[j]][j-i+4])-4 for i,w in enumerate(a) if w=='you' "
        "for j in range(max(i-4,0),min(i+5,len(a))) if a[j] in W)\n"
        " return 'friendly' if s>1 else 'hostile' if s<-1 else 'neutral'\n"
    )


def programs():
    examples = [(tokens(x), label) for _, left, right in pairs("train") for x, label in (left, right)]
    return {key: render(fit(examples, smooth)) for key, smooth in (("offset", 0), ("smooth", 4))}


def evaluate(fn, split):
    correct = Counter()
    for family, left, right in pairs(split):
        passed = fn(left[0]) == left[1] and fn(right[0]) == right[1]
        correct[family] += int(passed)
    return correct


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write the two compiled research controls.")
    parser.add_argument("--iac", type=Path, help="Report descriptive coverage on IAC training replies only.")
    args = parser.parse_args()
    models = {"same-bag": baseline, "nearest": lambda text: baseline(text, nearest=True)}
    models["directional"] = directional.predict
    sizes = {"directional": Path(directional.__file__).stat().st_size}
    for name, source in programs().items():
        sizes[name] = len(source.encode())
        if sizes[name] > 997:
            raise ValueError("Position model exceeds the whole-file ceiling")
        namespace = {}
        exec(source, namespace)
        models[name] = namespace["predict"]
        if args.export:
            args.export.mkdir(parents=True, exist_ok=True)
            (args.export / (name + ".py")).write_bytes(source.encode())
    print("Correct pairs out of 450. Each grammatical family has 150 pairs.")
    for split in ("train", "same-offset", "shifted"):
        for name, fn in models.items():
            scores = evaluate(fn, split)
            print(f"{split:<14} {name:<10} {sizes.get(name, '-'):>4} B  {sum(scores.values()):>3} {dict(scores)}")

    if args.iac:
        from benchmarks import iac
        from benchmarks.threeway import confusion, summary
        from benchmarks.legacy import tone

        rows = iac.load(args.iac)[0]["train"]
        truth = [r.label() for r in rows]
        print("IAC training replies only. Descriptive coverage, no model selection.")
        for name, fn in (("tone", tone.predict), ("directional", directional.predict),
                         ("smooth", models["smooth"])):
            guesses = [fn(r.text) for r in rows]
            result = summary(confusion(truth, guesses))
            print(name, dict(Counter(guesses)), f"macro-F1={result['macro_f1']:.3f}")
