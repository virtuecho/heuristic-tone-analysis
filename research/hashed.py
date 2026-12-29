"""Class-balanced ordinal ridge with quantized, compressed hash-bucket weights."""
import base64
from dataclasses import dataclass
import re
import zlib

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

from benchmarks.evaluate import LABELS
from benchmarks.threeway import confusion, summary

PATTERNS = {"word": r"\w+|[^\w\s]", "char": r"(?=(...))"}
WIDTHS = (512, 2048, 8192, 32768)


def features(texts, kind, width):
    """One binary coordinate per distinct CRC-32 bucket in a message."""
    tokens = re.compile(PATTERNS[kind]).findall
    indices, offsets = [], [0]
    for text in texts:
        indices.extend(sorted({zlib.crc32(t.encode()) % width for t in tokens(text.lower())}))
        offsets.append(len(indices))
    return csr_matrix((np.ones(len(indices)), indices, offsets), shape=(len(offsets) - 1, width))


def render(kind, weights, lo, hi):
    if not len(weights) or weights.dtype != np.int8 or not isinstance(lo, int) or not isinstance(hi, int):
        raise ValueError("Use signed byte weights and integer thresholds")
    packed = base64.b85encode(zlib.compress((weights.astype(int) + 128).astype("u1").tobytes(), 9))
    return (
        "import base64,re,zlib\n"
        f"W=zlib.decompress(base64.b85decode({packed.decode()!r}))\n"
        "def predict(t):\n"
        " n=sum(W[i]-128 for i in {zlib.crc32(w.encode())%len(W) for w in "
        f"re.findall(r'{PATTERNS[kind]}',t.lower())}})\n"
        f" return 'hostile' if n<={lo} else 'friendly' if n>{hi} else 'neutral'\n"
    )


def cuts(scores, fractions):
    """Choose attainable cut points nearest to the requested training fractions."""
    values, counts = np.unique(scores, return_counts=True)
    cdf = counts.cumsum() / len(scores)
    return [values[np.argmin(abs(cdf - fraction))].item() for fraction in fractions]


def classify(scores, lo, hi):
    return np.where(scores <= lo, "hostile", np.where(scores > hi, "friendly", "neutral")).tolist()


@dataclass
class FloatModel:
    kind: str
    weights: np.ndarray
    lo: float
    hi: float

    def predict(self, texts):
        scores = features(texts, self.kind, len(self.weights)) @ self.weights
        return classify(scores, self.lo, self.hi)


def select(train, dev, cap=997):
    """Choose one compact variant for each feature family, plus its float control."""
    target = np.array([1 - LABELS.index(r.label()) for r in train])
    classes, counts = np.unique(target, return_counts=True)
    if len(classes) != 3:
        raise ValueError("Expected all three training labels")
    weights = len(train) / (3 * counts[target + 1])
    truth = [r.label() for r in dev]
    sources, controls, trials = {}, {}, []
    for kind in PATTERNS:
        name = f"ridge-{kind}"
        best = None
        for width in WIDTHS:
            x = features((r.text for r in train), kind, width)
            valid = features((r.text for r in dev), kind, width)
            model = Ridge(alpha=32, solver="lsqr", tol=1e-8, max_iter=500)
            model.fit(x, target, sample_weight=weights)
            # Both cut points absorb the intercept. We reserve ten characters
            # for their decimal representations before calibrating them.
            for scale in range(64, 0, -1):
                quantized = np.rint(model.coef_ * scale).clip(-128, 127).astype(np.int8)
                if len(render(kind, quantized, -9999, 99999)) <= cap:
                    break
            else:
                continue
            scores = (x @ quantized).astype(int)
            dev_scores = valid @ quantized
            lower, upper = (0.10, 0.20, 0.30), (0.40, 0.50, 0.60)
            for p, lo in zip(lower, cuts(scores, lower)):
                for q, hi in zip(upper, cuts(scores, upper)):
                    if lo >= hi:
                        continue
                    source = render(kind, quantized, lo, hi)
                    if len(source.encode()) > cap:
                        continue
                    score = summary(confusion(truth, classify(dev_scores, lo, hi)))["macro_f1"]
                    trials.append(dict(kind=kind, width=width, scale=scale, nonzero=int(np.count_nonzero(quantized)),
                                       lower=p, upper=q, lo=lo, hi=hi, bytes=len(source), macro_f1=score))
                    key = (score, -len(source))
                    if best is None or key > best:
                        best = key
                        sources[name] = source
                        # Apply exactly the same decision thresholds in the original units.
                        controls[name + "-float"] = FloatModel(kind, model.coef_, lo / scale, hi / scale)
        if best is None:
            raise ValueError(f"No usable {kind} weights fit in {cap} bytes")
    return sources, controls, trials
