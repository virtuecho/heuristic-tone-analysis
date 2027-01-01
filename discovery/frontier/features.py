"""Deterministic, data-independent feature maps shared by fitting and one-file export."""
from dataclasses import dataclass
from itertools import chain
import zlib

import numpy as np
from scipy.sparse import csr_matrix


KINDS = ("byte", "letter", "bigram", "trigram", "char3", "char4", "word", "word-sum")
INDEXED = ("word", "word-trim")
ID_SPACE = 1 << 16
TAGGED_PAIRS = ("tagged-pair", "tagged-unordered", "split-pair")
# Number of observations from each end, and whether the ends use distinct IDs.
POSITIONS = {"edges1": (1, True), "edges3": (3, True), "pooled1": (1, False), "pooled3": (3, False)}
SPLIT_MAPS = ("split-word", "split-pair", *POSITIONS)
PUNCTUATION = """.,;:'?!()[]"-"""
SEPARATORS = str.maketrans({c: " " + c + " " for c in PUNCTUATION})


# The renderer uses these same field names with fixed Python expressions.
STATES = {"surface": ("bang", "digits", "upper"), "marks": ("bang", "question"),
          "brief": ("question", "short")}


def state_ids(texts, state):
    def index(t):
        values = dict(bang="!" in t, digits=any(map(str.isdigit, t)), upper=t.strip()[:1].isupper(),
                      question="?" in t, short=len(t.split()) <= 10)
        return sum(values[k] << i for i, k in enumerate(STATES[state]))

    return np.fromiter(map(index, texts), dtype=np.int64)


def id_space(kind):
    """Upper bound for sparse IDs, including their type bits."""
    if kind in POSITIONS:
        return ID_SPACE * (2 + POSITIONS[kind][1])
    return ID_SPACE * (2 if kind in TAGGED_PAIRS else 1)


def hashes(text, kind):
    """Yield pre-modulus IDs. No sentiment vocabulary or platform-specific hash()."""
    text = text.strip()
    if kind == "byte":
        return iter(text.encode())
    text = text.lower()
    if kind == "letter":
        return map(ord, text)
    if kind == "bigram":
        s = text.encode()
        return (a * 31 + b for a, b in zip(s, s[1:]))
    if kind == "trigram":
        s = text.encode()
        return (a * 961 + b * 31 + c for a, b, c in zip(s, s[1:], s[2:]))
    if kind in ("char3", "char4"):
        n = int(kind[-1])
        return (zlib.crc32(text[i:i+n].encode()) for i in range(len(text) - n + 1))
    if kind == "word":
        return (zlib.crc32(w.encode()) for w in text.split())
    if kind == "word-trim":
        return (zlib.crc32(w.strip(PUNCTUATION).encode()) for w in text.split())
    if kind in ("prefix3", "prefix4"):
        size = int(kind[-1])
        return (zlib.crc32(w.strip(PUNCTUATION)[:size].encode()) for w in text.split())
    if kind in ("word-pair", "unordered-pair", "split-word", *TAGGED_PAIRS, *POSITIONS):
        if kind in SPLIT_MAPS:
            words = text.translate(SEPARATORS).split()
            if kind in POSITIONS:
                count, distinct = POSITIONS[kind]
                left, right = words[:count], words[-count:]
                groups = (words, left, right) if distinct else (words, left + right)
                return (group * ID_SPACE + zlib.crc32(w.encode()) % ID_SPACE
                        for group, window in enumerate(groups) for w in window)
            if kind == "split-word":
                return (zlib.crc32(w.encode()) for w in words)
        else:
            words = [w.strip(PUNCTUATION) for w in text.split()]
        adjacent = zip(words, words[1:])
        if kind in ("unordered-pair", "tagged-unordered"):
            adjacent = map(sorted, adjacent)
        pairs = (" ".join(pair) for pair in adjacent)
        if kind in TAGGED_PAIRS:
            return chain((zlib.crc32(w.encode()) % ID_SPACE for w in words),
                         (ID_SPACE + zlib.crc32(p.encode()) % ID_SPACE for p in pairs))
        return (zlib.crc32(w.encode()) for w in chain(words, pairs))
    if kind == "word-sum":
        return (sum(w.encode()) for w in text.split())
    raise ValueError(f"Unknown feature family: {kind}")


@dataclass(frozen=True)
class Map:
    kind: str
    width: int
    presence: bool

    def __post_init__(self):
        if self.kind not in KINDS + INDEXED + ("split-word",) or not isinstance(self.width, int) or self.width < 1:
            raise ValueError("Invalid feature family or bucket count")

    @property
    def indexed(self):
        return self.kind in (*INDEXED, "split-word") and self.width == ID_SPACE

    def expression(self):
        """Return a fixed Python prefix, bucket expression and iteration clause."""
        templates = {
            "byte": ("", "c", "c in t.strip().encode()"),
            "letter": ("", "ord(c)", "c in t.strip().lower()"),
            "bigram": ("t=t.strip().lower().encode();", "(a*31+b)", "a,b in zip(t,t[1:])"),
            "trigram": ("t=t.strip().lower().encode();", "(a*961+b*31+c)", "a,b,c in zip(t,t[1:],t[2:])"),
            "char3": ("t=t.strip().lower();", "zlib.crc32(t[i:i+3].encode())", "i in range(len(t)-2)"),
            "char4": ("t=t.strip().lower();", "zlib.crc32(t[i:i+4].encode())", "i in range(len(t)-3)"),
            "word": ("", "zlib.crc32(w.encode())", "w in t.lower().split()"),
            "word-trim": ("", f"zlib.crc32(w.strip({PUNCTUATION!r}).encode())", "w in t.lower().split()"),
            "split-word": ("", "zlib.crc32(w.encode())",
                           f"w in t.lower().translate({{ord(c):' '+c+' 'for c in {PUNCTUATION!r}}}).split()"),
            "word-sum": ("", "sum(w.encode())", "w in t.lower().split()"),
        }
        prefix, raw, loop = templates[self.kind]
        return prefix, f"{raw}%{self.width}", loop


WORD_COUNTS = Map("word-trim", ID_SPACE, False)


def correction_map(extra):
    """Earlier recipes always counted trimmed tokens with repetitions."""
    split = extra.get("split", False)
    presence = extra.get("presence", False)
    if type(split) is not bool or type(presence) is not bool or ("rate" in extra and (split or presence)):
        raise ValueError("Invalid word observation settings")
    return Map("split-word" if split else "word-trim", ID_SPACE, presence)


class Corpus:
    """Cache offsets and raw IDs for ONE map at a time, independent of any labels."""

    def __init__(self, texts, kind):
        if kind in ("byte", "letter", "bigram", "trigram"):
            # Form overlapping byte windows in bulk. Omit the last n-1 starts
            # in every row so no feature can span two different replies.
            order = {"bigram": 2, "trigram": 3}.get(kind, 1)
            encoding = "utf-32-le" if kind == "letter" else "utf8"
            parts = [(t.strip() if kind == "byte" else t.strip().lower()).encode(encoding)
                     for t in texts]
            dtype = np.dtype("<u4" if kind == "letter" else "u1")
            sizes = np.fromiter(map(len, parts), dtype=np.int64) // dtype.itemsize
            data = np.frombuffer(b"".join(parts), dtype=dtype)
            self.offsets = np.cumsum(np.r_[0, np.maximum(sizes - order + 1, 0)])
            if order == 1:
                self.ids = data.astype(np.uint32, copy=False)
                return
            ends = sizes.cumsum()
            valid = np.ones(len(data), dtype=bool)
            for tail in range(1, order):
                valid[ends[sizes >= tail] - tail] = False
            length = max(0, len(data) - order + 1)
            ids = data[:length].astype(np.uint32)
            for i in range(1, order):
                ids *= 31
                ids += data[i:i+length]
            self.ids = ids[valid[:length]]
        else:
            arrays = [np.fromiter(hashes(text, kind), dtype=np.uint32) for text in texts]
            self.offsets = np.cumsum([0] + list(map(len, arrays)), dtype=np.int64)
            self.ids = np.concatenate(arrays)

    def counts(self, width, *, presence=False):
        # Column conversion groups each feature's row IDs in sorted order.
        # Merge duplicates there instead of sorting every long reply.
        x = csr_matrix((np.ones(len(self.ids)), self.ids % width, self.offsets),
                       shape=(len(self.offsets) - 1, width)).tocsc()
        x.sum_duplicates()
        if presence:
            x.data.fill(1)
        return x.tocsr()
