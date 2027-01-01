"""Compile quantized bucket sums. Measure UTF-8 Python including all learned data."""
import base64
from dataclasses import dataclass
import struct
import zlib

import numpy as np

from discovery.frontier.features import ID_SPACE, Map, correction_map


# Python's bytes repr escapes a NUL, so it cannot collide with any literal payload.
SLOT = "\0"


@dataclass(frozen=True)
class Table:
    codec: str
    imports: tuple
    declaration: str
    lookup: str


def quantize(weights, bits, clipping):
    if bits not in (2, 4, 8) or clipping <= 0:
        raise ValueError("Expected 2, 4 or 8 bits and a positive clipping scale")
    # Symmetric rounding preserves zero. Two-bit weights use three levels.
    peak = 2 ** (bits - 1) - 1
    bound = max(float(np.max(np.abs(weights))) * clipping, 1e-12)
    return np.rint(weights * peak / bound).clip(-peak, peak).astype(np.int8)


def packed_weights(q, bits):
    if bits not in (2, 4, 8):
        raise ValueError("Expected 2, 4 or 8 bits")
    block = 8 // bits
    peak = 2 ** (bits - 1) - 1
    values = np.pad(q + peak, (0, -len(q) % block)).reshape(-1, block)
    return bytes((values @ (1 << (bits * np.arange(block)))).astype("u1"))


def direct_bytes(weights, bits):
    """One byte per four-bit value after decompression, for direct indexing."""
    q = np.asarray(weights)
    if bits != 4 or q.ndim != 1 or q.dtype.kind not in "iu" or not len(q) or (q < -7).any() or (q > 7).any():
        raise ValueError("Expected a nonempty four-bit integer table")
    return (q.astype(np.int16) + 7).astype("u1").tobytes()


def huffman_stream(raw):
    compressor = zlib.compressobj(9, strategy=zlib.Z_HUFFMAN_ONLY)
    return compressor.compress(raw) + compressor.flush()


def portable_recipe(recipe):
    """Keep the selected zlib stream stable across compressor implementations."""
    if "deflate" in recipe:
        return recipe
    if recipe.get("codec") == "huffman":
        data = huffman_stream(direct_bytes(recipe["weights"], recipe["bits"]))
    elif recipe.get("codec") == "deflate":
        data = zlib.compress(packed_weights(np.asarray(recipe["weights"], dtype=int), recipe["bits"]), 9)
    else:
        return recipe
    return dict(recipe, deflate=list(data))


def checked_stream(saved, packed, *, direct=False):
    if saved is None:
        return huffman_stream(packed) if direct else zlib.compress(packed, 9)
    if not isinstance(saved, list) or len(saved) > 1024 or any(type(x) is not int for x in saved):
        raise ValueError("Invalid compressed weight data")
    stream = bytes(saved)
    decoder = zlib.decompressobj()
    try:
        decoded = decoder.decompress(stream, len(packed) + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed weight data") from exc
    if decoded != packed or not decoder.eof or decoder.unused_data:
        raise ValueError("Compressed weight data does not match the numeric recipe")
    return stream


def tables(weights, bits, *, deflate=None):
    """Yield interchangeable codecs. The caller accounts for shared imports."""
    q = np.asarray(weights, dtype=int)
    peak = 2 ** (bits - 1) - 1
    if bits not in (2, 4, 8) or not len(q) or np.any(abs(q) > peak):
        raise ValueError("Weights outside the symmetric integer range")
    offset = 80 if max(abs(q)) <= 31 else 128
    literal = bytes((q + offset).astype("u1"))
    yield Table("literal", (), "", f"{literal!r}[{SLOT}]-{offset}")
    if bits == 2:
        # Four trits fit into 81 values. Adding 81 to low codes leaves every
        # base-3 digit unchanged and avoids most non-printable source bytes.
        trits = np.pad(q + 1, (0, -len(q) % 4)).reshape(-1, 4) @ [1, 3, 9, 27]
        trits[trits < 32] += 81
        data = bytes(trits.astype("u1"))
        yield Table("trits", (), f"W={data!r}\n", f"W[{SLOT}//4]//3**({SLOT}%4)%3-1")
    block = 8 // bits
    packed = packed_weights(q, bits)
    lookup = (f"(W[{SLOT}//{block}]>>({SLOT}%{block}*{bits})&{2*peak+1})-{peak}"
              if block > 1 else f"W[{SLOT}]-{peak}")
    yield Table("bits", (), f"W={packed!r}\n", lookup)
    encoded = base64.b85encode(packed).decode()
    yield Table("base85", ("base64",), f"W=base64.b85decode('{encoded}')\n", lookup)
    compressed = base64.b85encode(checked_stream(deflate, packed)).decode()
    yield Table("deflate", ("base64", "zlib"),
                f"W=zlib.decompress(base64.b85decode('{compressed}'))\n", lookup)


def indexed_table(weights, bits, *, correction=False):
    # Each occupied coordinate takes two bytes for its ID and one for its value.
    payload = bytearray()
    previous = -1
    for index, weight in weights:
        if (type(index) is not int or not previous < index < ID_SPACE or
                type(weight) is not int or not 0 < abs(weight) <= 127):
            raise ValueError("Expected sorted unique IDs and nonzero signed weights")
        payload.extend(struct.pack("<Hb", index, weight))
        previous = index
    if bits != 8 or not payload:
        raise ValueError("Expected a nonempty indexed 8-bit table")
    data = base64.b85encode(payload).decode()
    name = "R" if correction else "W"
    return Table("indexed", ("base64", "struct"),
                 f"{name}=dict(struct.iter_unpack('<Hb',base64.b85decode('{data}')))\n",
                 f"{name}.get({SLOT},0)")


def body(mapping, table, correction=None):
    prefix, index, loop = mapping.expression()
    imports = set(table.imports)
    declarations = table.declaration
    if "zlib." in index:
        imports.add("zlib")
    if mapping.presence:
        lookup = table.lookup.replace(SLOT, "i")
        total = f"sum({lookup} for i in {{{index} for {loop}}})"
    elif table.lookup.count(SLOT) == 1:
        total = f"sum({table.lookup.replace(SLOT, index)} for {loop})"
    else:
        total = f"sum({table.lookup.replace(SLOT, 'i')} for i in ({index} for {loop}))"
    if correction is not None:
        scale = correction["scale"]
        if mapping.kind != "trigram" or type(scale) is not int or scale not in (1, 2, 4, 8):
            raise ValueError("Invalid word correction")
        extra = indexed_table(correction["weights"], 8, correction=True)
        imports.update(extra.imports, ("zlib",))
        declarations += extra.declaration
        # Read words before the byte map changes the type of t.
        terms = correction_map(correction)
        _, key, words = terms.expression()
        total += "+m" if scale == 1 else f"*{scale}+m"
        start = ""
        if "rate" in correction:
            rate = correction["rate"]
            if type(rate) is not int or rate not in (1, 8, 32):
                raise ValueError("Invalid word-count offset")
            start, words = "s=t.lower().split();", "w in s"
            total += f";n=n*16//(len(s)+{rate})"
        if terms.presence:
            key, words = "i", f"i in {{{key} for {words}}}"
        prefix = start + f"m=sum({extra.lookup.replace(SLOT, key)} for {words});" + prefix
    start = ("import " + ",".join(sorted(imports)) + "\n" if imports else "") + declarations
    return start + "def predict(t):" + prefix + "n=" + total


def direct_table(weights, bits, deflate=None):
    stream = checked_stream(deflate, direct_bytes(weights, bits), direct=True)
    data = base64.b85encode(stream).decode()
    return Table("huffman", ("base64", "zlib"), f"W=zlib.decompress(base64.b85decode('{data}'))\n",
                  f"W[{SLOT}]-7")


def shortest(mapping, weights, bits, *, correction=None, codec=None, deflate=None):
    if deflate is not None and codec not in ("deflate", "huffman"):
        raise ValueError("Unexpected compressed weights")
    if mapping.indexed:
        if codec not in (None, "indexed"):
            raise ValueError("Invalid indexed codec")
        table = indexed_table(weights, bits)
        return body(mapping, table, correction), table.codec
    if len(weights) != mapping.width:
        raise ValueError("Must supply one weight per bucket")
    if codec == "huffman":
        table = direct_table(weights, bits, deflate)
        return body(mapping, table, correction), codec
    candidates = [(body(mapping, t, correction), t.codec)
                  for t in tables(weights, bits, deflate=deflate) if codec is None or codec == t.codec]
    if not candidates:
        raise ValueError("Invalid weight codec")
    return min(candidates, key=lambda pair: len(pair[0].encode()))


def restore_prefix(recipe):
    return shortest(Map(**recipe["mapping"]), recipe["weights"], recipe["bits"],
                    correction=recipe.get("correction"), codec=recipe.get("codec"),
                    deflate=recipe.get("deflate"))[0]


def complete(prefix, lo, hi):
    if not isinstance(lo, int) or not isinstance(hi, int) or lo >= hi:
        raise ValueError("Expected ordered integer cuts")
    return prefix + f";return('hostile','neutral','friendly')[(n>{lo})+(n>{hi})]\n"
