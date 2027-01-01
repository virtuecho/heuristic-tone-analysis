"""Pack a learned vector lookup table and compile one standard-library predictor."""
from base64 import b85encode
import struct

from discovery.frontier.features import ID_SPACE, POSITIONS, PUNCTUATION, SPLIT_MAPS, STATES, TAGGED_PAIRS, id_space
from discovery.frontier.pareto import EMPTY_GUARD

WORDS = ("word-trim", "prefix3", "prefix4", "word-pair")
KINDS = ("trigram", *WORDS)
MODES = ("line", "grid", "pair", "multi")
OBSERVATIONS = dict(bang="('!'in t)", digits="any(map(str.isdigit,t))", upper="t.strip()[:1].isupper()",
                    question="('?'in t)", short="(len(s)<=10)")


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid vector parameter")
    return value


def render(recipe):
    """Render from bounded integers and fixed templates, including JSON round trips."""
    kind = recipe["mapping"]["kind"]
    tagged = kind in TAGGED_PAIRS
    limit = id_space(kind)
    width = integer(recipe["mapping"]["width"], limit if limit > ID_SPACE else 1, limit)
    mode = recipe["axes"]
    presence = recipe["mapping"]["presence"]
    if (kind not in (*KINDS, "unordered-pair", "split-word", *TAGGED_PAIRS, *POSITIONS) or mode not in MODES
            or type(presence) is not bool or (presence and kind == "trigram")):
        raise ValueError("Unknown vector model")
    length = integer(recipe["length"], 0, 1024)
    shift, cut = (integer(k, -2**31, 2**31 - 1) for k in recipe["cuts"])
    if "short_cuts" in recipe:
        if not recipe.get("scores_api") or not tagged:
            raise ValueError("Short cuts require a tagged two-axis program")
        short_shift, short_cut = (integer(k, -2**31, 2**31 - 1) for k in recipe["short_cuts"])
    book = recipe["book"]
    dimensions = 1 if mode == "line" else 2
    if len(book) != dimensions or any(len(row) != 16 or row[0] != 0 for row in book):
        raise ValueError("Expected 16 codes with a zero origin")
    payload = bytearray(integer(v, -127, 127) + 128 for row in book for v in row)
    state_input = ""
    if "state" in recipe:
        fields = STATES.get(recipe["state"])
        if not fields or not tagged or not recipe.get("scores_api"):
            raise ValueError("Unknown vector state")
        indices = recipe["state_codes"]
        if len(indices) != 2**len(fields):
            raise ValueError("Incomplete state table")
        mask = "+".join((f"{1 << i}*" if i else "") + OBSERVATIONS[k] for i, k in enumerate(fields))
        state_input = f"+[W[{len(payload)}+{mask}]if s else 0]"
        payload.extend(integer(v, 0, 15) for v in indices)
    offset = len(payload)
    codes = recipe["codes"]
    if kind == "trigram":
        if len(codes) != width:
            raise ValueError("Incomplete vector map")
        ids = [integer(i, 0, 15) for i in codes] + [0]
        payload.extend(a + 16*b for a, b in zip(ids[::2], ids[1::2]))
        imports, declaration = "", ""
        prefix = "t=t.strip().lower().encode();"
        lengths = "" if not length else "l=len(t.split());"
        inputs = (f"[W[{offset}+i//2]>>(i%2*4)&15 for i in "
                  f"((a*961+b*31+c)%{width} for a,b,c in zip(t,t[1:],t[2:]))]")
    else:
        narrow = width <= 4096
        last = -1
        for key, code in codes:
            last = integer(key, last + 1, width - 1)
            integer(code, 1, 15)
            # Type bits occupy the high nibble of the code byte. Existing
            # 16-bit maps have zero there, so their payloads stay unchanged.
            payload.extend(struct.pack("<H", key*16+code) if narrow else
                           struct.pack("<HB", key % ID_SPACE, code + (key // ID_SPACE)*16))
        imports = ",struct,zlib"
        if narrow:
            declaration = f"R={{i//16:i%16 for i, in struct.iter_unpack('<H',W[{offset}:])}}\n"
        elif width > ID_SPACE:
            declaration = f"R={{i+(j//16)*65536:j%16 for i,j in struct.iter_unpack('<HB',W[{offset}:])}}\n"
        else:
            declaration = f"R=dict(struct.iter_unpack('<HB',W[{offset}:]))\n"
        trim = f"w.strip({PUNCTUATION!r})"
        if kind.startswith("prefix"):
            trim += f"[:{kind[-1]}]"
        prefix = f"s=[{trim} for w in t.lower().split()];"
        lengths = "" if not length else "l=len(s);"
        if kind in SPLIT_MAPS:
            prefix = f"s=t.lower().translate({{ord(c):' '+c+' 'for c in {PUNCTUATION!r}}}).split();"
            lengths = "" if not length else "l=len(t.split());"
            state_input = state_input.replace("len(s)", "len(t.split())")
        words = "s"
        if kind in ("word-pair", "tagged-pair", "split-pair"):
            words += "+[a+' '+b for a,b in zip(s,s[1:])]"
        elif kind in ("unordered-pair", "tagged-unordered"):
            words += "+[' '.join(sorted(x)) for x in zip(s,s[1:])]"
        # split() never leaves an ASCII space in a single token.
        index = f"zlib.crc32(w.encode())%{min(width, ID_SPACE)}"
        loop = f"for w in {words}"
        if tagged:
            index += "+65536*(' 'in w)"
        elif kind in POSITIONS:
            count, distinct = POSITIONS[kind]
            separator = "," if distinct else "+"
            loop = f"for i,r in enumerate((s,s[:{count}]{separator}s[-{count}:]))for w in r"
            index += "+65536*i"
        if presence:
            # Deduplicate hashed IDs before the lookup. Distinct IDs can
            # legitimately share a learned four-bit code.
            inputs = f"[R.get(k,0) for k in {{{index} {loop}}}]"
        else:
            inputs = f"[R.get({index},0) {loop}]"
    data = b85encode(payload).decode("ascii")
    start = f"import base64{imports}\nW=base64.b85decode('{data}')\n" + declaration
    guard = EMPTY_GUARD if abs(shift) > cut else ""
    body = (lengths + prefix if kind == "trigram" else prefix + lengths) + "p=" + inputs + state_input + ";"
    scale = f"*16//(l+{length})" if length else ""
    if recipe.get("scores_api"):
        if mode == "line":
            raise ValueError("Expected two axes for the vector scores interface")
        guard = guard.replace("return'neutral'", "return(0,0)if scores else'neutral'")
        if "short_cuts" in recipe:
            body += "q=0<len(t.split())<11;" if kind in SPLIT_MAPS else "q=0<len(s)<11;"
            if shift != short_shift:
                shift = f"({shift},{short_shift})[q]"
            if cut != short_cut:
                cut = f"({cut},{short_cut})[q]"
        score = f"d,e=(sum(W[i+j]-128 for i in p){scale} for j in (0,16));d-={shift};w=max(0,{cut}-e);"
        return start + "def predict(t,scores=False):" + guard + body + score + (
            "return(d,w)if scores else('neutral','friendly','hostile')[(abs(d)>w)*(1+(d<0))]\n")
    if mode == "line":
        score = f"d=sum(W[i]-128 for i in p){scale}-{shift};"
        test = f"abs(d)>{cut}"
    else:
        score = f"d,e=(sum(W[i+j]-128 for i in p){scale} for j in (0,16));d-={shift};"
        test = f"abs(d)+e>{cut}"
    return start + "def predict(t):" + guard + body + score + (
        f"return('neutral','friendly','hostile')[({test})*(1+(d<0))]\n")
