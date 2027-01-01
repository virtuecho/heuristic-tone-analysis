from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("scipy"), "Install optional research packages")
class CodecTests(unittest.TestCase):
    def test_checkpoint_preserves_the_verified_compressed_stream(self):
        import json
        import zlib
        from unittest.mock import patch
        from discovery.frontier import encoding, engine

        recipe = dict(mapping=dict(kind="trigram", width=375, presence=False), bits=4,
                      weights=[0, 1, 2, -1, -2]*75, codec="deflate", tree="score", lo=-1, hi=1)
        source = engine.rebuild(recipe)
        saved = json.loads(json.dumps(encoding.portable_recipe(recipe)))
        self.assertNotIn("deflate", recipe)
        other = zlib.compress(zlib.decompress(bytes(saved["deflate"])), 0)
        with patch.object(encoding.zlib, "compress", return_value=other):
            self.assertNotEqual(engine.rebuild(recipe), source)
            self.assertEqual(engine.rebuild(saved), source)
            self.assertEqual(encoding.portable_recipe(saved), saved)
        for stream in (saved["deflate"][:-1], saved["deflate"]+[0], list(zlib.compress(b"wrong")),
                       list(zlib.compress(b"x"*10000)), [True], [-1], "invalid"):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(saved, deflate=stream))

    def test_direct_table_rebuilds_without_the_local_encoder(self):
        import json
        import zlib
        from unittest.mock import patch
        from discovery.frontier import encoding, engine
        weights = [0, -7, 7, -5, 2] * 75
        spec = dict(mapping=dict(kind="trigram", width=len(weights), presence=False), bits=4,
                    weights=weights, tree="score", lo=-1, hi=1, codec="huffman")
        source = engine.rebuild(spec)
        saved = json.loads(json.dumps(encoding.portable_recipe(spec)))
        self.assertEqual(list(zlib.decompress(bytes(saved["deflate"]))), [w+7 for w in weights])
        with patch.object(encoding, "huffman_stream", side_effect=AssertionError("recompressed")):
            self.assertEqual(engine.rebuild(saved), source)
        for blob in (saved["deflate"][:-1], saved["deflate"] + [0], list(zlib.compress(b"x"*10000))):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(saved, deflate=blob))
        for bad in (8, -8, 2.5):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(spec, weights=[bad]+weights[1:]))

    def test_features_and_all_codecs_have_exact_parity(self):
        import numpy as np
        from discovery.frontier.encoding import body, complete, tables
        from discovery.frontier.features import KINDS, Corpus, Map
        rng = np.random.default_rng(29)
        texts = ["", "  ", "X", "aaa", "aAa", "a,, b", "NEVER\tAGAIN", "Ümlaut!\nNext",
                 "naïve ✨", "can't do", "hello " * 30, "a\0x", "b" * 111, "¿qué?"]
        for kind in KINDS:
            corpus = Corpus(texts, kind)
            for width in (1, 11, 133):
                x = corpus.counts(width)
                for presence in (False, True):
                    if presence:
                        x.data[:] = 1
                    for bits in (2, 4, 8):
                        limit = (1 << (bits - 1)) - 1
                        q = rng.integers(-limit, limit + 1, size=width)
                        expected = list(x @ q)
                        for table in tables(q, bits):
                            prefix = body(Map(kind, width, presence), table)
                            scope = {}
                            exec(prefix + ";return n\n", scope)
                            self.assertEqual([scope["predict"](t) for t in texts], expected,
                                             (kind, presence, width, bits, table.codec))
                            exec(complete(prefix, -1, 0), scope)
                            self.assertEqual(scope["predict"]("  "), "neutral")

    def test_ranges_and_dimensions(self):
        import numpy as np
        from discovery.frontier.encoding import quantize, shortest, tables
        from discovery.frontier.features import Map
        for bits in (2, 4, 8):
            peak = 2 ** (bits - 1) - 1
            q = quantize(np.array([-1, 0, 0.5]), bits, 0.5)
            self.assertEqual(q.tolist(), [-peak, 0, peak])
            with self.assertRaises(ValueError):
                list(tables([peak+1], bits))
        with self.assertRaises(ValueError):
            shortest(Map("letter", 20, True), [0], 2)
        with self.assertRaises(ValueError):
            Map("unknown", 5, True)

    def test_entire_byte_range_cannot_collide_with_source_placeholders(self):
        import numpy as np
        from discovery.frontier.encoding import body, tables
        from discovery.frontier.features import Map
        q = np.arange(-127, 128)
        for table in tables(q, 8):
            source = body(Map("letter", 255, False), table)
            self.assertNotIn("\0", source)
            scope = {}
            exec(source + ";return n", scope)
            for text in ("@", "\\", "'", "abc@def", "a\0b", "é"):
                expected = sum(q[ord(c) % 255] for c in text)
                self.assertEqual(scope["predict"](text), expected)
