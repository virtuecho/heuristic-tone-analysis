from collections import Counter
from importlib.util import find_spec
from pathlib import Path
import unittest

from benchmarks.fixed import directional
from research.frozen import position
from research.position import evaluate, fit, programs, render
from research.role_pairs import POLARITY, TEMPLATES, baseline, pairs, tokens


class PositionTests(unittest.TestCase):
    def test_disjoint_balanced_swaps(self):
        seen = set()
        self.assertEqual(len(POLARITY), 45)
        for split in TEMPLATES:
            labels = []
            for family, left, right in pairs(split):
                self.assertEqual(Counter(tokens(left[0])), Counter(tokens(right[0])))
                self.assertNotEqual(left[1], right[1])
                for text, label in (left, right):
                    self.assertNotIn(text, seen)
                    self.assertEqual(tokens(text).count("you"), 1)
                    seen.add(text)
                    labels.append(label)
            self.assertEqual(Counter(labels), {"friendly": 300, "neutral": 300, "hostile": 300})

    def test_compare_controls(self):
        for split, nearest in (("train", 300), ("same-offset", 300), ("shifted", 225)):
            self.assertEqual(sum(evaluate(baseline, split).values()), 0)
            self.assertEqual(sum(evaluate(lambda t: baseline(t, nearest=True), split).values()), nearest)
            for fn in (position.predict, directional.predict):
                self.assertEqual(sum(evaluate(fn, split).values()), 450)

    def test_words_and_limits(self):
        self.assertEqual(position.predict("I admire you and despise Pat."), "friendly")
        self.assertEqual(position.predict("I admire Pat and despise you."), "hostile")
        self.assertEqual(position.predict("You, in my considered opinion, are brilliant."), "neutral")
        self.assertEqual(position.predict("I hate Pat."), "neutral")
        self.assertEqual(position.predict(""), "neutral")
        self.assertEqual(len(position.W), 30)
        self.assertEqual(len(set(position.W.values())), 6)
        for bad in ({"word": [0] * 7}, {"word": [5] * 8}):
            with self.assertRaises(ValueError):
                render(bad)

    @unittest.skipUnless(find_spec("numpy"), "Install the optional research requirements")
    def test_rebuild_and_quantized_parity(self):
        artifacts = programs()
        self.assertEqual(Path(position.__file__).read_bytes(), artifacts["smooth"].encode())
        self.assertEqual(Path(directional.__file__).stat().st_size, 500)
        examples = [(tokens(x), y) for _, a, b in pairs("train") for x, y in (a, b)]
        for kind, source in artifacts.items():
            ns = {}
            exec(source, ns)
            self.assertLessEqual(len(source.encode()), 997)
            weights = fit(examples, 4 if kind == "smooth" else 0)
            for split in TEMPLATES:
                for _, a, b in pairs(split):
                    for x, _ in (a, b):
                        words = tokens(x)
                        anchor = words.index("you")
                        score = 0
                        for i, w in enumerate(words):
                            lag = i - anchor
                            if w in weights and 0 < abs(lag) <= 4:
                                score += weights[w][lag + 4 - (lag > 0)]
                        expected = "friendly" if score > 1 else "hostile" if score < -1 else "neutral"
                        self.assertEqual(ns["predict"](x), expected)
            passed = sum(evaluate(ns["predict"], "shifted").values())
            self.assertEqual(passed, 450 if kind == "smooth" else 0)
