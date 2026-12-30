from importlib.util import find_spec
from itertools import combinations
import unittest

from benchmarks.evaluate import LABELS
from benchmarks.iac import Response
from benchmarks.threeway import confusion, summary


@unittest.skipUnless(find_spec("sklearn"), "Install optional research packages")
class FrontierTests(unittest.TestCase):
    def test_dominance_and_deterministic_ties(self):
        from discovery.frontier.pareto import Frontier, Program
        points = [("cc", 0.5), ("aa", 0.5), ("abc", 0.4), ("xxxx", 0.5),
                  ("12345", 0.6), ("longer", 1.0)]
        for order in (points, reversed(points)):
            f = Frontier(limit=5)
            f.extend(Program(s, v, {}) for s, v in order)
            self.assertEqual([p.source for p in f.points()], ["aa", "12345"])
            self.assertIsNone(f.at(1))
            self.assertEqual(f.at(3).source, "aa")
            self.assertEqual(f.at(5).source, "12345")
        self.assertEqual(Program("é", 0, {}).size, 2)

    def test_cuts_include_real_guard_cost_and_all_classes(self):
        from discovery.frontier.pareto import calibrated
        for scores, y in [([1, 2, 3], [2, 1, 0]), ([0, 2, 3, 4, 4], [2, 1, 0, 0, 2]),
                          ([-2, -1, -1, 0, 0, 1], [2, 1, 2, 0, 0, 1]), ([0, 0], [1, 1])]:
            prefix = "def predict(t):n=int(t.strip()or 0)"
            programs = list(calibrated(prefix, scores, y, {}))
            actual = [LABELS[i] for i in y]
            possible = sorted({-1, 0, *scores, *(v-1 for v in scores)})
            def metric(lo, hi):
                guesses = [LABELS[2 - (s > lo) - (s > hi)] for s in scores]
                return summary(confusion(actual, guesses))["macro_f1"]
            self.assertAlmostEqual(programs[-1].score, max(metric(*pair) for pair in combinations(possible, 2)))
            for p in programs:
                ns = {}
                exec(p.source, ns)
                self.assertEqual(ns["predict"]("  "), "neutral")
                pred = [ns["predict"](str(v)) for v in scores]
                self.assertAlmostEqual(summary(confusion(actual, pred))["macro_f1"], p.score)
            for a, b in zip(programs, programs[1:]):
                self.assertLess(a.size, b.size)
                self.assertLess(a.score, b.score)

    def test_linear_compilation_and_actual_scores(self):
        from discovery.frontier.linear import search
        train = [Response("a", str(j), w * (j + 2), i, False)
                 for i, w in enumerate(("bad! ", "text ", "cool! "), -1) for j in range(8)]
        dev = [Response("b", str(j), w, i, False)
               for j, (w, i) in enumerate((("cool!", 1), ("text.", 0), ("Bad!", -1)))]
        results = search(train, dev, kinds=("byte", "char3", "word"), widths=(7, 31))
        self.assertIsNotNone(results["linear"].at(128))
        for f in results.values():
            self.assertTrue(f.entries)
            for p in f.points():
                self.assertEqual(p.size, len(p.source.encode()))
                self.assertNotIn("import re", p.source)
                ns = {}
                exec(p.source, ns)
                self.assertEqual(ns["predict"](" "), "neutral")
                pred = [ns["predict"](x.text) for x in dev]
                self.assertAlmostEqual(summary(confusion([r.label() for r in dev], pred))["macro_f1"], p.score)

    def test_compiled_multiclass_margins_match_sparse_scores(self):
        import numpy as np
        from discovery.frontier.encoding import tables
        from discovery.frontier.features import Corpus, KINDS, Map
        from discovery.frontier.multiclass import classify, render
        rows = ["", "  ", "a", "I will", "doing well \n", "t.t", "héllo", "BaD!", "x" * 400]
        rng = np.random.default_rng(39)
        for kind in KINDS:
            mapping = Map(kind, 11, True)
            x = Corpus(rows, kind).counts(mapping.width)
            x.data[:] = 1
            for bits in (2, 4, 8):
                peak = 2 ** (bits - 1) - 1
                weights = rng.integers(-peak, peak + 1, size=(2, mapping.width))
                for bias in [(0, 0), (3, -2), (2, 2)]:
                    expected = classify(x @ weights.T + bias).tolist()
                    expected[:2] = [1, 1]
                    for table in tables(weights.ravel(), bits):
                        ns = {}
                        exec(render(mapping, table, bias), ns)
                        self.assertEqual([ns["predict"](r) for r in rows], [LABELS[i] for i in expected])
