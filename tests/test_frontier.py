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

    def test_indexed_tables_round_trip_and_match_pooling(self):
        from dataclasses import asdict
        import json
        import numpy as np
        from discovery.frontier import encoding, engine, features

        texts = ["", "\n", "ALPHA!", "(alpha)", "alpha ALPHA!", "café", "café\talpha", "unseen", "!!!"]
        for kind in features.INDEXED:
            ids = [next(features.hashes(word, kind)) % features.ID_SPACE for word in ("alpha", "café", "!!!")]
            pairs = [list(p) for p in sorted(zip(ids, (4, -5, 2)))]
            for presence in (True, False):
                m = features.Map(kind, features.ID_SPACE, presence)
                x = features.Corpus(texts, kind).counts(m.width)
                if presence:
                    x.data[:] = 1
                values = x @ engine.weight_vector(m, pairs)
                expected = [LABELS[2-int(v > -3)-int(v > 5)] for v in values]
                recipe = dict(mapping=asdict(m), weights=pairs, bits=8, lo=-3, hi=5, tree="score")
                source = engine.rebuild(json.loads(json.dumps(recipe)))
                self.assertEqual(engine.predict_source(source, texts), expected)
                self.assertEqual(engine.validation_labels(recipe, tuple(texts)), expected)
                self.assertEqual(values[4], 8 if not presence and kind == "word-trim" else 4)
                self.assertEqual(np.count_nonzero(engine.weight_vector(m, pairs)), 3)
                for invalid in [[], pairs[::-1], [[5, 2], [5, 3]], [[65536, 1]], [[3, 0]], [[3, -128]]]:
                    with self.assertRaises(ValueError):
                        encoding.shortest(m, invalid, 8)

    def test_frequency_ranking_counts_documents_and_keeps_coefficient_signs(self):
        from unittest.mock import patch
        import numpy as np
        from scipy.sparse import csr_matrix
        from discovery.frontier import linear
        x = csr_matrix([[20, 1], [0, 1], [0, 1], [0, 0]])
        with patch.object(linear, "fit_ridge", return_value=np.array([1., -.75])):
            for power, winner in ((0., [0, 127]), (.5, [1, -127])):
                table, = linear.indexed_tables(x, np.array([0, 1, 2, 1]), False, 1, (1,),
                                               frequency_power=power)
                self.assertEqual(table, [winner])

    def test_indexed_fitting_only_keeps_training_buckets(self):
        import random
        from discovery.frontier import engine, features
        fit = [Response("a", str(i), word, rating, False)
               for i, (word, rating) in enumerate([("one", 1), ("two", 0), ("three", -1)])]
        search = [Response("b", r.key, r.text + " extra", r.rating, False) for r in fit]
        mapping = features.Map("word-trim", features.ID_SPACE, False)
        f, _ = engine.explore(mapping, 16, fit, search, random.Random(5), trials=4)
        best = f.at(1024 - engine.RELEASE_COST)
        fitted = {next(features.hashes(r.text, mapping.kind)) % mapping.width for r in fit}
        self.assertTrue({k for k, _ in best.params["weights"]} <= fitted)
        self.assertEqual(engine.release(best.source), engine.rebuild(best.params))
        self.assertLessEqual(len(engine.rebuild(best.params).encode()), 1024)

    def test_diversity_preserves_elites_and_breaks_map_monopoly(self):
        from discovery.frontier import checkpoint
        pool = [dict(mapping=dict(kind="trigram", width=367, presence=False), score=1 - i/100, bytes=800)
                for i in range(12)]
        other = dict(mapping=dict(kind="word", width=65536, presence=False), score=0.5, bytes=920)
        self.assertEqual(checkpoint.select_parents(pool, other, diverse=False), pool)
        diverse = checkpoint.select_parents(pool, other, diverse=True)
        self.assertEqual(diverse, pool[:11] + [other])
        self.assertEqual(checkpoint.select_parents(diverse, other, diverse=True), diverse)

    def test_discussions_do_not_cross_roles(self):
        from discovery import train
        from research.frontier import partition
        rows = [Response(str(i), str(j), "sample", 0, False) for i in range(50) for j in range(2)]
        scored = []
        for fold in range(5):
            fit, search, score = partition(rows, fold)
            self.assertEqual(len(rows), len(fit) + len(search) + len(score))
            for a, b in combinations((fit, search, score), 2):
                self.assertTrue(set(r.discussion for r in a).isdisjoint(r.discussion for r in b))
            self.assertEqual({train.fold_id(r.discussion) for r in search}, {(fold + 1) % 5})
            scored.extend(score)
        self.assertCountEqual(rows, scored)

    def test_word_correction_survives_json_and_isolated_inference(self):
        import json
        from discovery.frontier import engine
        from research.combined import score_fold
        rows = [Response("a", str(i), f"{word} {i} {word}!", rating, False)
                for i in range(8) for word, rating in [("alpha", 1), ("beta", -1), ("plain", 0)]]
        arms = ("independent", "residual")
        fronts = engine.combined(rows[:12], rows[12:18], 157, 2048.0, (256.0,), arms)
        selected = {name: f.at(f.limit) for name, f in fronts.items()}
        outputs, _ = score_fold(selected, rows[12:18], rows[18:])
        for name in arms:
            recipe = json.loads(json.dumps(selected[name].params))
            self.assertEqual(recipe["correction"]["residual"], name == "residual")
            source = engine.rebuild(recipe)
            self.assertLessEqual(len(source.encode()), 1024)
            texts = ("", "   ", "BETA!", "café alpha\talpha", "unseen")
            self.assertEqual(engine.predict_source(source, texts), engine.validation_labels(recipe, texts))
            self.assertEqual(len(outputs[name]), 6)
            adjusted = engine.adjust_length(selected[name], rows[12:18], 32)
            calibrated = adjusted.at(adjusted.limit)
            self.assertIsNotNone(calibrated)
            restored = json.loads(json.dumps(calibrated.params))
            self.assertEqual(restored["correction"]["rate"], 32)
            self.assertEqual(engine.rebuild(restored), engine.release(calibrated.source))
            self.assertEqual(engine.predict_source(engine.rebuild(restored), texts),
                             engine.validation_labels(restored, texts))
            restored["correction"]["rate"] = 0
            with self.assertRaises(ValueError):
                engine.rebuild(restored)
            recipe["correction"]["scale"] = "4"
            with self.assertRaises(ValueError):
                engine.rebuild(recipe)
