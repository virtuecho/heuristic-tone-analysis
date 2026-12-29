"""Optional research tests run in the environment from research/requirements.txt."""
from importlib.util import find_spec
import unittest

from benchmarks.iac import Response


def sample():
    return [Response(str(j), "0", f"{word} sample {j}", value, False)
            for word, value in (("warm", 2), ("plain", 0), ("mean", -2)) for j in range(20)]


@unittest.skipUnless(find_spec("sklearn"), "Install the optional research requirements")
class LearningTests(unittest.TestCase):
    def test_compiler_rejects_syntax(self):
        from research.lexical import render
        for invalid in ("x|y", "'", ".", "a\\b", "bad\n", ""):
            with self.assertRaises(ValueError):
                render((0, 1, 2), [invalid], ["test"])

    def test_compact_control_uses_only_train_words(self):
        from research.lexical import select
        rows = sample()
        dev = [Response(x.discussion, x.key, x.text + " unseen", x.rating, False) for x in rows]
        models, trials = select(rows, dev)
        self.assertEqual(len(trials), 36)
        for name, source in models.items():
            self.assertLessEqual(len(source.encode()), int(name.split("-")[1]))
            self.assertNotIn("unseen", source)
            namespace = {}
            exec(source, namespace)
            for row in dev:
                self.assertEqual(namespace["predict"](row.text.upper()), row.label())

    def test_classical_controls(self):
        from research.classical import fit
        rows = sample()
        for model in fit(rows).values():
            self.assertEqual(list(model.predict([r.text for r in rows])), [r.label() for r in rows])

    def test_hash_export_matches_sparse_features(self):
        import numpy as np
        from research.hashed import PATTERNS, classify, features, render
        texts = ["", "Cool!", "Cool! Cool!", "x", "alpha\nbeta", "can't", "naïve 🐍"]
        for kind in PATTERNS:
            for width in (1, 251, 512):
                weights = np.random.default_rng(27).integers(-128, 128, size=width, dtype=np.int8)
                source = render(kind, weights, -30, 0)
                namespace = {}
                exec(source, namespace)
                scores = features(texts, kind, width) @ weights
                self.assertEqual([namespace["predict"](x) for x in texts], classify(scores, -30, 0))
                if width == 1:
                    self.assertTrue(all(v in (0, weights[0]) for v in scores))

    def test_hash_thresholds_and_cost(self):
        import numpy as np
        from research.hashed import classify, cuts, select
        self.assertEqual(cuts([0] * 8 + [10, 20], (0.7, 0.9)), [0, 10])
        self.assertEqual(classify(np.array([-1, 0, 1, 2]), -1, 1),
                         ["hostile", "neutral", "neutral", "friendly"])
        rows = sample()
        models, controls, trials = select(rows, rows)
        self.assertEqual(set(models), {"ridge-word", "ridge-char"})
        for name, source in models.items():
            self.assertLessEqual(len(source.encode()), 997)
            self.assertIn(name + "-float", controls)
            self.assertTrue(any(t["macro_f1"] == 1 for t in trials if t["kind"] in name))
