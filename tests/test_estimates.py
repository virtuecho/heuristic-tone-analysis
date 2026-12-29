from importlib.util import find_spec
import unittest

from benchmarks.iac import Response
from benchmarks.threeway import confusion, summary


@unittest.skipUnless(find_spec("numpy"), "Install the optional research requirements")
class StudyEstimatesTests(unittest.TestCase):
    def test_group_resampling_matches_literal_resampling(self):
        import numpy as np
        from research.estimates import bootstrap
        groups = ["b", "b", "a", "c", "c", "c"]
        truth = ["hostile", "neutral", "friendly", "neutral", "friendly", "hostile"]
        predictions = {"tone": truth, "other": truth[::-1]}
        actual = bootstrap(groups, truth, predictions, draws=72, seed=15)
        expected = {k: [] for k in predictions}
        for draw in np.random.default_rng(15).integers(3, size=(72, 3)):
            indices = [i for j in draw for i, d in enumerate(groups) if d == "abc"[j]]
            for name, labels in predictions.items():
                cm = confusion([truth[i] for i in indices], [labels[i] for i in indices])
                expected[name].append(summary(cm)["macro_f1"])
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name])

    def test_sensitivity_reuses_predictions(self):
        from research.estimates import held_out
        rows = [Response(str(i), "0", "x", score, i % 2 == 0)
                for i, score in enumerate((-2.5, -0.75, 0, 1, 3))]
        pred = [r.label() for r in rows]
        report = held_out(rows, {"tone": pred, "same": pred, "flat": ["neutral"] * 5})
        self.assertEqual(report["primary"]["models"]["same"]["delta_ci95"], [0, 0])
        self.assertEqual(report["primary"]["models"]["flat"]["changes_vs_tone"],
                         {"changed": 3, "fixed": 0, "lost": 3})
        self.assertEqual(report["resampled"]["n"], 3)
        self.assertEqual(report["threshold-0.5"]["labels"]["hostile"], 2)
        self.assertEqual(report["threshold-2"]["labels"]["friendly"], 1)
