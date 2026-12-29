import unittest

from benchmarks.evaluate import LABELS, metrics
from benchmarks.threeway import confusion, regression, sizes, summary


class ThreeWayTests(unittest.TestCase):
    def test_confusion_orientation_and_missing_predictions(self):
        actual = ["friendly", "friendly", "neutral", "hostile"]
        predicted = ["friendly", "neutral", "neutral", "neutral"]
        matrix = confusion(actual, predicted)
        self.assertEqual(matrix, [[1, 1, 0], [0, 1, 0], [0, 1, 0]])
        report = summary(matrix)
        self.assertEqual(report["accuracy"], 0.5)
        self.assertAlmostEqual(report["macro_f1"], metrics(zip(actual, predicted))[1])
        self.assertEqual(report["by_label"]["hostile"]["precision"], 0)
        self.assertEqual(report["by_label"]["friendly"]["recall"], 0.5)
        self.assertAlmostEqual(report["by_label"]["neutral"]["precision"], 1 / 3)

    def test_invalid_inputs(self):
        for actual, predicted in [([], []), (LABELS, ["friendly"]), (["unknown"], ["neutral"])]:
            with self.assertRaises(ValueError):
                confusion(actual, predicted)

    def test_fixed_source_budgets(self):
        for name, size in sizes().items():
            if name.startswith("lexicon-"):
                self.assertLessEqual(size, int(name.split("-")[1]))

    def test_pooling(self):
        results = regression()
        for model, report in results["pooled"].items():
            self.assertEqual(report["n"], 77)
            for i in range(3):
                for j in range(3):
                    self.assertEqual(report["matrix"][i][j], sum(
                        results[k][model]["matrix"][i][j] for k in results if k != "pooled"))
