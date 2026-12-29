"""Check the aggregate record without data, model fitting or third-party libraries."""
from hashlib import sha256
import json
from pathlib import Path
import unittest

from benchmarks.threeway import LABELS, summary

RESULTS = Path(__file__).resolve().parents[1] / "research/results"
LOCK = (RESULTS / "development.json").read_bytes()
DEV = json.loads(LOCK)
TEST = json.loads((RESULTS / "held-out.json").read_bytes())


class ResultTests(unittest.TestCase):
    def test_frozen_model_set(self):
        self.assertEqual(TEST["freeze_sha256"], sha256(LOCK).hexdigest())
        self.assertEqual(TEST["bootstrap"], {"seed": 20261229, "draws": 2000, "unit": "discussion"})
        self.assertEqual(list(LABELS), TEST["matrix_order"])
        self.assertEqual(DEV["matrix_order"], TEST["matrix_order"])
        self.assertEqual(DEV["partition"]["test"], TEST["primary"]["n"])
        self.assertEqual(DEV["partition"]["train"], sum(DEV["train"]["labels"].values()))
        self.assertEqual(DEV["partition"]["dev"], DEV["dev"]["n"])
        self.assertEqual(sum(DEV["partition"].values()), 2 * DEV["partition"]["total"])

    def test_all_metrics_and_marginals(self):
        for section in (DEV["dev"], TEST["primary"], TEST["resampled"],
                        TEST["threshold-0.5"], TEST["threshold-2"]):
            self.assertEqual(set(section["models"]), set(DEV["prediction_sha256"]))
            for name, row in section["models"].items():
                self.assertEqual(section["n"], row["n"])
                self.assertEqual(section["labels"], {y: sum(r) for y, r in zip(LABELS, row["matrix"])})
                self.assertTrue(all(type(n) is int and n >= 0 for r in row["matrix"] for n in r))
                for key, expected in summary(row["matrix"]).items():
                    if key == "macro_f1":
                        # Float summation differs in Python 3.12 and later.
                        self.assertAlmostEqual(row[key], expected, delta=1e-15, msg=name)
                    else:
                        self.assertEqual(row[key], expected, (name, key))
                if section is DEV["dev"]:
                    continue
                for a, b in zip(zip(*row["matrix"]), zip(*TEST["primary"]["models"][name]["matrix"])):
                    if section is TEST["resampled"]:
                        self.assertTrue(all(i <= j for i, j in zip(a, b)))
                    else:
                        self.assertEqual(sum(a), sum(b))

    def test_paired_differences(self):
        models = TEST["primary"]["models"]
        for name, row in models.items():
            self.assertAlmostEqual(row["delta_vs_tone"], row["macro_f1"] - models["tone"]["macro_f1"])
            lo, hi = row["ci95"]
            self.assertTrue(0 <= lo <= hi <= 1)
            lo, hi = row["delta_ci95"]
            self.assertTrue(-1 <= lo <= hi <= 1)
            counts = row["changes_vs_tone"]
            self.assertGreaterEqual(counts["changed"], counts["fixed"] + counts["lost"])
            self.assertAlmostEqual((row["accuracy"] - models["tone"]["accuracy"]) * row["n"],
                                   counts["fixed"] - counts["lost"])
        self.assertEqual(models["tone"]["delta_ci95"], [0.0, 0.0])

    def test_binary_counts(self):
        data = json.loads((RESULTS / "proxies.json").read_bytes())
        for name, tasks in data.items():
            for task, result in tasks.items():
                tp, fn, fp, tn = (result[k] for k in ("tp", "fn", "fp", "tn"))
                baseline = data["tone"][task]
                self.assertEqual(tp + fn + fp + tn, baseline["n"])
                self.assertEqual(tp + fn, baseline["tp"] + baseline["fn"])
                self.assertEqual(result["n"], baseline["n"])
                self.assertAlmostEqual(result["f1"], 2 * tp / (2 * tp + fp + fn))
                self.assertAlmostEqual(result["precision"], tp / (tp + fp))
                self.assertAlmostEqual(result["recall"], tp / (tp + fn))
