"""Check the aggregate record without data, model fitting or third-party libraries."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

from benchmarks.threeway import LABELS, summary

RESULTS = Path(__file__).resolve().parents[1] / "research/results"
LOCK = (RESULTS / "development.json").read_bytes()
DEV = json.loads(LOCK)
TEST = json.loads((RESULTS / "held-out.json").read_bytes())


class ResultTests(unittest.TestCase):
    def test_vector_studies_share_refits_and_count_complete_programs(self):
        reference = None
        for study in ("vectors", "style", "channels", "separate", "scores", "releases", "joint", "ratings",
                      "coverage", "word-band", "floors", "teachers", "order", "short", "scaling", "states", "subgroup", "rounding"):
            report = json.loads((RESULTS / (study + ".json")).read_bytes())
            self.assertEqual(len(report["folds"]), 5)
            if study in ("vectors", "style", "channels", "separate", "scores", "releases", "joint"):
                refits = [fold["release-refit"]["sha256"] for fold in report["folds"]]
                reference = reference or refits
                self.assertEqual(refits, reference)
            if study == "releases":
                old = json.loads((RESULTS / "scores.json").read_bytes())
                self.assertEqual([f["r677954-1024"] for f in report["folds"]],
                                 [f["separate-1024"] for f in old["folds"]])
            if study in ("teachers", "order", "short", "scaling", "states", "subgroup", "rounding"):
                replay = json.loads((RESULTS / "floors.json").read_bytes())
                for a, b in zip(replay["folds"], report["folds"]):
                    self.assertEqual(a["floor-1024"], b["floor-1024"])
                    for name, model in b.items():
                        self.assertIs(model.get("style", model)["scores_api"], True)
                        if "ids" in model:
                            self.assertEqual(model["joint_rank"], name.endswith("both-1024"))
                            self.assertLessEqual(sum(model["ids"].values()), model["size"])
                            if name.startswith("words"):
                                self.assertEqual(model["ids"]["pairs"] + model["ids"]["both"], 0)
                            if name.startswith("tagged"):
                                self.assertEqual(model["ids"]["both"], 0)
                                self.assertEqual(model["width"], 131072)
            if study == "rounding":
                control = json.loads((RESULTS / "scaling.json").read_bytes())
                for orig, trial in zip(control["folds"], report["folds"]):
                    self.assertEqual(orig["strictfit-1024"], trial["strictfit-1024"])
                    for objective in ("ridge", "score"):
                        info = trial[objective + "round-1024"]["rounding"]
                        self.assertEqual(info["objective"], objective)
                        self.assertLess(info["after"], info["before"])
                        self.assertLessEqual(info["changed"], info["steps"])
                        self.assertLessEqual(info["steps"], 375)
            if study == "subgroup":
                control = json.loads((RESULTS / "states.json").read_bytes())
                for orig, trial in zip(control["folds"], report["folds"]):
                    for name in ("marks", "tagged"):
                        self.assertEqual(orig[name + "-1024"], trial[name + "-1024"])
                        self.assertEqual(trial[name + "quarter-1024"]["short_weight"], .25)
                        self.assertEqual(trial[name + "equal-1024"]["short_weight"], .5)
            if study == "states":
                control = json.loads((RESULTS / "order.json").read_bytes())
                for orig, trial in zip(control["folds"], report["folds"]):
                    self.assertEqual(orig["tagged-1024"]["sha256"], trial["tagged-1024"]["sha256"])
                    for arm, n in (("surface", 8), ("marks", 4), ("brief", 4)):
                        spec = trial[arm + "-1024"]
                        self.assertEqual(spec["state"], arm)
                        self.assertEqual(len(spec["state_codes"]), n)
                        self.assertTrue(all(0 <= k < 16 for k in spec["state_codes"]))
            if study == "scaling":
                for group in ("all", "short"):
                    rows = report[group]["models"]
                    self.assertEqual(rows["strictfit-1024"], rows["floor-1024"])
            if study == "short":
                order = json.loads((RESULTS / "order.json").read_bytes())
                covered = [f["tagged-1024"]["covered_short"] for f in report["folds"]]
                self.assertEqual([sum(col) for col in zip(*covered)], [289, 264, 73])
                for orig, trial in zip(order["folds"], report["folds"]):
                    base = trial["tagged-1024"]
                    self.assertEqual(base["sha256"], orig["tagged-1024"]["sha256"])
                    self.assertGreaterEqual(trial["tunedcuts-1024"]["search"], base["search"])
                    self.assertEqual(trial["halfboth-1024"]["short_cuts"], [int(c/2) for c in base["cuts"]])
            if study in ("joint", "ratings", "coverage", "word-band", "floors"):
                replay = json.loads((RESULTS / "releases.json").read_bytes())
                for a, b in zip(replay["folds"], report["folds"]):
                    current = b["r685742-1024"].copy()
                    if study == "coverage":
                        current.pop("word_nonzero")
                    self.assertEqual(a["r685742-1024"], current)
                    if study == "floors":
                        selected = b["floor-1024"]
                        spec = selected["style"].copy()
                        self.assertIn(spec.pop("minimum", 2), range(2, 12))
                        self.assertEqual(spec, dict(current["style"], scores_api=True))
                        self.assertGreaterEqual(selected["search"], current["search"])
                    if study == "word-band":
                        fixed, selected = b["fixed-1024"], b["wordband-1024"]
                        self.assertEqual(fixed["band"]["gain"], 0)
                        self.assertEqual(fixed["style"], selected["style"])
                        self.assertEqual(selected["style"]["points"], current["style"]["points"])
                        self.assertEqual(selected["style"]["features"], current["style"]["features"])
                        self.assertGreaterEqual(selected["search"], fixed["search"])
            for fold in report["folds"]:
                for name, r in fold.items():
                    if (study == "scores" and name == "separate-1024") or name.startswith("joint"):
                        spec = r["style"]
                        self.assertIs(spec["scores_api"], True)
                        self.assertTrue(set(spec["features"]).isdisjoint(spec["evidence"]["features"]))
                    if not name.startswith("float-"):
                        self.assertLessEqual(r["bytes"], 4096 if name.endswith("-4096") else 1024)
            for group, n in (("all", 6157), ("short", 797)):
                results = report[group]["models"]
                for row in results.values():
                    metrics = summary(row["matrix"])
                    self.assertEqual(metrics["n"], n)
                    for key in ("macro_f1", "accuracy"):
                        self.assertAlmostEqual(metrics[key], row[key])
                for pair, stats in report[group]["paired"].items():
                    a, b = pair.split(" - ")
                    self.assertAlmostEqual(stats["delta"], results[a]["macro_f1"] - results[b]["macro_f1"])

    def test_grouped_frontier_coverage_and_scores(self):
        study = json.loads((RESULTS / "frontier.json").read_bytes())
        folds, scores = study["folds"], study["metrics"]
        self.assertEqual([f["fold"] for f in folds], list(range(5)))
        self.assertEqual(sum(f["sizes"][2] for f in folds), 6157)
        for f in folds:
            self.assertEqual(sum(f["sizes"]), 6157)
            self.assertEqual(f["paired_formulas_each"], 8 * study["trials"])
        for interface, methods in folds[0]["search_frontiers"].items():
            for name in methods:
                curves = [f["search_frontiers"][interface][name] for f in folds]
                for curve in curves:
                    for (a, x), (b, y) in zip(curve, curve[1:]):
                        self.assertTrue(a < b <= 1024 and x < y)
                for cap in study["caps"]:
                    eligible = all(curve and curve[0][0] <= cap for curve in curves)
                    self.assertEqual(eligible, f"{interface}/{cap}/{name}" in scores)
        for row in scores.values():
            expected = summary(row["matrix"])
            self.assertEqual([sum(v) for v in row["matrix"]], [3090, 2322, 745])
            for key in ("macro_f1", "accuracy"):
                self.assertAlmostEqual(row[key], expected[key], delta=5.1e-8)
            for label, value in zip(LABELS, row["f1"]):
                self.assertAlmostEqual(value, expected["by_label"][label]["f1"], delta=5.1e-8)
        for pair, row in study["paired"].items():
            a, b = pair.split(" - ")
            self.assertAlmostEqual(row["delta"], scores[a]["macro_f1"] - scores[b]["macro_f1"], delta=5.1e-8)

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

    @unittest.skipUnless(find_spec("sklearn"), "Install the optional research requirements")
    def test_independent_sklearn_recalculation(self):
        import numpy as np
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        def verify(matrix, metrics):
            # Expand counts only, with no access to individual comments.
            pairs = np.indices(matrix.shape).reshape(2, -1)
            truth, predicted = np.repeat(pairs, matrix.ravel(), axis=1)
            p, r, f, support = precision_recall_fscore_support(
                truth, predicted, labels=range(len(matrix)), average=None, zero_division=0)
            for i, row in metrics.items():
                np.testing.assert_allclose([p[i], r[i], f[i]], [row["precision"], row["recall"], row["f1"]],
                                           rtol=0, atol=1e-14)
                if "support" in row:
                    self.assertEqual(row["support"], support[i])
            return accuracy_score(truth, predicted), f.mean()

        for section in (DEV["dev"], TEST["primary"], TEST["resampled"],
                        TEST["threshold-0.5"], TEST["threshold-2"]):
            for row in section["models"].values():
                by_class = {i: row["by_label"][y] for i, y in enumerate(LABELS)}
                metrics = verify(np.array(row["matrix"]), by_class)
                np.testing.assert_allclose(metrics, [row["accuracy"], row["macro_f1"]], rtol=0, atol=1e-14)
        proxies = json.loads((RESULTS / "proxies.json").read_bytes())
        transfer = json.loads((RESULTS / "transfer.json").read_bytes())["scores"]
        for group in [*proxies.values(), *(section["models"] for section in transfer.values())]:
            for row in group.values():
                verify(np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]]), {1: row})
