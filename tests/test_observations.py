"""Check the observation studies and parity with the exported standalone predictor."""
from importlib.util import find_spec
import json
from pathlib import Path
import unittest
import zlib

from benchmarks.threeway import summary

ROOT = Path(__file__).resolve().parents[1] / "research"


def study(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


class ObservationResults(unittest.TestCase):
    def test_shared_controls_and_published_metrics(self):
        original = study("order")
        docs = [f.read_text(encoding="utf8").splitlines() for f in ROOT.glob("OBSERVATIONS*.md")]
        for name in ("tokens",):
            trial = study(name)
            self.assertEqual(len(trial["folds"]), 5)
            for old, new in zip(original["folds"], trial["folds"]):
                for key in set(old) & set(new):
                    self.assertEqual(old[key]["sha256"], new[key]["sha256"])
            for key, overall in trial["all"]["models"].items():
                short = trial["short"]["models"][key]
                for result, n in ((overall, 6157), (short, 797)):
                    metrics = summary(result["matrix"])
                    self.assertEqual(metrics["n"], n)
                    for field in ("macro_f1", "accuracy"):
                        self.assertAlmostEqual(result[field], metrics[field])
                size = max(f[key]["bytes"] for f in trial["folds"])
                self.assertLessEqual(size, 1024)
                m = short["matrix"]
                self.assertEqual(sum(m[2]), 90)
                row = (f"| {key.removesuffix('-1024')} | {size} | {overall['macro_f1']:.5f} | "
                       f"{overall['accuracy']:.2%} | {short['macro_f1']:.5f} | {m[2][2]} | "
                       f"{m[0][2]+m[1][2]} |")
                for doc in docs:
                    self.assertIn(row, doc)
            for group in ("all", "short"):
                part = trial[group]
                for pair, record in part["paired"].items():
                    a, b = (part["models"][s]["macro_f1"] for s in pair.split(" - "))
                    self.assertAlmostEqual(a-b, record["delta"])

    def test_distinct_id_coverage_keeps_the_same_short_group(self):
        result = study("tokens")
        self.assertEqual(sum(f["splitonce-1024"]["short_hits"]["hostile"] for f in result["folds"]), 90)
        for f in result["folds"]:
            for name, r in f.items():
                if name != "floor-1024":
                    self.assertEqual(r["presence"], name.endswith("once-1024"))
                    self.assertTrue(r["scores_api"])


@unittest.skipUnless(find_spec("sklearn"), "Install the optional training environment")
class ObservationTests(unittest.TestCase):
    def test_split_and_presence_use_ids_before_quantization(self):
        from discovery.frontier import features, engine
        texts = ("", "  ", "Go go!", "go!!!!", "go!go?", "GO\tgo", "café go!", "go-"*18)
        ids = sorted({zlib.crc32(w.encode()) % 65536 for w in ("go", "!")})
        for presence in (False, True):
            spec = dict(mapping=dict(kind="split-word", width=65536, presence=presence), axes="pair",
                        book=[[0, 5]+[0]*14, [0, 1]+[0]*14], codes=[[i, 1] for i in ids],
                        scores_api=True, length=1, cuts=[0, 8])
            source = engine.rebuild(spec)
            labels, scores = engine.predict_source(source, texts, with_scores=True)
            self.assertEqual(labels, engine.validation_labels(spec, texts))
            hits = (0, 0, 2, 2, 2, 1, 2, 1) if presence else (0, 0, 3, 5, 3, 2, 2, 18)
            for t, pair, n in zip(texts, scores, hits):
                self.assertEqual(pair, [n*80//(len(t.split())+1), max(0, 8-n*16//(len(t.split())+1))])
        keys = list(features.hashes("ok?!", "split-pair"))
        self.assertEqual([i // 65536 for i in keys], [0, 0, 0, 1, 1])
        self.assertEqual(keys[-1], 65536 + zlib.crc32(b"? !") % 65536)
