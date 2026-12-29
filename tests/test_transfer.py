import unittest

from benchmarks.iac import overlap_digests
from benchmarks.ucc import Comment, screen
from research.transfer import compare


class TransferTests(unittest.TestCase):
    def test_screens_before_using_ratings(self):
        rows = [{"_unit_id": str(i), "comment": text, "hostile": hostile, "sarcastic": "0",
                 "hostile:confidence": "0.9"}
                for i, (text, hostile) in enumerate((("A", "0"), ("B", "1"), ("a?", "1"),
                                                     ("", "0"), ("C", "1")))]
        overlap = overlap_digests({"b": "B"}, ["b"])
        comments, counts = screen(rows, overlap)
        self.assertEqual(counts, dict(total=5, used=2, overlap=1, empty=1, duplicate=1))
        self.assertEqual([r.hostile for r in comments], [False, True])
        for field, value in (("hostile", ""), ("sarcastic", "yes"), ("hostile:confidence", "nan")):
            with self.assertRaises(ValueError):
                screen([{**rows[0], field: value}], [])

    def test_partition_and_positive_label(self):
        rows = [Comment("x", True, True, 0.80), Comment("y", True, False, 0.79),
                Comment("z", False, True, 0.90)]
        result = compare(rows, {"example": ["hostile", "neutral", "friendly"]})
        self.assertEqual(result["all"]["models"]["example"]["recall"], 0.5)
        self.assertEqual(result["confidence-0.8"]["models"]["example"]["f1"], 1)
        self.assertEqual(result["not-sarcastic"]["models"]["example"]["fn"], 1)
        self.assertEqual(result["sarcastic"]["n"], 2)
        self.assertEqual(result["all"]["models"]["always-hostile"]["fp"], 1)
        with self.assertRaises(ValueError):
            compare(rows, {"example": ["hostile"]})

    def test_published_subsets(self):
        from hashlib import sha256
        import json
        from benchmarks import ucc
        from research.transfer import FREEZE
        report = json.loads(FREEZE.with_name("transfer.json").read_bytes())
        self.assertEqual(report["source_sha256"], ucc.CHECKSUM)
        self.assertEqual(report["freeze_sha256"], sha256(FREEZE.read_bytes()).hexdigest())
        self.assertEqual(report["manifest_sha256"], sha256(ucc.OVERLAP.read_bytes()).hexdigest())
        scores = report["scores"]
        keys = ("tp", "fp", "fn", "tn")
        expected = json.loads(FREEZE.read_bytes())["prediction_sha256"].keys() | {
            "always-hostile", "reference-attack"}
        for section in scores.values():
            self.assertEqual(set(section["models"]), expected)
            for name, row in section["models"].items():
                self.assertEqual(section["n"], sum(row[k] for k in keys))
                self.assertEqual(section["hostile"], row["tp"] + row["fn"])
                denom = 2 * row["tp"] + row["fp"] + row["fn"]
                self.assertAlmostEqual(row["f1"], 2 * row["tp"] / denom)
                for key in keys:
                    self.assertLessEqual(row[key], scores["all"]["models"][name][key])
        for name, row in scores["all"]["models"].items():
            for key in keys:
                self.assertEqual(row[key], sum(scores[s]["models"][name][key]
                                               for s in ("sarcastic", "not-sarcastic")))
