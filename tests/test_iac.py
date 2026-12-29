import math
from pathlib import Path
import tempfile
import unittest

from benchmarks.iac import Response, partition, split, table, text_key


class IACTests(unittest.TestCase):
    def test_thresholds(self):
        for x, expected in [(-5, "hostile"), (-1, "hostile"), (-0.99, "neutral"),
                            (0, "neutral"), (0.99, "neutral"), (1, "friendly"), (5, "friendly")]:
            self.assertEqual(Response("a", "b", "x", x, False).label(), expected)
        self.assertEqual(Response("a", "b", "x", -1, False).label(2), "neutral")
        with self.assertRaises(ValueError):
            Response("a", "b", "x", 0, False).label(0)

    def test_grouping_and_deduplication(self):
        texts = {(str(i), str(j)): f"Text {i} {j}" for i in range(40) for j in range(2)}
        texts["z", "1"] = " Ｔｅｘｔ, 0_0! "
        texts["z", "2"] = "?!"
        ratings = dict.fromkeys(texts, "0")
        ratings["z", "1"] = "-5"
        ratings["z", "3"] = ""
        texts["z", "3"] = "missing"
        flags = dict.fromkeys(texts, "True")
        previous = [text_key("text 0 1")]
        train_dev, counts = partition(texts, ratings, flags, previous)
        self.assertNotIn("test", train_dev)
        all_rows, _ = partition(texts, ratings, flags, previous, include_test=True)
        self.assertEqual(sum(len(rows) for rows in all_rows.values()), 79)
        for name, rows in all_rows.items():
            self.assertTrue(rows)
            for row in rows:
                self.assertTrue(row.resampled)
                self.assertEqual(split(row.discussion), name)
                self.assertEqual(row.rating, 0)
        for reason in ("duplicate", "overlap", "empty", "missing_rating"):
            self.assertEqual(counts[reason], 1)
        self.assertEqual(counts["test"], len(all_rows["test"]))

    def test_corrupt_inputs_are_not_scored(self):
        key = ("3", "k")
        t = {key: "a"}
        for x in [math.nan, math.inf, -6, 6]:
            with self.assertRaises(ValueError):
                partition(t, {key: str(x)}, {key: "False"}, [])
        with self.assertRaises(ValueError):
            partition(t, {}, {key: "True"}, [])
        with self.assertRaises(ValueError):
            partition(t, {key: "0"}, {key: "wrong"}, [])
        with tempfile.TemporaryDirectory() as d:
            Path(d, "qr_meta.csv").write_text("bad")
            with self.assertRaisesRegex(ValueError, "Unexpected IAC"):
                table(d, "qr_meta.csv", "response")

    def test_pinned_overlap_without_the_original_large_archives(self):
        from benchmarks.iac import cached_keys, overlap_digests
        texts = {"a": "Thanks!", "b": "Other", "c": "THANKS"}
        digests = overlap_digests(texts, ["thanks", "", "thanks", "unused"])
        self.assertEqual(len(digests), 1)
        self.assertEqual(cached_keys(texts, digests), {"thanks"})
        with self.assertRaises(ValueError):
            cached_keys(texts, digests * 2)
        with self.assertRaises(ValueError):
            cached_keys(texts, ["not-a-digest"])
