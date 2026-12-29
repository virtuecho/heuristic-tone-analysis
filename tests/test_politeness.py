import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.evaluate import metrics
from benchmarks.politeness import BANDS, key, read_archive, split
from benchmarks.transfer import partitions
from discovery.politeness import calibrate, candidates
from src.politeness import DEFAULT_MODEL, band, explain, features, predict


class PolitenessTests(unittest.TestCase):
    def test_pinned_archive(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wikipedia-politeness-corpus.zip"
            path.write_bytes(b"wrong version")
            with self.assertRaisesRegex(ValueError, "Unexpected archive"):
                list(read_archive(directory, "wikipedia"))

    def test_split_groups_equivalent_requests(self):
        rows = [("YOU’RE  here?", 1), ("you're here?", 0)]
        *groups, seen = split(rows)
        self.assertIn(rows, groups)
        self.assertEqual(seen, {key(rows[0][0])})

    def test_transfer_groups(self):
        rows = [(f"Message {i}", i % 3 - 1) for i in range(100)] + [("MESSAGE  1", 1)]
        evaluated = []
        for train, dev, test in partitions(rows):
            evaluated.extend(test)
            self.assertCountEqual(train + dev + test, rows)
            a, b, c = [{key(x) for x, _ in group} for group in (train, dev, test)]
            self.assertFalse((a & b) | (b & c) | (c & a))
        self.assertCountEqual(evaluated, rows)

    def test_cues(self):
        cues = features("Why don’t you?")
        self.assertTrue({"^ why", "why don't you", "you ? $"} <= cues)
        self.assertNotIn("why you", cues)

    def test_calibration_matches_inference(self):
        rows = [(-175, -1), (-100, 0), (-100, -1), (0, 0), (250, 1), (300, 1)]
        macro, cuts = calibrate(rows)
        _, expected = metrics((BANDS[y], BANDS[band(x, cuts)]) for x, y in rows)
        self.assertAlmostEqual(macro, expected)
        self.assertEqual([band(t, cuts) for t in cuts], [0, 0])

    def test_discovery_uses_repeated_cues_only(self):
        rows = [("marvelous", 1), ("dreadful", -1)] * 6 + [("unique", 1)]
        weights = next(candidates(rows))
        self.assertFalse(any("unique" in cue for cue in weights))
        model = {"weights": weights, "thresholds": [-50, 50]}
        self.assertEqual(predict("marvelous", model), 1)
        self.assertEqual(predict("dreadful", model), -1)

    def test_exported_model(self):
        model = json.loads(DEFAULT_MODEL.read_text(encoding="utf8"))
        for text, expected in [("Could you help me?", 1), ("What time is it?", 0),
                               ("Why would you say that?", -1)]:
            result = explain(text, model)
            self.assertEqual(predict(text, model), expected)
            self.assertEqual(result["score"], sum(result["evidence"].values()))
            self.assertEqual(band(result["score"], result["thresholds"]), expected)
