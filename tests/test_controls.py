import unittest

from benchmarks.compact import binary
from benchmarks.evaluate import read_data
from benchmarks.iac import LOCAL
from discovery.compact import seeds
from research.rules import ablations, deployed, rule
from benchmarks.legacy import tone


class ControlsTest(unittest.TestCase):
    def test_binary_counts(self):
        result = binary([True, True, False, True], [True, False, True, True])
        self.assertEqual([result[k] for k in ("tp", "fp", "fn", "tn")], [2, 1, 1, 0])
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertEqual(binary([False], [False])["f1"], 0)
        with self.assertRaises(ValueError):
            binary([False], [])

    def test_table_provenance(self):
        start, final = seeds(), deployed()
        self.assertEqual((len(start), len(final)), (54, 88))
        self.assertEqual(start.keys() - final.keys(), {"a fool"})
        self.assertEqual(len(final.keys() - start.keys()), 35)
        for cue in start.keys() & final.keys():
            self.assertEqual(start[cue], final[cue])

    def test_parity_on_all_local_data(self):
        uncompressed = rule(deployed())
        for split in LOCAL:
            for _, message in read_data(split):
                self.assertEqual(uncompressed(message), tone.predict(message))

    def test_isolated_removals(self):
        models = ablations()
        for name, message, original, modified in (
            ("no-quote-mask", 'He wrote “shut up”.', "neutral", "hostile"),
            ("no-negation-mask", "Not an idiot.", "neutral", "hostile"),
            ("no-addressee", "You are stupid.", "hostile", "neutral"),
            ("no-additions", "A fool.", "hostile", "neutral"),
            ("original-seeds", "A fool.", "hostile", "hostile"),
            ("only-additions", "Thanks.", "friendly", "neutral"),
        ):
            with self.subTest(name=name):
                self.assertEqual(tone.predict(message), original)
                self.assertEqual(models[name](message), modified)
