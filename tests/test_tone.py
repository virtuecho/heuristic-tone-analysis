import unittest

from benchmarks.evaluate import metrics, read_data
from benchmarks.reference import analyze


class ToneTests(unittest.TestCase):
    def test_tone(self):
        for expected, examples in {
            "friendly": ["THANK YOU!", "Could you please fix this issue?", "I respectfully disagree."],
            "neutral": ["", "I'm sad.", "I disagree.", "displeased", "You aren't an idiot."],
            "hostile": ["Are you stupid?", "You’re useless!", "Please please shut   up."],
        }.items():
            for text in examples:
                with self.subTest(text=text):
                    self.assertEqual(analyze(text)["label"], expected)

    def test_explanation(self):
        self.assertEqual(analyze("Please shut up."), {
            "label": "hostile", "score": -1,
            "evidence": {"courtesy": "please", "attack": "shut up"},
        })

    def test_split(self):
        dev, test = [{x.casefold() for _, x in read_data(s)} for s in ("dev", "test")]
        self.assertTrue(dev.isdisjoint(test))

    def test_metrics(self):
        accuracy, macro = metrics([(k, "neutral") for k in ("friendly", "neutral", "hostile")])
        self.assertAlmostEqual(accuracy, 1 / 3)
        self.assertAlmostEqual(macro, 1 / 6)
