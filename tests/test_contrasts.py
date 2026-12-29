from collections import Counter
import unittest

from benchmarks.contrasts import FAMILIES, bag, models, read_cases, score
from benchmarks.evaluate import read_data
from benchmarks.iac import LOCAL, text_key


class ContrastTests(unittest.TestCase):
    def test_balanced_topics_and_fresh_text(self):
        pairs = read_cases()
        self.assertEqual(Counter(r["family"] for r in pairs), dict.fromkeys(FAMILIES, 6))
        texts = {text_key(r[k]) for r in pairs for k in ("left", "right")}
        self.assertEqual(len(texts), 72)
        self.assertFalse(texts & {text_key(x) for k in LOCAL for _, x in read_data(k)})

    def test_order_blind_bound(self):
        pairs = [r for r in read_cases() if bag(r["left"]) == bag(r["right"])
                 and r["left_label"] != r["right_label"]]
        self.assertEqual(len(pairs), 9)
        for name in ("greedy-154", "greedy-364", "greedy-997", "ridge-word"):
            result = score(pairs, models()[name])
            self.assertEqual(result["all"]["changed"], 0)
            self.assertEqual(result["all"]["passed"], 0)

    def test_pair_pass_requires_both_answers(self):
        pairs = read_cases()
        lookup = {r[k]: r[k + "_label"] for r in pairs for k in ("left", "right")}
        self.assertEqual(score(pairs, lookup.__getitem__)["all"]["passed"], 36)
        self.assertEqual(score(pairs, models()["always-neutral"])["all"]["passed"], 2)
        self.assertEqual(score(pairs, models()["tone"])["all"]["passed"], 8)
