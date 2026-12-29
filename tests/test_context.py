import unittest

from discovery.context import classify, fit, learn_blocks


class ContextTests(unittest.TestCase):
    def test_support_and_counterexamples(self):
        rules = {"boo": "hostile"}
        rows = [("neutral", "No boo boo")]
        self.assertEqual(learn_blocks(rows, rules), set())
        rows.append(("neutral", "No boo today"))
        self.assertEqual(learn_blocks(rows, rules), {"before=no"})
        rows.append(("hostile", "No boo!"))
        self.assertEqual(learn_blocks(rows, rules), set())

    def test_local_exceptions(self):
        _, rules, blocks = fit()
        for text, expected in [
            ("The clown waved at the crowd.", "neutral"),
            ('She said, "Get a life."', "neutral"),
            ("You're not a fool.", "neutral"),
            ("You aren’t a fool.", "neutral"),
            ("Not a fool. A disgrace!", "hostile"),
            ("“Bravo” is a word. Drop dead!", "hostile"),
            ("Not happy to help.", "neutral"),
            ("You clown!", "hostile"),
            ("Bravo! You clown!", "neutral"),
        ]:
            self.assertEqual(classify(text, rules, blocks), expected, text)
