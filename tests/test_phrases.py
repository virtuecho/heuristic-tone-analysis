import unittest

from discovery.phrases import learn, predict, read_data


class PhraseTests(unittest.TestCase):
    def test_repeated_expression(self):
        rows = [("friendly", "So nice!"), ("friendly", "SO nice of you.")]
        self.assertEqual(learn(rows), {"so nice": "friendly"})
        self.assertEqual(learn(rows + [("neutral", "So nice")]), {})

    def test_repetition_in_one_message_is_insufficient(self):
        self.assertEqual(learn([("hostile", "Boo boo boo!")]), {})

    def test_fallback(self):
        rules = {"bravo": "friendly", "get a life": "hostile"}
        for text, label in [("Bravo!", "friendly"), ("Get a life.", "hostile"),
                            ("Bravo, get a life.", "neutral"), ("Get. A life.", "neutral"),
                            ("Bravo, shut up!", "hostile")]:
            self.assertEqual(predict(text, rules), label)

    def test_distinct_examples(self):
        seen = set()
        for split in ("train", "dev", "test", "challenge", "context_train", "context_test"):
            for _, text in read_data(split):
                key = text.casefold().strip(".!?")
                self.assertNotIn(key, seen)
                seen.add(key)
