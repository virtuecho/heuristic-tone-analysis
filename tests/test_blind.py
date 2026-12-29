import json
from pathlib import Path
import tempfile
import unittest

from research import blind


class BlindTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.items = {"ab": "Hello!", "cd": "A </script> tag.", "ef": "Text."}
        self.batch = "mock"
        self.paths = [self.root / (k + ".json") for k in blind.READERS]
        for i, (name, path) in enumerate(zip(blind.READERS, self.paths)):
            labels = {"ab": "friendly", "cd": ("neutral" if i else "unclear"),
                      "ef": ("unclear", "hostile", "neutral")[i]}
            path.write_text(json.dumps(dict(reader=name, batch=self.batch, labels=labels)))

    def test_vote_counts_and_abstention(self):
        report = blind.evaluate(self.items, self.batch, self.paths)
        self.assertEqual(report["majority"]["labels"], {"friendly": 1, "neutral": 1})
        self.assertEqual(report["unanimous"]["n"], 1)
        self.assertEqual(report["excluded"], 1)
        self.assertAlmostEqual(report["pair_agreement_including_unclear"], 4 / 9)
        self.assertNotIn("Hello!", json.dumps(report))

    def test_malformed_returns(self):
        def check(paths):
            with self.assertRaises(ValueError):
                blind.evaluate(self.items, self.batch, paths)
        check(self.paths[:2])
        check(self.paths[:2] + self.paths[:1])
        path = self.paths[0]
        answers = json.loads(path.read_text())
        for patch in ({"batch": "wrong"}, {"reader": "X"}, {"labels": {}},
                      {"labels": {k: "other" for k in self.items}}):
            path.write_text(json.dumps({**answers, **patch}))
            check(self.paths)
        path.write_text('{"reader":"A","reader":"C"}')
        check(self.paths)

    def test_forms_embed_only_safe_text(self):
        dest = self.root / "sheets"
        blind.sheets(self.items, self.batch, dest)
        self.assertEqual(len(list(dest.glob("*.html"))), 3)
        for path in dest.glob("*.html"):
            page = path.read_text()
            self.assertNotIn("A </script> tag.", page)
            self.assertIn(r"A \u003c/script> tag.", page)
            self.assertIn("textContent=text", page)
        with self.assertRaises(FileExistsError):
            blind.sheets(self.items, self.batch, dest)

    def test_reproducible_selection(self):
        pool = {word: word for word in ("test", "five", "two")}
        items, manifest = blind.select(pool, [blind.digest("test")], size=2)
        reverse = dict(reversed(list(pool.items())))
        self.assertEqual((items, manifest), blind.select(reverse, [blind.digest("test")], size=2))
        self.assertEqual(set(items.values()), {"five", "two"})
