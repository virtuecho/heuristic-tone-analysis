import ast
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmarks.evaluate import read_data
from discovery.compact import match, path, prune, render, search, seeds
from benchmarks.legacy import tone


class CompactTests(unittest.TestCase):
    def test_standalone_budget(self):
        source = Path(tone.__file__).read_bytes()
        self.assertLessEqual(len(source), 1000)
        tree = ast.parse(source)
        self.assertEqual([n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)], ["predict"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "solo.py"
            path.write_bytes(source)
            result = subprocess.check_output(
                [sys.executable, "-I", "-S", str(path), "Please shut up."], cwd=folder
            )
            self.assertEqual(result.strip(), b"hostile")
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_scoring(self):
        for label, texts in {
            "neutral": ["", "I disagree.", "She isn't an idiot.", "displeased",
                        'He said "shut up".', "I am gay.", "I hate this."],
            "friendly": ["THANK YOU!", "Could you please fix this?",
                         "I respectfully disagree.", "You are great!"],
            "hostile": ["Could you please shut up?", "Are you stupid?", "You’re useless!",
                        "Please please shut up.", 'She said “thanks”. Get lost.'],
        }.items():
            for text in texts:
                self.assertEqual(tone.predict(text), label, text)

    def test_weak_signals_and_endings(self):
        for text in ("His draft is ready.", "You wrote a page.", "They hired two clowns.",
                     "That was a stupid bug.", "The assignment is late.", "You might die.",
                     "Did you see the clown?", "That was not very nice."):
            self.assertEqual(tone.predict(text), "neutral", text)
        self.assertEqual(tone.predict("You clowns!"), "hostile")
        self.assertEqual(tone.predict("You are stupid."), "hostile")
        self.assertEqual(tone.predict("You nailed it!"), "friendly")
        self.assertEqual(tone.predict("Those idiots!"), "hostile")

    def test_prune_preserves_conflicting_votes(self):
        weights = {"you": -1, "you nailed it": 3, "could": 3, "could you": 3, "young": 1}
        self.assertEqual(prune(weights), {k: v for k, v in weights.items() if k != "could you"})

    def test_search_keeps_seed_weights_and_respects_budget(self):
        rows = [({"praise"}, "friendly"), ({"abuse"}, "hostile")]
        variants = list(path(rows, local=1, cost=0))
        self.assertEqual(variants[0], seeds())
        self.assertGreater(variants[-1]["praise"], 0)
        self.assertLess(variants[-1]["abuse"], 0)
        with self.assertRaisesRegex(ValueError, "Budget too small"):
            search(rows, rows, budget=1)

    def test_training_and_runtime_agree(self):
        weights = {cue: i - 6 for i, group in enumerate(tone.W) for cue in group.split("|") if cue}
        self.assertEqual(len(weights), sum(len(g.split("|")) for g in tone.W if g))
        self.assertEqual(render(weights).splitlines()[2:], Path(tone.__file__).read_text().splitlines()[2:])
        examples = ["His change", "Are you clowns?", "Hi!", "I never was a fool."]
        for split in ("dev", "test", "challenge", "context_test", "train", "context_train"):
            examples.extend(text for _, text in read_data(split))
        for text in examples:
            n = sum({weights[cue] for cue in match(text, weights.keys())})
            label = "friendly" if n >= 2 else "hostile" if n <= -3 else "neutral"
            self.assertEqual(tone.predict(text), label, text)
