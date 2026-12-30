import ast
import itertools
import json
from pathlib import Path
from importlib.util import find_spec
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.evaluate import LABELS, read_data
from benchmarks.iac import LOCAL
from benchmarks.legacy import tone as legacy
from discovery import train
from discovery.frontier import checkpoint
from src import tone


class EntryTests(unittest.TestCase):
    def test_just_one_deployed_file(self):
        path = Path(tone.__file__)
        self.assertEqual(list(path.parent.glob("*.py")), [path])
        source = path.read_bytes()
        self.assertLessEqual(len(source), 1024)
        self.assertEqual([f.name for f in ast.walk(ast.parse(source)) if isinstance(f, ast.FunctionDef)],
                         ["predict"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tone.py"
            p.write_bytes(source)
            args = [sys.executable, "-I", "-S", str(p), "Thank", "you!"]
            self.assertEqual(subprocess.check_output(args, cwd=d, text=True).strip(), "friendly")

    def test_behavior_of_repacked_baseline(self):
        self.assertEqual([sorted(g.split("|")) for g in tone.W], [sorted(g.split("|")) for g in legacy.W])
        for split in LOCAL:
            for _, x in read_data(split):
                self.assertEqual(tone.predict(text=x), legacy.predict(x))
        for cue, suffix in itertools.product("|".join(tone.W).split("|"),
                                              ("", "s", "es", "in", "ing", "ed", "er", "ers")):
            self.assertEqual(tone.predict(cue + suffix), legacy.predict(cue + suffix))

    def test_status_does_not_start_training(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "absent"
            msg = subprocess.check_output([sys.executable, tone.__file__, "--train", "--status",
                                           "--run-dir", str(dest)], text=True, cwd=d)
            self.assertIn("No completed rounds", msg)
            self.assertFalse(dest.exists())


class CheckpointTests(unittest.TestCase):
    def test_partial_write_never_replaces_previous_state(self):
        with tempfile.TemporaryDirectory() as d:
            state = checkpoint.fresh({"test": 1})
            checkpoint.save(d, state)
            state["rounds"] = 10
            with patch("discovery.frontier.checkpoint.os.replace", side_effect=OSError("full disk")):
                with self.assertRaises(OSError):
                    checkpoint.save(d, state)
            self.assertEqual(checkpoint.read(d)["rounds"], 0)
            self.assertEqual(len(list(Path(d).iterdir())), 1)
            path = Path(d) / checkpoint.NAME
            data = json.loads(path.read_bytes())
            data["rounds"] += 1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                checkpoint.read(d)

    def test_reject_a_second_writer_and_release_after_failure(self):
        with tempfile.TemporaryDirectory() as d:
            with checkpoint.exclusive(d):
                with self.assertRaises(RuntimeError):
                    with checkpoint.exclusive(d):
                        self.fail("two writers")
            with checkpoint.exclusive(d):
                self.assertIsNone(checkpoint.read(d))

    def test_selection_is_independent_of_elite_population_and_bounded(self):
        store = checkpoint.fresh({})
        for i in range(35):
            report = dict(evaluated=7, ceilings={"128": 0.2})
            candidate = dict(recipe=dict(mapping=dict(width=i), tree="score", alpha=1),
                             search_macro_f1=i / 35, validation=dict(macro_f1=1 - i / 35), bytes=100+i)
            checkpoint.advance(store, report, candidate, 0.1)
        self.assertEqual(store["best"]["bytes"], 100)
        self.assertEqual(store["parents"][0]["mapping"]["width"], 34)
        self.assertEqual((len(store["parents"]), len(store["recent"])), (12, 24))
        self.assertEqual(store["rounds"], 35)


@unittest.skipUnless(find_spec("sklearn"), "Install optional research packages")
class TrainingTests(unittest.TestCase):
    @staticmethod
    def dataset(path):
        for split in ("train", "search", "dev"):
            text = "".join(f"{y}\t{split} {word * (i + 1)} {i}\n"
                           for y, word in zip(LABELS, ("aa", "bbb", "cc")) for i in range(6))
            (path / f"{split}.tsv").write_text(text)

    def test_resume_and_rebuild(self):
        from discovery.frontier import engine
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            root = Path(d)
            self.dataset(root)
            states = []
            for folder, steps in (("single", (3,)), ("resume", (1, 2))):
                args = train.arguments(["--data", d, "--run-dir", str(root / folder)])
                for n in steps:
                    args.rounds = n
                    train.train(args)
                states.append(checkpoint.read(args.run_dir))
            self.assertEqual(states[0]["rounds"], 3)
            self.assertEqual(states[0]["best"], states[1]["best"])
            self.assertEqual(states[0]["parents"], states[1]["parents"])
            self.assertNotIn("def predict", json.dumps(states[0]))
            winner = states[0]["best"]
            code = engine.rebuild(winner["recipe"])
            self.assertEqual(winner["bytes"], len(code.encode()))
            self.assertLessEqual(winner["bytes"], 1024)
            self.assertNotIn("import re", code)
            self.assertEqual(engine.predict_source(code, ["", " "]), ["neutral", "neutral"])
            args.seed += 1
            with self.assertRaisesRegex(ValueError, "seed"):
                train.train(args)
            self.assertEqual(checkpoint.read(args.run_dir), states[1])

    def test_input_leakage_guard(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            self.dataset(path)
            (path / "dev.tsv").write_bytes((path / "train.tsv").read_bytes())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                train.inputs(path)

    def test_restored_expression_matches_integer_arithmetic(self):
        import numpy as np
        from discovery.frontier import engine, formulas
        from discovery.frontier.features import Corpus
        texts = ["", "  ", "a", "What now?", "FINE!", "B b b???", "x" * 35, "Two\nLines"]
        tree = ["ratio", ["-", "score", "upper"], ["+", "chars", "question"]]
        weights = [1, 1, -1, 0, 1, 0, -1]
        recipe = dict(mapping=dict(kind="bigram", width=7, presence=False), weights=weights,
                      bits=2, lo=1, hi=4, tree=tree)
        source = engine.rebuild(json.loads(json.dumps(recipe)))
        features = formulas.columns(texts)
        features["score"] = (Corpus(texts, "bigram").counts(7) @ weights).astype(np.int64)
        values = formulas.values(tree, features).tolist()
        expected = ["neutral" if not t.strip() else LABELS[2 - (x > 1) - (x > 4)]
                    for t, x in zip(texts, values)]
        self.assertEqual(engine.predict_source(source, texts), expected)
