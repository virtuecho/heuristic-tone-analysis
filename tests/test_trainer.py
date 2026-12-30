import ast
from concurrent.futures import Future
from contextlib import ExitStack, redirect_stderr
from hashlib import sha256
import io
import json
from pathlib import Path
from importlib.util import find_spec
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from benchmarks import contrasts, threeway
from benchmarks.evaluate import LABELS, read_data
from benchmarks.iac import FILES, LOCAL
from benchmarks.legacy import tone as legacy
from discovery import train
from discovery.frontier import checkpoint
from src import tone


class EntryTests(unittest.TestCase):
    def test_workers_follow_available_cpus_and_allow_a_smaller_limit(self):
        for cpus in (1, 2, 8, 32, 128):
            with patch.object(train.os, "process_cpu_count", return_value=cpus, create=True), \
                    patch.object(train.os, "sched_getaffinity", return_value=set(range(128)), create=True):
                self.assertEqual(train.arguments([]).workers, cpus)
        with patch.object(train.os, "process_cpu_count", return_value=32, create=True), \
                patch.object(train.os, "sched_getaffinity", return_value={2, 5}, create=True):
            self.assertEqual(train.arguments([]).workers, 2)
            self.assertEqual(train.arguments(["--workers", "1"]).workers, 1)
        for invalid in ("0", "-1", "1.5"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                train.arguments(["--workers", invalid])

    def test_large_windows_hosts_use_all_slots(self):
        pools = [Mock() for _ in range(3)]
        with patch.object(train.sys, "platform", "win32"), \
                patch.object(train, "ProcessPoolExecutor", side_effect=pools) as build, ExitStack() as stack:
            slots = train.worker_slots(stack, 128, ())
            self.assertEqual([call.args[0] for call in build.call_args_list], [61, 61, 6])
            self.assertEqual([next(slots) for _ in range(128)].count(pools[-1]), 6)
        for pool in pools:
            pool.shutdown.assert_called_once_with(cancel_futures=True)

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
            for message, label in (("Thanks!", "friendly"), ("Can we meet tomorrow?", "neutral"),
                                   ("I hope you fail.", "hostile"), ("", "neutral")):
                args = [sys.executable, "-I", "-S", str(p), *message.split()]
                self.assertEqual(subprocess.check_output(args, cwd=d, text=True).strip(), label)

    def test_round_25789_numeric_predictor(self):
        self.assertEqual(len(tone.W), 424)
        self.assertEqual(sha256(tone.W).hexdigest(),
                         "247153d9dfb027bfba81f88926ba60759477ba0068144a38c6818d759663b4d4")
        # Synthetic strings hit each cut and the integer immediately above it.
        boundaries = {"mxyoefwgckns????": -10374, "yougdelzst???????": -10373,
                      "jmvelifdrzpa?????": 2847, "kjyphce??": 2848}
        texts = ["", " \t\n", "a", " café! ", "Hi\nTHERE", "abc" * 200, *boundaries]
        texts.extend(x for split in LOCAL for _, x in read_data(split))
        for text in texts:
            clean = text.strip()
            data = clean.lower().encode("utf8")
            buckets = [(31 * data[i - 1] + data[i]) % 424 for i in range(1, len(data))]
            total = sum(tone.W[i] for i in buckets) - 127 * len(buckets)
            upper = sum(1 for c in clean if c.isupper())
            per_word = 16 * total // (1 + len(clean.split()) + clean.count("?"))
            score = per_word * (len(set(clean)) + upper)
            if text in boundaries:
                self.assertEqual(score, boundaries[text])
            expected = "hostile" if score <= -10374 else "neutral" if score <= 2847 else "friendly"
            self.assertEqual(tone.predict(text=text), expected, text)

    def test_published_diagnostics(self):
        pairs = contrasts.read_cases()
        rows = [r for split in threeway.REGRESSION for r in read_data(split)]
        for fn, f1, passed in ((legacy.predict, 0.8219, 8), (tone.predict, 0.3813, 2)):
            matrix = threeway.confusion([y for y, _ in rows], [fn(x) for _, x in rows])
            self.assertEqual(round(threeway.summary(matrix)["macro_f1"], 4), f1)
            self.assertEqual(contrasts.score(pairs, fn)["all"]["passed"], passed)

    def test_status_does_not_start_training(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "absent"
            msg = subprocess.check_output([sys.executable, tone.__file__, "--train", "--status",
                                           "--run-dir", str(dest)], text=True, cwd=d)
            self.assertIn("No completed rounds", msg)
            self.assertFalse(dest.exists())


class CheckpointTests(unittest.TestCase):
    def test_retry_windows_checkpoint_contention(self):
        for code in (5, 32):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as d:
                state = checkpoint.fresh({})
                checkpoint.save(d, state)
                state["rounds"] = 1
                busy = PermissionError("busy")
                busy.winerror = code
                replace = checkpoint.os.replace
                with patch.object(checkpoint.os, "replace", side_effect=[busy, busy, unittest.mock.DEFAULT],
                                  wraps=replace), patch.object(checkpoint.time, "sleep") as sleep:
                    checkpoint.save(d, state)
                self.assertEqual(sleep.call_count, 2)
                self.assertEqual(checkpoint.read(d)["rounds"], 1)
                self.assertEqual(list(Path(d).iterdir()), [Path(d) / checkpoint.NAME])

    def test_persistent_denial_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            state = checkpoint.fresh({})
            checkpoint.save(d, state)
            state["rounds"] = 1
            busy = PermissionError("busy")
            busy.winerror = 5
            with patch.object(checkpoint.os, "replace", side_effect=busy), \
                    patch.object(checkpoint.time, "sleep") as sleep:
                with self.assertRaises(PermissionError):
                    checkpoint.save(d, state)
            self.assertGreater(sleep.call_count, 0)
            self.assertEqual(checkpoint.read(d)["rounds"], 0)
            self.assertEqual(list(Path(d).iterdir()), [Path(d) / checkpoint.NAME])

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
    def test_failed_winner_check_preserves_last_saved_round(self):
        from discovery.frontier import engine

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            folder = Path(d)
            state = checkpoint.fresh({})
            checkpoint.save(folder, state)
            original = (folder / checkpoint.NAME).read_bytes()
            args = train.arguments(["--run-dir", d, "--rounds", "1"])
            candidate = dict(round=1, recipe=dict(mapping={}, tree="score", alpha=1), bytes=300,
                             search_macro_f1=0.4, validation=dict(macro_f1=0.3))
            report = dict(evaluated=1, ceilings={})
            with patch.object(engine, "generation", return_value=(report, candidate)), \
                    patch.object(engine, "verify_winner", side_effect=RuntimeError("mismatch")), \
                    self.assertRaisesRegex(RuntimeError, "mismatch"):
                train.search(args, ([], [], []), state)
            self.assertEqual((folder / checkpoint.NAME).read_bytes(), original)

    def test_discard_lookahead_after_parent_change(self):
        # Even finished jobs on the old population must not enter the checkpoint.
        submitted = []

        def submit(worker, index, seed, parents):
            submitted.append((index, len(parents)))
            report = dict(evaluated=1, ceilings={}, population=len(parents))
            candidate = None
            if index == 2:
                candidate = dict(round=index + 1, recipe=dict(mapping={}, tree="score", alpha=1), bytes=300,
                                 search_macro_f1=0.4, validation=dict(macro_f1=0.3))
            future = Future()
            future.set_result((report, candidate))
            return future

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"), \
                patch.object(train, "ProcessPoolExecutor") as pool, \
                patch("discovery.frontier.engine.verify_winner") as verify:
            args = train.arguments(["--workers", "3", "--rounds", "7", "--run-dir", d])
            pool.return_value.submit.side_effect = submit
            train.search(args, ([], [], []), checkpoint.fresh({}))
            verify.assert_called_once()
            state = checkpoint.read(d)
        self.assertIn((3, 0), submitted)
        self.assertIn((3, 1), submitted)
        self.assertEqual(max(i for i, _ in submitted), 6)
        self.assertEqual(state["evaluated"], 7)
        self.assertEqual([r["population"] for r in state["recent"]], [0, 0, 0, 1, 1, 1, 1])

    def test_reproduce_release_from_public_data(self):
        """Check the published fit and scores without a private checkpoint or test data."""
        import numpy as np
        from discovery.frontier import encoding, features, formulas, linear, pareto
        from research.estimates import bootstrap

        data = train.HOME / "data"
        if (data / "train.tsv").exists() or not all((data / f).is_file() for f in FILES):
            self.skipTest("Run --train --setup to cache the public IAC files")
        fit, search, dev = train.inputs(data)
        texts = [r.text for r in fit + search + dev]
        corpus = features.Corpus(texts, "bigram")
        fit_labels = linear.targets(fit)

        def refit(width, alpha, clip):
            counts = corpus.counts(width)
            coefficients = linear.fit_ridge(counts[:len(fit)], fit_labels, False, alpha)
            weights = encoding.quantize(coefficients, 8, clip)
            return weights, (counts[len(fit):] @ weights).astype(np.int64)

        texts = texts[len(fit):]
        stats = formulas.columns(texts)
        n = len(search)
        dev_labels = [r.label() for r in dev]
        self.assertEqual(threeway.confusion(dev_labels, [legacy.predict(r.text) for r in dev]),
                         [[181, 811, 7], [121, 628, 40], [44, 216, 16]])
        search_labels = linear.targets(search)

        def verify_formula(scores, tree, expected):
            # Recalibrate on search only, keeping the learned table fixed.
            signal = formulas.values(tree, dict(stats, score=scores))
            f1, lo, hi = max(pareto.decision_cuts(signal[:n], search_labels))
            predicted = [LABELS[2 - int(s > lo) - int(s > hi)] for s in signal]
            matrix = threeway.confusion(dev_labels, predicted[n:])
            self.assertEqual(round(threeway.summary(matrix)["macro_f1"], 4), expected)
            return (round(f1, 4), lo, hi), predicted

        # Refit the previous release in memory without shipping another predictor.
        _, prior = refit(361, 338.79246, 1.0)
        verify_formula(prior, "score", 0.4431)
        verify_formula(prior, ("ratio", "score", "words"), 0.4614)
        result, previous = verify_formula(prior, ("ratio", "score", ("-", "words", "upper")), 0.4633)
        self.assertEqual(result, (0.4604, -248, 16))
        self.assertEqual(threeway.confusion(dev_labels, previous[n:]),
                         [[611, 326, 62], [312, 360, 117], [57, 131, 88]])

        weights, current = refit(424, 2048, 0.8739310134954583)
        self.assertEqual((weights.astype(int) + 127).tolist(), list(tone.W))
        length = ("+", "question", "words")
        scale = ("+", "unique", "upper")
        verify_formula(current, "score", 0.4510)
        verify_formula(current, ("ratio", "score", "words"), 0.4695)
        verify_formula(current, ("*", ("ratio", "score", "words"), scale), 0.4702)
        tree = ("*", ("ratio", "score", length), scale)
        result, labels = verify_formula(current, tree, 0.4728)
        self.assertEqual(result, (0.4789, -10374, 2847))
        self.assertEqual(labels, [tone.predict(text) for text in texts])
        self.assertEqual(threeway.confusion(dev_labels, labels[n:]),
                         [[609, 292, 98], [298, 339, 152], [62, 101, 113]])
        changes = list(zip(previous[n:], labels[n:], dev_labels))
        self.assertEqual(sum(old != y == new for old, new, y in changes), 215)
        self.assertEqual(sum(old == y != new for old, new, y in changes), 213)
        samples = bootstrap([r.discussion for r in dev], dev_labels,
                            {"old": previous[n:], "new": labels[n:]})
        bounds = np.percentile(samples["new"] - samples["old"], [2.5, 97.5])
        self.assertEqual(bounds.round(4).tolist(), [-0.0129, 0.0321])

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
            for folder, steps in (("serial", [(1, 6)]), ("resume", [(2, 4), (1, 2)])):
                for workers, rounds in steps:
                    args = train.arguments(["--data", d, "--run-dir", str(root / folder),
                                            "--workers", str(workers), "--rounds", str(rounds)])
                    train.train(args)
                states.append(checkpoint.read(args.run_dir))
            self.assertEqual(states[0]["rounds"], 6)
            for key in states[0].keys() - {"saved_utc", "seconds"}:
                self.assertEqual(states[0][key], states[1][key], key)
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
            for file in path.glob("*.tsv"):
                text = file.read_text().replace("\n", "\r\n")
                file.write_bytes(text.encode("utf-8-sig"))
            self.assertEqual([len(rows) for rows in train.inputs(path)], [18, 18, 18])
            (path / "dev.tsv").write_bytes((path / "train.tsv").read_bytes())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                train.inputs(path)

    def test_bulk_hashes_and_validation_match_standalone_code(self):
        from discovery.frontier import engine, features
        texts = ("", "z", "  ", "ab", "", "Hi? OK", "café", "a\nB", "abc" * 500, "")
        for kind in ("byte", "letter", "bigram", "trigram"):
            corpus = features.Corpus(texts, kind)
            for i, text in enumerate(texts):
                start, end = corpus.offsets[i:i+2]
                self.assertEqual(corpus.ids[start:end].tolist(), list(features.hashes(text, kind)))
            recipe = dict(mapping=dict(kind=kind, width=7, presence=False), bits=8,
                          weights=[4, 0, -2, -5, 0, 1, -1], lo=1, hi=4,
                          tree=["ratio", "score", ["+", "words", "upper"]])
            self.assertEqual(engine.validation_labels(recipe, texts),
                             engine.predict_source(engine.rebuild(recipe), texts))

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
