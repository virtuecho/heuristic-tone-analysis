import ast
from concurrent.futures import Future
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from importlib.util import find_spec
import random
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
            for message, label in (("Great job.", "friendly"), ("Can we meet tomorrow?", "neutral"),
                                   ("You are an idiot!", "hostile"), ("", "neutral")):
                args = [sys.executable, "-I", "-S", str(p), *message.split()]
                self.assertEqual(subprocess.check_output(args, cwd=d, text=True).strip(), label)

    def test_length_floor_numeric_predictor(self):
        import zlib
        self.assertEqual(len(Path(tone.__file__).read_bytes()), 971)
        self.assertEqual(sha256(Path(tone.__file__).read_bytes()).hexdigest(),
                         "3c6638a6868d81c8e7235e4cab4f20da6b05e5e771b04427df714d49a7d4b3d6")
        self.assertEqual((len(tone.W), len(tone.R)), (375, 24))
        weights = [byte - 7 for byte in tone.W]
        self.assertEqual(sum(w != 0 for w in weights), 216)
        boundaries = {"see this see to is me how see you we see be": -69,
                      "to am I see you I so am an how it and now he this it so you": -68,
                      "this an am and see we to me me I be it to": 22,
                      "you see it and and we see an it is me I I see we am it to": 23}
        texts = ["", " \t\n", "a", "ab", " café! ", "Hi\nTHERE?!", "abc" * 200, *boundaries,
                 "(Idiot!)", "Idiot idiot", "I AGREE with you.", "Thank you!"]
        texts.extend(x for split in LOCAL for _, x in read_data(split))
        texts.extend(f"  {first} {tail}  " for first in ("test", "Test") for tail in ("", "!", "3", "3!"))
        for text in texts:
            clean = text.strip().lower()
            data = clean.encode("utf8")
            trigrams = sum(weights[((31 * a + b) * 31 + c) % 375]
                           for a, b, c in zip(data, data[1:], data[2:]))
            words = clean.split()
            ids = [zlib.crc32(w.strip(".,;:'?!()[]\"-").encode()) & 65535 for w in words]
            total = 4 * trigrams + sum(tone.R.get(i, 0) for i in ids)
            score = 16 * total // max(5, 1 + len(words))
            if text in boundaries:
                self.assertEqual(score, boundaries[text])
            # Use the equivalent two boundaries instead of the deployed arithmetic.
            centers = {(False, False): -23, (True, False): -3, (False, True): -39, (True, True): -11}
            center = centers["!" in text, any(c.isdigit() for c in text)]
            half = 45 if text.strip()[:1].isupper() else 40
            expected = "hostile" if score < center-half else "friendly" if score > center+half else "neutral"
            self.assertEqual(tone.predict(text=text), expected, text)
            self.assertEqual(tone.predict(text=text, scores=True), (2*(score-center), 2*half))

    def test_scores_show_an_independent_change_in_neutral_width(self):
        self.assertEqual(tone.predict("that seems good to me.", scores=True), (88, 80))
        self.assertEqual(tone.predict("That seems good to me.", scores=True), (88, 90))
        self.assertEqual(tone.predict("that seems good to me."), "friendly")
        self.assertEqual(tone.predict("That seems good to me."), "neutral")
        # The minimum denominator now moves both versions inside the band.
        self.assertEqual(tone.predict("please", scores=True), (-6, 80))
        self.assertEqual(tone.predict("Please", scores=True), (-6, 90))
        self.assertEqual(tone.predict("please"), "neutral")
        self.assertEqual(tone.predict("Please"), "neutral")

    def test_published_diagnostics(self):
        pairs = contrasts.read_cases()
        rows = [r for split in threeway.REGRESSION for r in read_data(split)]
        for fn, f1, passed in ((legacy.predict, 0.8219, 8), (tone.predict, 0.5193, 6)):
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

    def test_review_cannot_be_combined_with_writing_modes(self):
        for options in (["--setup"], ["--status"], ["--rounds", "1"], ["--minutes", "1"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                train.arguments(["--review", *options])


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

    def test_previous_frontier_is_kept_separate_on_resume(self):
        with tempfile.TemporaryDirectory() as d:
            state = checkpoint.fresh({"seed": 17})
            del state["frontier_from_round"]
            state.update(version=1, rounds=110, frontier={"154": 0.42, "1024": 0.51},
                         best={"round": 90}, improvements=4)
            checkpoint.save(d, state)
            before = (Path(d) / checkpoint.NAME).read_bytes()
            resumed = checkpoint.read(d)
            self.assertEqual(resumed["version"], 1)
            for score in (0.44, 0.45):
                checkpoint.advance(resumed, dict(ceilings={"1024": score}, evaluated=4), None, 0.1)
            self.assertEqual((Path(d) / checkpoint.NAME).read_bytes(), before)
            self.assertEqual(resumed["legacy_kernel_frontier"], state["frontier"])
            self.assertEqual(resumed["frontier"], {"1024": 0.45})
            self.assertEqual(resumed["frontier_from_round"], 111)
            self.assertEqual(resumed["version"], checkpoint.FORMAT)
            self.assertEqual(resumed["best"], state["best"])
            self.assertEqual(resumed["improvements"], 4)

    def test_method_summary_tracks_only_feasible_round_scores(self):
        state = checkpoint.fresh({})
        state["rounds"] = 25
        for i, value in enumerate((None, 0.5, 0.25, 0.5)):
            report = dict(mode="dense", evaluated=7, ceilings={})
            candidate = None if value is None else dict(
                recipe=dict(mapping={"kind": "trigram", "width": 321}, tree="score", alpha=1),
                round=26+i, search_macro_f1=0.4, bytes=600-i, sha256="different",
                validation=dict(macro_f1=value, matrix=[[1, 2, 3], [4, 5, 6], [1, 1, 8]]))
            checkpoint.advance(state, report, candidate, 0.1)
        self.assertEqual(state["methods_from_round"], 26)
        self.assertEqual(state["methods"]["dense"], dict(rounds=4, feasible=3, total_f1=1.25,
                                                          best=0.5, bytes=597, best_round=29))
        self.assertEqual(state["parents"][0]["score"], 0.4)
        with tempfile.TemporaryDirectory() as d:
            checkpoint.save(d, state)
            msg = subprocess.check_output([sys.executable, "-S", tone.__file__, "--train", "--status",
                                           "--run-dir", d], text=True, cwd=d)
            self.assertIn("matches_src_tone_py=false", msg)
            self.assertIn("floor_refit_round=32 rounds_until_refit=3", msg)
            self.assertIn("validation_accuracy=0.45161 validation_correct=14/31", msg)
            self.assertIn("validation_hostile_found=8/10 false_alarms=9", msg)
            self.assertIn("dense feasible=3/4 mean_macro_f1=0.41667", msg)


@unittest.skipUnless(find_spec("sklearn"), "Install optional research packages")
class TrainingTests(unittest.TestCase):
    def test_reused_fit_is_isolated_and_keyed_by_both_labeled_splits(self):
        from dataclasses import replace
        from discovery.frontier import engine

        with tempfile.TemporaryDirectory() as d:
            self.dataset(Path(d))
            fit, search, _ = train.inputs(Path(d))
        engine._fixed_tables.cache_clear()
        self.addCleanup(engine._fixed_tables.cache_clear)

        def run():
            _, _, _, front = engine.style_round(0, random.Random(0), fit, search)
            return front.at(front.limit)

        first = run()
        original = first.params["weights"][0]
        first.params["weights"][0] = 999
        self.assertEqual(run().params["weights"][0], original)
        for rows in (fit, search):
            rows[0] = replace(rows[0], rating=-rows[0].rating)
            run()
        info = engine._fixed_tables.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize), (1, 3, 1))

    def test_report_measures_whole_program_at_each_ceiling(self):
        from discovery.frontier import engine, pareto
        with tempfile.TemporaryDirectory() as d:
            self.dataset(Path(d))
            fit, search, dev = train.inputs(Path(d))
            rng = random.Random("tone-v1:3:0")
            mapping, alpha = engine.proposal(0, [], rng)
            frontier, count = engine.explore(mapping, alpha, fit, search, rng, trials=4)
            with patch.object(engine, "explore", return_value=(frontier, count)):
                report, winner = engine.generation(0, 3, [], fit, search, dev, trials=4)
            expected = {}
            for p in frontier.points():
                size = len(engine.release(p.source).encode())
                for cap in pareto.CAPS:
                    if size <= cap:
                        expected[str(cap)] = round(p.score, 8)
            self.assertEqual(report["ceilings"], expected)
            self.assertNotIn("256", expected)
            self.assertEqual(expected["1024"], round(winner["search_macro_f1"], 8))
            p = frontier.at(1024 - engine.RELEASE_COST)
            self.assertEqual(engine.predict_source(engine.inference(p.source), ["", "example"]),
                             engine.predict_source(engine.release(p.source), ["", "example"]))

    def test_full_winner_check_detects_an_unsampled_error_and_falls_back_on_overflow(self):
        from discovery.frontier import engine
        texts = tuple(f"row {i}" for i in range(64))
        expected = ["neutral"] * 64
        def export(source, rows, *, with_scores=False):
            labels = ["hostile" if t == texts[1] else "neutral" for t in rows]
            return [labels, None] if with_scores else labels

        with (patch.object(engine, "predict_source", side_effect=export) as check,
              patch.object(engine, "validation_labels", return_value=expected) as batch):
            self.assertEqual(engine.checked_predictions("", {}, texts), (expected, None))
            self.assertEqual(len(check.call_args.args[1]), 34)
            with self.assertRaisesRegex(RuntimeError, "batch predictions"):
                engine.checked_predictions("", {}, texts, full=True)
            batch.return_value = None
            actual, _ = engine.checked_predictions("", {}, texts)
            self.assertEqual(len(actual), 64)
            self.assertEqual(actual[1], "hostile")
            self.assertEqual(check.call_args.args[1][-2:], ["", "   "])

    def test_winner_check_verifies_search_score_before_saving(self):
        from discovery.frontier import engine
        with tempfile.TemporaryDirectory() as d:
            self.dataset(Path(d))
            fit, search, dev = train.inputs(Path(d))
            _, candidate = engine.generation(9, 7, [], fit, search, dev)
            labels, pairs = engine.verify_winner(candidate, dev, search=search)
            self.assertEqual(len(labels), len(dev))
            self.assertEqual(len(pairs), len(dev))
            with self.assertRaisesRegex(RuntimeError, "disagrees with search"):
                engine.verify_winner(dict(candidate, search_macro_f1=-1), dev, search=search)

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

        def submit(worker, index, seed, parents, refit):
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

    def test_lookahead_reuses_only_jobs_with_unchanged_inputs(self):
        submitted = []

        def submit(worker, index, seed, parents, refit):
            submitted.append((index, len(parents)))
            report = dict(evaluated=1, ceilings={}, population=len(parents), mode="floor-refit" if refit else "other")
            candidate = None
            if index == 8:
                candidate = dict(round=9, recipe=dict(mapping={}, tree="score", alpha=1), bytes=300,
                                 search_macro_f1=.4, validation=dict(macro_f1=.3))
            future = Future()
            future.set_result((report, candidate))
            return future

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"), \
                patch.object(train, "ProcessPoolExecutor") as executor, \
                patch("discovery.frontier.engine.verify_winner"):
            executor.return_value.submit.side_effect = submit
            args = train.arguments(["--workers", "6", "--rounds", "6", "--run-dir", d])
            state = checkpoint.fresh({})
            state["rounds"] = 8
            train.search(args, ([], [], []), state)
            saved = checkpoint.read(d)
        self.assertEqual(submitted, [(k, 0) for k in range(8, 14)] + [(10, 1), (11, 1)])
        self.assertEqual([r["population"] for r in saved["recent"]], [0, 0, 1, 1, 0, 0])
        self.assertEqual(saved["methods"]["floor-refit"]["rounds"], 1)

    def test_existing_floor_run_upgrades_once_at_the_next_conditional_round(self):
        state = checkpoint.fresh({})
        state["rounds"] = 775429
        report = dict(mode="floor-refit", evaluated=5, ceilings={})
        checkpoint.advance(state, report, None, 0)
        state.pop("refit_version")  # A pre-Huffman checkpoint already tried the original floor.
        self.assertEqual(train.schedule.refit_index(state), 775435)
        state["rounds"] = 775435
        checkpoint.advance(state, report, None, 0)
        self.assertEqual(state["refit_version"], train.schedule.REFIT_VERSION)
        self.assertIsNone(train.schedule.refit_index(state))

    def test_upgrade_refits_only_once_across_short_restarts(self):
        def proposal(index, *args, refit=False):
            mode = "floor-refit" if refit else "other"
            return dict(evaluated=1, ceilings={}, mode=mode), None

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"), \
                patch("discovery.frontier.engine.generation", side_effect=proposal) as generate:
            state = checkpoint.fresh({})
            state["rounds"] = 775427
            for count in (2, 1, 7):
                args = train.arguments(["--run-dir", d, "--workers", "1", "--rounds", str(count)])
                train.search(args, ([], [], []), state)
                state = checkpoint.read(d)
            self.assertEqual([c.args[0] for c in generate.call_args_list if c.kwargs["refit"]], [775429])
            self.assertEqual(state["methods"]["floor-refit"]["rounds"], 1)
            self.assertIsNone(train.schedule.refit_index(state))
            self.assertEqual(state["rounds"], 775437)
            self.assertEqual(state["evaluated"], 10)

    def test_length_adjustment_can_recover_a_smaller_table(self):
        from discovery.frontier import engine

        data = train.HOME / "data"
        if (data / "train.tsv").exists() or not all((data / f).is_file() for f in FILES):
            self.skipTest("Run --train --setup to cache the public IAC files")
        fit, search, _ = train.inputs(data)
        # A reproducible proposal without inherited parents. The selected raw
        # model fills the file before adding the length denominator.
        bases = engine.combined(fit, search, 410, 2048.0, (33.11898,), ("residual",),
                                short_weight=0.5)["residual"]
        first = bases.at(bases.limit)
        self.assertEqual(len(engine.release(first.source).encode()), 1024)
        self.assertFalse(engine.adjust_length(first, search, 32).entries)
        adjusted = engine.fit_length_budget(bases, search, 32)
        winner = adjusted.at(adjusted.limit)
        source = engine.rebuild(winner.params)
        self.assertEqual(len(source.encode()), 987)
        self.assertEqual(source, engine.release(winner.source))
        self.assertGreater(adjusted.tried, bases.tried)
        texts = tuple(r.text for r in search)
        self.assertEqual(engine.predict_source(source, texts), engine.validation_labels(winner.params, texts))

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
        fit_labels = linear.targets(fit)

        def refit(corpus, width, alpha, clip, bits=8):
            counts = corpus.counts(width)
            coefficients = linear.fit_ridge(counts[:len(fit)], fit_labels, False, alpha)
            weights = encoding.quantize(coefficients, bits, clip)
            return weights, (counts[len(fit):] @ weights).astype(np.int64)

        held = texts[len(fit):]
        stats = formulas.columns(held)
        n = len(search)
        dev_labels = [r.label() for r in dev]
        self.assertEqual(threeway.confusion(dev_labels, [legacy.predict(r.text) for r in dev]),
                         [[181, 811, 7], [121, 628, 40], [44, 216, 16]])
        search_labels = linear.targets(search)

        def verify_formula(scores, tree, expected, **overrides):
            # Recalibrate on search only, keeping the learned table fixed.
            signal = formulas.values(tree, dict(stats, score=scores, **overrides))
            f1, lo, hi = max(pareto.decision_cuts(signal[:n], search_labels))
            predicted = [LABELS[2 - int(s > lo) - int(s > hi)] for s in signal]
            matrix = threeway.confusion(dev_labels, predicted[n:])
            self.assertEqual(round(threeway.summary(matrix)["macro_f1"], 4), expected)
            return (round(f1, 4), lo, hi), predicted

        # Refit earlier releases in memory without shipping additional predictors.
        bigrams = features.Corpus(texts, "bigram")
        _, prior = refit(bigrams, 361, 338.79246, 1.0)
        verify_formula(prior, "score", 0.4431)
        verify_formula(prior, ("ratio", "score", "words"), 0.4614)
        result, previous = verify_formula(prior, ("ratio", "score", ("-", "words", "upper")), 0.4633)
        self.assertEqual(result, (0.4604, -248, 16))
        self.assertEqual(threeway.confusion(dev_labels, previous[n:]),
                         [[611, 326, 62], [312, 360, 117], [57, 131, 88]])

        _, current = refit(bigrams, 424, 2048, 0.8739310134954583)
        length = ("+", "question", "words")
        scale = ("+", "unique", "upper")
        verify_formula(current, "score", 0.4510)
        verify_formula(current, ("ratio", "score", "words"), 0.4695)
        verify_formula(current, ("*", ("ratio", "score", "words"), scale), 0.4702)
        tree = ("*", ("ratio", "score", length), scale)
        result, previous = verify_formula(current, tree, 0.4728)
        self.assertEqual(result, (0.4789, -10374, 2847))
        self.assertEqual(threeway.confusion(dev_labels, previous[n:]),
                         [[609, 292, 98], [298, 339, 152], [62, 101, 113]])

        weights, current = refit(features.Corpus(texts, "trigram"), 321, 2048, 1.0, bits=4)
        packed = np.pad(weights + 7, (0, 1)).reshape(-1, 2) @ [1, 16]
        self.assertEqual(sha256(bytes(packed.astype("u1"))).hexdigest(),
                         "c434683ee3e046d944bfd34ee0042b4b79225d709c66240e0cd81224f8d0d526")
        adjusted = ("ratio", "score", ("ratio", "question", "score"))
        denominator = ("+", "score", "bang")
        verify_formula(current, "score", 0.4676)
        tree = ("ratio", adjusted, denominator)
        verify_formula(current, tree, 0.4734, question=np.zeros_like(current))
        result, labels = verify_formula(current, tree, 0.4736)
        self.assertEqual(result, (0.4685, -246, 223))
        previous = labels
        self.assertEqual(threeway.confusion(dev_labels, previous[n:]),
                         [[578, 330, 91], [284, 387, 118], [66, 110, 100]])

        weights, byte_sum = refit(features.Corpus(texts, "trigram"), 375, 3579.93415, 1.0, bits=4)
        self.assertEqual((weights + 7).tolist(), list(tone.W))
        words = features.Corpus(texts, "word-trim").counts(features.ID_SPACE)
        pairs, = linear.indexed_tables(words[:len(fit)], fit_labels, False, 42.56561, (24,))
        self.assertEqual(dict(pairs), tone.R)
        word_sum = (words[len(fit):, [k for k, _ in pairs]] @ [v for _, v in pairs]).astype(np.int64)
        tree = ("ratio", "score", "words")
        verify_formula(byte_sum, tree, 0.4561)
        verify_formula(word_sum, tree, 0.3277)
        verify_formula(4 * byte_sum + word_sum, "score", 0.4682)
        result, labels = verify_formula(4 * byte_sum + word_sum, tree, 0.4861)
        self.assertEqual(result, (0.4896, -69, 22))
        self.assertEqual(threeway.confusion(dev_labels, labels[n:]),
                         [[581, 352, 66], [276, 395, 118], [44, 127, 105]])
        changes = list(zip(previous[n:], labels[n:], dev_labels))
        self.assertEqual(sum(old != y == new for old, new, y in changes), 345)
        self.assertEqual(sum(old == y != new for old, new, y in changes), 329)
        for short, count, expected in ((True, 249, [0.3495, 0.4540]), (False, 1815, [0.4822, 0.4911])):
            subset = [r for row, r in zip(dev, changes) if (len(row.text.split()) <= 10) == short]
            self.assertEqual(len(subset), count)
            old, new, truth = zip(*subset)
            self.assertEqual([round(threeway.summary(threeway.confusion(truth, x))["macro_f1"], 4)
                              for x in (old, new)], expected)
        samples = bootstrap([r.discussion for r in dev], dev_labels,
                            {"old": previous[n:], "new": labels[n:]})
        bounds = np.percentile(samples["new"] - samples["old"], [2.5, 97.5])
        self.assertEqual(bounds.round(4).tolist(), [-0.0151, 0.0422])

        from discovery.frontier import engine
        _, prior = engine.generation(677953, train.DEFAULT_SEED, [], fit, search, dev, adapt_lengths=False)
        self.assertAlmostEqual(prior["search_macro_f1"], 0.49299337709117697)
        self.assertEqual(prior["validation"]["matrix"], [[599, 333, 67], [283, 390, 116], [47, 121, 108]])
        old_labels, old_scores = engine.verify_winner(prior, dev)
        _, original = engine.generation(685741, train.DEFAULT_SEED, [], fit, search, dev, adapt_lengths=False)
        self.assertAlmostEqual(original["search_macro_f1"], 0.49348224018142633)
        self.assertEqual(original["validation"]["matrix"], [[601, 330, 68], [283, 390, 116], [47, 121, 108]])
        self.assertEqual(original["sha256"], "78da857514452b70ee412cfa4f24d49e2b8cafa7ee42e9981293fc9956f2c67e")
        previous, prev_scores = engine.verify_winner(original, dev)
        with redirect_stdout(io.StringIO()) as output:
            train.compare_scores(old_scores, prev_scores)
            train.score_errors(dev, prev_scores)
        self.assertIn("direction_changed=0 half_width_changed=128 both_changed=0", output.getvalue())
        self.assertIn("wrong_direction=291 nonneutral_inside=275 neutral_outside=399", output.getvalue())
        self.assertIn("distinct=420 conflicting=232 min_errors_from_pairs_alone=746/2064", output.getvalue())
        self.assertEqual(sum(a != b for a, b in zip(old_labels, labels[n:])), 84)
        diff = [(u, v, r.label(), tuple(pair))
                for r, u, v, pair in zip(dev, old_labels, previous, prev_scores) if u != v]
        self.assertCountEqual(diff, [("neutral", "friendly", "friendly", (82, 80))]*2
                              + [("neutral", "hostile", "friendly", (-82, 80))])
        spec = dict(original["recipe"]["style"])
        del spec["evidence"]
        only_direction = engine.validation_labels(dict(original["recipe"], style=spec), tuple(held[n:]))
        self.assertEqual(sum(a != b for a, b in zip(previous, only_direction)), 6)
        samples = bootstrap([r.discussion for r in dev], dev_labels, {"old": old_labels, "new": previous})
        bounds = np.percentile(samples["new"] - samples["old"], [2.5, 97.5])
        self.assertEqual(bounds.round(6).tolist(), [-0.000242, 0.001681])

        # With a fresh run or a pre-upgrade snapshot, refit on the same local rows.
        for index in (13, 775429):
            report, winner = engine.generation(index, train.DEFAULT_SEED, [], fit, search, dev, refit=index != 13)
            self.assertEqual(report["mode"], "floor-refit")
            self.assertEqual(winner["recipe"]["style"], dict(original["recipe"]["style"], minimum=5))
            self.assertAlmostEqual(winner["search_macro_f1"], 0.4944196090821867)
            self.assertEqual(winner["validation"]["matrix"], [[601, 331, 67], [283, 392, 114], [47, 121, 108]])
            self.assertEqual(engine.rebuild(winner["recipe"]), Path(tone.__file__).read_text())
            self.assertEqual(winner["recipe"]["codec"], "huffman")
            packed = dict(winner["recipe"], codec="deflate")
            packed.pop("deflate")
            packed_source = engine.rebuild(packed)
            self.assertEqual(sha256(packed_source.encode()).hexdigest(),
                             "9821bcdb9b2333a13da872df0c1819306329f42ac64429981e044d24a04c190a")
        checked, scores = engine.verify_winner(winner, dev)
        self.assertEqual(checked, [tone.predict(r.text) for r in dev])
        self.assertEqual(scores, [list(tone.predict(r.text, scores=True)) for r in dev])
        self.assertTrue(all(a == b for r, a, b in zip(dev, prev_scores, scores) if len(r.text.split()) >= 4))
        self.assertEqual([a[1] for a in scores], [a[1] for a in prev_scores])
        self.assertEqual(sum(a != b for a, b in zip(previous, checked)), 3)
        with redirect_stdout(io.StringIO()) as output:
            train.compare_scores(prev_scores, scores)
            train.score_errors(dev, scores)
        self.assertIn("direction_changed=38 half_width_changed=0 both_changed=0", output.getvalue())
        self.assertIn("wrong_direction=291 nonneutral_inside=275 neutral_outside=397", output.getvalue())
        self.assertIn("distinct=414 conflicting=232 min_errors_from_pairs_alone=752/2064", output.getvalue())
        actual = [tone.predict(text) for text in held]
        self.assertEqual(actual, engine.validation_labels(winner["recipe"], tuple(held)))
        for t, label in zip(held, actual):
            d, width = tone.predict(t, scores=True)
            self.assertGreaterEqual(width, 0)
            self.assertEqual("neutral" if abs(d) <= width else "friendly" if d > 0 else "hostile", label)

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
            for folder, steps in (("serial", [(1, 15)]), ("resume", [(2, 12), (1, 3)])):
                for workers, rounds in steps:
                    args = train.arguments(["--data", d, "--run-dir", str(root / folder),
                                            "--workers", str(workers), "--rounds", str(rounds)])
                    train.train(args)
                states.append(checkpoint.read(args.run_dir))
            self.assertEqual(states[0]["rounds"], 15)
            recent = states[0]["recent"]
            self.assertEqual(recent[8]["mode"], "indexed")
            self.assertEqual(recent[9]["mode"], "vq-pair")
            self.assertIn(recent[11]["mode"], ("independent", "residual"))
            self.assertEqual(recent[12]["mode"], "vq-grid")
            self.assertTrue(all(r.get("bytes", 0) <= 1024 for r in recent))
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

    def test_review_verifies_one_snapshot_without_a_writer_or_raw_text(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.dataset(root)
            run = root / "independent run"
            common = ["--data", d, "--run-dir", str(run)]
            args = train.arguments(["--review", *common])
            with redirect_stdout(io.StringIO()) as output:
                train.review(args)
            self.assertIn("No saved winner", output.getvalue())
            self.assertFalse(run.exists())
            with redirect_stdout(io.StringIO()):
                train.train(train.arguments([*common, "--workers", "1", "--rounds", "1"]))
            path = run / checkpoint.NAME
            original = path.read_bytes()
            with checkpoint.exclusive(run), redirect_stdout(io.StringIO()) as output:
                train.review(args)
            text = output.getvalue()
            self.assertIn("verified=true matches_src_tone_py=false", text)
            self.assertIn("scores_api published=true checkpoint=false", text)
            self.assertIn("validation n=18", text)
            self.assertNotIn("dev aa", text)
            self.assertNotIn("paired_ci95", text)
            args.seed += 1
            with self.assertRaisesRegex(ValueError, "seed"):
                train.review(args)
            self.assertEqual(path.read_bytes(), original)
            args.seed -= 1
            state = checkpoint.read(run)
            state["best"]["validation"]["accuracy"] += .1
            checkpoint.save(run, state)
            with self.assertRaisesRegex(RuntimeError, "disagrees"):
                train.review(args)

    def test_comparison_distinguishes_repaired_lost_and_still_wrong(self):
        from benchmarks.iac import Response
        rows = [Response(str(i), "x", "private", 1-i, False) for i in range(3)]
        friendly, neutral, hostile = LABELS
        old = [neutral, neutral, friendly]
        new = [friendly, hostile, neutral]
        with redirect_stdout(io.StringIO()) as output:
            train.compare_predictions("validation", rows, old, new)
            train.compare_predictions("identical", rows, old, old)
            train.compare_scores([(1, 0), (-1, 1), (0, 0)], [(0, 0), (-2, 2), (0, 1)])
        text = output.getvalue()
        self.assertIn("changed=3 fixed=1 lost=1 changed_but_wrong=1", text)
        self.assertIn("identical n=3 changed=0", text)
        self.assertIn("direction_changed=2 half_width_changed=2 both_changed=1", text)
        self.assertEqual(text.count("paired_ci95="), 1)
        self.assertNotIn("private", text)

    def test_exact_constant_width_includes_zero_and_groups_ties(self):
        from fractions import Fraction
        from discovery.frontier import band
        rng = random.Random(82)
        for n in range(1, 61):
            d = [rng.randint(-6, 6) for _ in range(n)]
            labels = rng.choices(LABELS, k=n)
            def score(w, offsets=None):
                offsets = offsets or [0]*n
                predicted = [band.predict(x, max(0, w+offset)) for x, offset in zip(d, offsets)]
                matrix = threeway.confusion(labels, predicted)
                return sum(Fraction(row[i], max(1, sum(row) + predicted.count(LABELS[i])))
                           for i, row in enumerate(matrix))
            self.assertEqual(band.calibrate(iter(d), iter(labels)), max(range(7), key=score))
            offsets = [rng.randint(0, 8) for _ in range(n)]
            best = max(range(-max(offsets), 7), key=lambda shift: score(shift, offsets))
            self.assertEqual(band.calibrate(d, labels, offsets=offsets), best)
        self.assertEqual(band.calibrate([2, -2], ["friendly", "hostile"]), 0)
        self.assertEqual(band.calibrate([0, 0], ["friendly", "neutral"]), 0)
        with self.assertRaises(ValueError):
            band.calibrate([], [])
        with self.assertRaises(ValueError):
            band.calibrate([1], [])

    def test_width_review_calibrates_only_on_search_and_keeps_text_private(self):
        from benchmarks.iac import Response
        rows = [Response("private", str(i), f"hidden {i}", label, False)
                for i, label in enumerate((0, 1, -1))]
        pairs = [[4, 3], [6, 6], [-7, 7]]
        saved = ["friendly", "neutral", "neutral"]
        validation = [Response("other", str(i), f"hidden dev {i}", label, False)
                      for i, label in enumerate((1, 0, 0))]
        with (patch("discovery.frontier.engine.rebuild", return_value="source"),
              patch("discovery.frontier.engine.predict_source", return_value=(saved, pairs)) as run,
              redirect_stdout(io.StringIO()) as output):
            train.review_width({}, rows, validation, saved, pairs)
        run.assert_called_once_with("source", [r.text for r in rows], with_scores=True)
        report = output.getvalue()
        self.assertIn("fixed_half_width=4 calibrated_on_search=3", report)
        self.assertIn("width_ablation n=3 changed=3 fixed=3 lost=0", report)
        self.assertNotIn("paired_ci95", report)
        self.assertNotIn("hidden", report)

    def test_score_diagnosis_includes_zero_ties_and_conflicting_labels(self):
        from benchmarks.iac import Response
        rows = [Response("group", str(i), "private", rating, False)
                for i, rating in enumerate([1, -1, 0, 0, 1, -1])]
        with redirect_stdout(io.StringIO()) as output:
            train.score_errors(rows, [(0, 0), (-2, 2), (3, 2), (3, 2), (3, 2), (3, 2)])
        text = output.getvalue()
        self.assertIn("wrong_direction=2 nonneutral_inside=1 neutral_outside=2", text)
        self.assertIn("distinct=3 conflicting=1 min_errors_from_pairs_alone=2/6", text)
        self.assertNotIn("private", text)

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
        for kind in features.KINDS:
            corpus = features.Corpus(texts, kind)
            for i, text in enumerate(texts):
                start, end = corpus.offsets[i:i+2]
                self.assertEqual(corpus.ids[start:end].tolist(), list(features.hashes(text, kind)))
            recipe = dict(mapping=dict(kind=kind, width=7, presence=False), bits=8,
                          weights=[4, 0, -2, -5, 0, 1, -1], lo=1, hi=4,
                          tree=["ratio", "score", ["+", "words", "upper"]])
            for presence in (False, True):
                recipe["mapping"]["presence"] = presence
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
