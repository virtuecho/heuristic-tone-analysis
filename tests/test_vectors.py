"""Check two-axis calibration, codebook packing and the single public interface."""
from importlib.util import find_spec
from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest

from benchmarks import threeway
from benchmarks.evaluate import LABELS
from benchmarks.iac import Response


@unittest.skipUnless(find_spec("sklearn"), "Install optional research packages")
class VectorTests(unittest.TestCase):
    def test_compact_width_and_blank_handling_keep_scores_exact(self):
        from discovery.frontier import engine
        base = dict(mapping=dict(kind="trigram", width=5, presence=False), weights=[1, 0, -2, 2, 0],
                    bits=4, tree=["ratio", "score", "words"],
                    correction=dict(weights=[[42, 10]], scale=4))
        spec = dict(mode="direction", features=["bang", "digits"], scores_api=True, minimum=5,
                    points=[[200, -172], [142, -172], [230, -172], [188, -172]])
        normal = engine.rebuild(dict(base, style=spec))
        compact = engine.rebuild(dict(base, style=dict(spec, compact=True)))
        self.assertLess(len(compact), len(normal))
        texts = ["", "  ", "\t\n", "1!", "a b", "word", "Longer text goes here!", "42"]
        labels, scores = engine.predict_source(compact, texts, with_scores=True)
        self.assertEqual([labels, scores], engine.predict_source(normal, texts, with_scores=True))
        self.assertEqual(scores[:3], [[0, 0]] * 3)
        self.assertEqual(labels[:3], ["neutral"] * 3)

    def test_teacher_excludes_the_entire_target_discussion(self):
        from dataclasses import replace
        import numpy as np
        from discovery import train
        from discovery.frontier.linear import targets
        from research import teachers

        groups = {}
        for i in range(100):
            groups.setdefault(train.fold_id(str(i)), str(i))
        rows = [Response(group, str(i), f"sample common {word}", 1-i%3, False)
                for group in groups.values() for i, word in enumerate(["red", "blue", "gold"]*3)]
        first = rows[0].discussion
        changed = [replace(r, rating=-r.rating) if r.discussion == first else r for r in rows]

        def teacher_part(data):
            return 2 * teachers.crossfit(data, 2) - (1 - targets(data))

        np.testing.assert_allclose(teacher_part(rows)[:9], teacher_part(changed)[:9], atol=1e-12)

    def test_word_band_floors_the_signed_product_before_clamping(self):
        import numpy as np
        from unittest.mock import patch
        from discovery.frontier import engine, style
        from research import word_band

        prefix = "def predict(t):s=t.strip();m=int(s or 0);n=0;n=n*16//(len(s.split())+1);"
        recipe = dict(style=dict(features=["upper"], points=[[0, -3], [0, -3]]),
                      band=dict(gain=-1, absolute=False))
        with patch.object(style, "prefix", return_value=prefix):
            source = engine.release(word_band.render(recipe))
        _, pairs = engine.predict_source(source, ["1", "-1", "9", ""], with_scores=True)
        self.assertEqual(pairs, [[0, 2], [0, 3], [0, 0], [0, 3]])
        widths = word_band.widths(recipe, np.array([1, -1, 9, 0]), np.array([2, 2, 2, 1]))
        self.assertEqual(widths.tolist(), [w for _, w in pairs])

    def test_joint_scores_match_label_counts_at_both_boundaries(self):
        import numpy as np
        from research.joint import paired_f1
        direction = np.array([-82, -80, -1, 0, 80, 82, 100])
        truth = np.array([2, 1, 0, 1, 0, 0, 2])
        widths = np.array([[80]*7, [82]*7, [90, 90, 1, 0, 90, 90, 100]])
        for w, score in zip(widths, paired_f1(direction, widths, truth)):
            actual = [LABELS[i] for i in truth]
            labels = [LABELS[1] if abs(d) <= v else LABELS[2] if d < 0 else LABELS[0]
                      for d, v in zip(direction, w)]
            self.assertAlmostEqual(score, threeway.summary(threeway.confusion(actual, labels))["macro_f1"])

    def test_fractional_fit_uses_ratings_without_relabeling_evaluation(self):
        import numpy as np
        from discovery.frontier import style
        from research.vectors import rating_targets
        rows = [Response("fit", str(i), "example", r, False)
                for i, r in enumerate([-1.25, -1, -.75, 0, .75, 1, 1.25])]
        y = rating_targets(rows)
        np.testing.assert_array_equal(y.sum(axis=1), np.ones(len(rows)))
        np.testing.assert_array_equal(y[:, 0]-y[:, 2], [-1, -.5, 0, 0, 0, .5, 1])
        self.assertEqual([r.label() for r in rows], [LABELS[i] for i in (2, 2, 1, 1, 1, 0, 0)])
        states = np.array([0, 0, 1, 1, 0, 1, 1])
        # Doubling each row realizes the exact same fractional counts.
        hard = np.repeat([0, 1, 2]*len(y), (y*2).astype(int).ravel())
        np.testing.assert_allclose(style.effects(states, 2, y, 10),
                                   style.effects(states.repeat(2), 2, hard, 20))

    def test_moving_neutral_boundary_and_scalar_special_case(self):
        import numpy as np
        from discovery.frontier import axes

        s = np.arange(-512, 513)
        old = np.where(s <= -69, 2, np.where(s <= 22, 1, 0))
        actual = axes.decisions(np.column_stack((s, np.zeros_like(s))), -23, 45)
        np.testing.assert_array_equal(old, actual)
        # Hold direction fixed. Only the evidence axis can change these decisions.
        points = np.array([[-4, -4], [-4, -3], [4, -4], [4, -3]])
        self.assertEqual(axes.decisions(points, 0, 0).tolist(), [1, 2, 1, 0])

    def test_cut_search_respects_ties_and_macro_f1(self):
        import numpy as np
        from discovery.frontier import axes
        d = np.array([-3, -3, -2, -1, 1, 1, 1, 3, 5])
        e = np.array([2, 2, 1, -3, 1, 1, 1, 2, 3])
        y = np.array([0, 2, 2, 1, 1, 1, 0, 0, 0])
        def metric(a, b):
            pred = axes.decisions(np.column_stack((d, e)), a, b)
            return threeway.summary(threeway.confusion([LABELS[i] for i in y],
                                                        [LABELS[i] for i in pred]))["macro_f1"]
        value, shift, cut = axes.calibrate(d, e, y)
        self.assertAlmostEqual(value, max(metric(a, b) for a in {*d, 0} for b in set(abs(d-a)+e)))
        self.assertAlmostEqual(value, metric(shift, cut))

    def test_short_vote_changes_cut_selection_but_reports_overall_score(self):
        import numpy as np
        from discovery.frontier import axes
        d = np.array([-3, -3, -2, -1, 0, 0, 1, 1, 3, 5])
        e = np.array([2, 2, 1, -3, 2, 2, 1, 1, 2, 3])
        y = np.array([0, 2, 2, 1, 1, 1, 0, 0, 0, 2])
        short = np.array([True, False]*5)

        def metrics(a, b, weight):
            pred = axes.decisions(np.column_stack((d, e)), a, b, neutral_ties=True)
            def f1(mask):
                m = np.bincount(3*y[mask]+pred[mask], minlength=9).reshape(3, 3)
                return threeway.summary(m.tolist())["macro_f1"]
            total = f1(slice(None))
            return total, total*(1-weight) + f1(short)*weight

        for weight in (.25, .5):
            score, shift, cut = axes.calibrate(d, e, y, neutral_ties=True, short=short, short_weight=weight)
            observed, objective = metrics(shift, cut, weight)
            options = []
            for a in {*d, 0}:
                strength = abs(d-a) + e
                strength[d == a] = min(strength) - 1
                options.extend(metrics(a, b, weight)[1] for b in set(strength))
            self.assertAlmostEqual(score, observed)
            self.assertAlmostEqual(objective, max(options))
        for mask in (np.zeros(len(y), bool), np.ones(len(y), bool)):
            self.assertEqual(axes.calibrate(d, e, y), axes.calibrate(d, e, y, short=mask, short_weight=.5))

    def test_optimized_codecs_match_independent_integer_sums(self):
        from discovery.frontier import engine, features
        texts = ("", " \t", "a", "Ab", "CAFÉ!", "Hey? hey\nHEY.", "A\u00a0B", "I love you and hate Sam a lot.",
                 "I love Sam and hate you a lot.", "long " * 1600)
        for kind, width in (("trigram", 375), ("word-trim", 4096), ("prefix3", 4095),
                            ("prefix4", 65536), ("word-pair", 65536), ("unordered-pair", 65536),
                            ("tagged-pair", 131072), ("tagged-unordered", 131072)):
            ids = [[v % width for v in features.hashes(t, kind)] for t in texts]
            table = [0] * width
            for i, key in enumerate(sorted(set(k for row in ids for k in row))):
                table[key] = 1 + i % 15
            coded = table if kind == "trigram" else [[i, v] for i, v in enumerate(table) if v]
            for mode, length in (("line", 0), ("pair", 12)):
                book = [[0] + list(range(-7, 8)), [0] + list(range(7, -8, -1))][:1 if mode == "line" else 2]
                recipe = dict(axes=mode, mapping=dict(kind=kind, width=width, presence=False),
                              length=length, cuts=[-5, 2], book=book, codes=coded)
                expected, pairs = [], []
                for t, keys in zip(texts, ids):
                    def value(i):
                        v = sum(book[i][table[key]] for key in keys)
                        return v * 16 // (len(t.split()) + length) if length else v
                    d = value(0) + 5
                    e = value(1) if mode == "pair" else 0
                    pairs.append([d, max(0, 2-e)] if t.strip() else [0, 0])
                    expected.append("neutral" if not t.strip() or abs(d)+e <= 2 else
                                    "friendly" if d >= 0 else "hostile")
                source = engine.rebuild(json.loads(json.dumps(recipe)))
                self.assertEqual(engine.predict_source(source, texts), expected)
                self.assertEqual(engine.validation_labels(recipe, texts), expected)
                if mode == "pair":
                    scored = dict(recipe, scores_api=True)
                    labels, observed = engine.predict_source(engine.rebuild(scored), texts, with_scores=True)
                    self.assertEqual(observed, pairs)
                    self.assertEqual(labels, engine.validation_labels(scored, texts))

    def test_conditional_round_always_budgets_for_both_public_scores(self):
        from discovery.frontier import engine
        rows = [Response("fit", str(i), f"{w} {i}", k, False)
                for i in range(5) for k, w in enumerate(["a!", "b", "c"], -1)]
        base = engine.refit_tables(rows, rows, width=25, size=3)
        fronts = engine.style_search(rows, rows, base, modes=("separate", "direction", "both"),
                                     require_scores=True, scales=(16,))
        for front in fronts.values():
            self.assertTrue(front.entries)
            for entry in front.entries.values():
                recipe = entry.params
                self.assertTrue(recipe["style"]["scores_api"])
                self.assertEqual(engine.release(entry.source), engine.rebuild(recipe))
                self.assertLessEqual(entry.size + engine.RELEASE_COST, engine.BUDGET)

    def test_quadratic_rounding_tracks_centered_error_and_integer_bound(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from discovery.frontier.encoding import quantize
        from discovery.frontier.linear import refine_rounding

        x = np.array([[0, 0, 1], [1, 1, 1], [2, 2, 1], [3, 3, 1]], dtype=float)
        weights = np.array([.49, .49, 7.])
        mass = np.array([2., 3., 3., 1.])
        initial = quantize(weights, 4, 1.)

        def loss(q):
            delta = q - weights
            scores = x @ delta
            centered = scores - np.average(scores, weights=mass)
            return mass @ (centered**2) + delta @ delta

        q, stats = refine_rounding(csr_matrix(x), weights, mass, 1.)
        self.assertEqual(q.dtype, np.int8)
        self.assertTrue(np.all(np.abs(q) <= 7))
        self.assertAlmostEqual(stats["before"], loss(initial))
        self.assertAlmostEqual(stats["after"], loss(q))
        self.assertLess(loss(q), loss(initial))
        for i in range(3):
            for value in range(-7, 8):
                other = q.copy()
                other[i] = value
                self.assertLessEqual(loss(q), loss(other) + 1e-10)

    def test_row_normalization_preserves_ridge_scale_and_raw_counts(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from discovery.frontier.linear import scaled_rows
        raw = np.array([[2, 0], [3, 4], [0, 0]])
        x = csr_matrix(raw)
        weight = np.array([3., 2., 1.])
        rate = np.array([.2, .05, .1])
        y = scaled_rows(x, weight, rate).toarray()
        np.testing.assert_array_equal(raw, x.toarray())
        self.assertAlmostEqual(weight @ (raw**2).sum(axis=1), weight @ (y**2).sum(axis=1))
        self.assertAlmostEqual(y[0, 0] / y[1, 0], 8 / 3)
        np.testing.assert_allclose(y, scaled_rows(x, weight, rate * 17).toarray())
        for bad in ([1, 2], [0, 1, 1], [1, 2, float("nan")]):
            with self.assertRaises(ValueError):
                scaled_rows(x, weight, bad)

    def test_one_style_code_per_reply_uses_the_same_two_axis_table(self):
        from discovery.frontier import engine, features
        texts = ("", "  ", "ok", "ok?!", " OK42?", "42!", "Ok!", "x " * 11 + "?")
        for state, expected in [("surface", [0, 0, 0, 1, 6, 3, 5, 0]),
                                ("marks", [0, 0, 0, 3, 2, 1, 1, 2]),
                                ("brief", [2, 2, 2, 3, 3, 2, 2, 1])]:
            self.assertEqual(features.state_ids(texts, state).tolist(), expected)
            count = 2 ** len(features.STATES[state])
            recipe = dict(axes="pair", mapping=dict(kind="tagged-pair", width=131072, presence=False),
                          scores_api=True, length=0, cuts=[0, 5], state=state, state_codes=list(range(1, count+1)),
                          book=[list(range(16)), list(range(0, -16, -1))], codes=[])
            labels, scores = engine.predict_source(engine.rebuild(recipe), texts, with_scores=True)
            self.assertEqual(scores, [[i+1, 6+i] if t.strip() else [0, 5] for t, i in zip(texts, expected)])
            self.assertEqual(engine.validation_labels(recipe, texts), labels)
            for values in ([0], [16] * count, [True] * count):
                with self.assertRaises(ValueError):
                    engine.rebuild(dict(recipe, state_codes=values))

    def test_short_bias_preserves_blank_inputs_and_full_length_scores(self):
        from discovery.frontier import engine
        recipe = dict(axes="pair", mapping=dict(kind="tagged-pair", width=131072, presence=False),
                      scores_api=True, length=0, cuts=[-9, 10], short_cuts=[-7, 5],
                      book=[[0]*16]*2, codes=[])
        texts = (" ", "a", "a " * 10, "a " * 11)
        labels, scores = engine.predict_source(engine.rebuild(recipe), texts, with_scores=True)
        self.assertEqual(labels, ["neutral", "friendly", "friendly", "neutral"])
        self.assertEqual(scores, [[9, 10], [7, 5], [7, 5], [9, 10]])
        self.assertEqual(engine.validation_labels(recipe, texts), labels)
        with self.assertRaises(ValueError):
            engine.rebuild(dict(recipe, short_cuts=[1, "invalid"]))

    def test_order_control_and_zero_direction_neutrality(self):
        import numpy as np
        from discovery.frontier import features, axes
        for kind, same in (("word-pair", False), ("unordered-pair", True)):
            left = list(features.hashes("like you", kind))
            right = list(features.hashes("you like", kind))
            self.assertEqual(left[:2], right[:2][::-1])
            self.assertEqual(left[2] == right[2], same)
            tagged = "tagged-unordered" if same else "tagged-pair"
            keys = list(features.hashes("like you", tagged))
            self.assertEqual([k % 65536 for k in left], [k % 65536 for k in keys])
            self.assertEqual([k >> 16 for k in keys], [0, 0, 1])
        d = np.array([0, 1, -1, 0, 1, -1])
        e = np.array([25, -9, -9, 42, -9, -9])
        y = np.array([1, 0, 2, 1, 0, 2])
        score, shift, cut = axes.calibrate(d, e, y, neutral_ties=True)
        self.assertEqual(score, 1.)
        pred = axes.decisions(np.column_stack((d, e)), shift, cut, neutral_ties=True)
        np.testing.assert_array_equal(pred, y)

    def test_joint_quantizer_learns_two_outputs_without_survey_at_inference(self):
        from discovery.frontier import axes, engine, features, vector_codec
        fit = [axes.RatedReply("fit", str(i), f"{word} {i}", rating, False, (rating, i % 2))
               for i in range(12) for word, rating in [("apples", 1), ("pears", 0), ("berries", -1)]]
        search = [Response("search", str(i), w, y, False)
                  for i, (w, y) in enumerate([("apples", 1), ("pears", 0), ("berries", -1)])]
        corpus = features.Corpus([r.text for r in fit + search], "word-trim")
        results = axes.search(corpus, fit, search, kind="word-trim", width=4096, alpha=16.,
                              modes=vector_codec.MODES, sizes=(8,), gains=(.5,), lengths=(1,),
                              limit=1024-engine.RELEASE_COST)
        for name, f in results.items():
            p = f.at(f.limit)
            recipe = json.loads(json.dumps(p.params))
            self.assertEqual(len(recipe["book"]), 1 if name == "line" else 2)
            self.assertEqual(engine.release(p.source), engine.rebuild(recipe))
            self.assertNotIn("auxiliary", recipe)
            self.assertLessEqual(len(engine.rebuild(recipe).encode()), 1024)
            if name == "multi":
                self.assertTrue(any(recipe["book"][1]))
            recipe["cuts"][0] = "1+1"
            with self.assertRaises(ValueError):
                engine.rebuild(recipe)

    def test_reject_invalid_table_ids(self):
        from discovery.frontier import engine
        for codes in ([[32, 1], [32, 2]], [[-1, 1]], [[4096, 15]], [[1, 16]], [[1, 0]]):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(axes="multi", book=[[0]*16]*2, codes=codes, length=1,
                                    mapping=dict(kind="word-trim", width=4096, presence=False), cuts=[0, 1]))

    def test_direction_and_evidence_can_move_independently(self):
        import numpy as np
        from discovery.frontier import style
        d, e = np.array([2., -1.]), np.array([-1., 3.])
        translate = style.points(-69, 22, d, e, "direction", 2)
        widen = style.points(-69, 22, d, e, "evidence", 2)
        self.assertEqual(translate.tolist(), [[54, -90], [42, -90]])
        self.assertEqual(widen.tolist(), [[46, -94], [46, -78]])
        self.assertIsNone(style.points(-1, 0, d, e, "both", 2))
        # At the same direction score an independent feature changes the width.
        spec = dict(features=["bang"], mode="direction", points=translate.tolist(),
                    evidence=dict(features=["upper"], values=[-52, -56]))
        self.assertEqual(style.labels(spec, np.zeros(3, dtype=int), ["a", "A", "a!"]),
                         ["friendly", "neutral", "neutral"])
        with self.assertRaises(ValueError):
            style.render("", dict(spec, features=["untrusted()"]))
        with self.assertRaises(ValueError):
            style.render("", dict(spec, evidence=dict(features=["digits"], values=[0, "code"])))

    def test_compiled_channel_gates_observe_the_same_sums_as_training(self):
        import zlib
        from discovery.frontier import engine, style
        weights = sorted([[zlib.crc32(w.encode()) % 65536, v] for w, v in (("yes", 23), ("no", -9))])
        recipe = dict(mapping=dict(kind="trigram", width=5, presence=False), weights=[1, 0, -2, 2, 0],
                      bits=4, tree=["ratio", "score", "words"], correction=dict(weights=weights, scale=4))
        texts = ("", "  ", "yes", "no", "yes!", "Yes 22", "1", "who?", "a\nno no", "xx!\u00a0yes")
        for signal in style.SIGNALS:
            spec = dict(mode="direction", features=[signal, "short"], points=[[4, -2], [14, -2],
                        [-400, -2], [300, -2]], evidence=dict(features=["lines"], values=[-6, -300]))
            for choice in (spec, dict(spec, minimum=5, scores_api=True)):
                params = dict(recipe, style=choice)
                labels = engine.predict_source(engine.rebuild(params), texts)
                self.assertEqual(labels[:2], ["neutral", "neutral"])
                self.assertEqual(engine.validation_labels(params, texts), labels)
        for minimum in (True, 2, -1, 12, 3.5, "5"):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(recipe, style=dict(spec, minimum=minimum)))

    def test_punctuation_rounds_resume_and_preserve_their_id_space(self):
        from random import Random
        from discovery.frontier import checkpoint, engine, schedule
        rows = [Response("fit", str(i), f"{word} {i} {word}", 1-k, False)
                for i in range(9) for k, word in enumerate(("yes!", "ok.", "no?"))]
        search = [Response("search", str(k), w, 1-k, False) for k, w in enumerate(("yes", "ok", "no"))]
        dev = [Response("dev", str(k), w, 1-k, False) for k, w in enumerate(("YES!!", "ok", "no?"))]
        for index, kind, width, once in ((30, "split-word", 65536, False), (54, "pooled1", 131072, False),
                                         (78, "split-pair", 131072, True)):
            self.assertEqual(schedule.round_plan(index, [{"axes": "pair"}])[2], [])
            report, winner = engine.generation(index, 7, [], rows, search, dev)
            self.assertEqual(report["mapping"], dict(kind=kind, width=width, presence=once))
            self.assertEqual(report["mapping"], winner["recipe"]["mapping"])
            self.assertEqual(report["alpha"], 256.)
            self.assertTrue(report["mode"].startswith("vq-pair-" + kind))
            self.assertIsNotNone(engine.verify_winner(winner, dev)[1])
            state = checkpoint.fresh("private")
            checkpoint.advance(state, report, winner, 0)
            parents = json.loads(json.dumps(state["parents"]))
            mapping, _, _, front = engine.vector_round(13, Random(1), parents, rows, search)
            self.assertEqual(mapping, winner["recipe"]["mapping"])
            self.assertEqual(front.at(front.limit).params["mapping"], mapping)

    def test_vector_winner_survives_restart_without_saving_text_or_executable_code(self):
        from discovery import train
        from discovery.frontier import axes, checkpoint, engine
        words = ("apples", "pears", "berries")
        fit = [axes.RatedReply("fit", str(i), f"{word} {i}", 1-k, False, (1-k, i % 2))
               for i in range(9) for k, word in enumerate(words)]
        search = [Response("search", str(k), w, 1-k, False) for k, w in enumerate(words)]
        dev = [Response("dev", str(k), w + "!", 1-k, False) for k, w in enumerate(words)]
        state = checkpoint.fresh(train.signature((fit, search, dev), 7))
        state["rounds"] = 18
        report, candidate = engine.generation(18, 7, [], fit, search, dev)
        self.assertEqual(report["mode"], "vq-multi")
        self.assertTrue(checkpoint.advance(state, report, candidate, 0))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint.save(directory, state)
            loaded = checkpoint.read(directory)
            engine.verify_winner(loaded["best"], dev)
            with redirect_stdout(io.StringIO()) as msg:
                train.status(loaded, directory, details=True)
            self.assertIn("output_axes=2", msg.getvalue())
            self.assertIn("vq-multi feasible=1/1", msg.getvalue())
        self.assertNotIn("apples", json.dumps(loaded))
        self.assertNotIn("def predict", json.dumps(loaded))
        self.assertNotIn("book", loaded["parents"][0])
        # Scalar mutation must ignore vector parent metadata, even on resume.
        for index in (19, 21):
            report, candidate = engine.generation(index, 7, loaded["parents"], fit, search, dev, trials=1)
            checkpoint.advance(loaded, report, candidate, 0)
        for index, kind, joint in ((21, "tagged-pair", False), (45, "tagged-unordered", False),
                                   (69, "tagged-pair", True), (93, "tagged-unordered", True)):
            report, candidate = engine.generation(index, 7, loaded["parents"], fit, search, dev)
            self.assertIn(kind, report["mode"])
            self.assertEqual(candidate["recipe"].get("joint_rank", False), joint)
            self.assertEqual(candidate["recipe"]["mapping"]["width"], 131072)
            self.assertLessEqual(candidate["bytes"], 1024)
            self.assertIsNotNone(engine.verify_winner(candidate, dev)[1])
        for index, state_name in ((27, "marks"), (51, "surface"), (75, "brief")):
            report, candidate = engine.generation(index, 7, [], fit, search, dev)
            self.assertIn(state_name, report["mode"])
            self.assertIsNotNone(engine.verify_winner(candidate, dev)[1])
            saved = checkpoint.fresh(loaded["signature"])
            checkpoint.advance(saved, report, candidate, 0)
            self.assertEqual(saved["parents"][0]["state"], state_name)
            self.assertNotIn("state_codes", saved["parents"][0])
            with tempfile.TemporaryDirectory() as directory:
                checkpoint.save(directory, saved)
                restored = checkpoint.read(directory)
                engine.verify_winner(restored["best"], dev)
        # A private TSV has no survey labels and still gets both outputs.
        report, _ = engine.generation(18, 7, [], search, search, dev)
        self.assertEqual(report["mode"], "vq-pair")
