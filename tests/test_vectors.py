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

    def test_optimized_codecs_match_independent_integer_sums(self):
        from discovery.frontier import engine, features
        texts = ("", " \t", "a", "Ab", "CAFÉ!", "Hey? hey\nHEY.", "A\u00a0B", "I love you and hate Sam a lot.",
                 "I love Sam and hate you a lot.", "long " * 1600)
        for kind, width in (("trigram", 375), ("word-trim", 4096), ("prefix3", 4095),
                            ("prefix4", 65536), ("word-pair", 65536)):
            ids = [[v % width for v in features.hashes(t, kind)] for t in texts]
            table = [0] * width
            for i, key in enumerate(sorted(set(k for row in ids for k in row))):
                table[key] = 1 + i % 15
            coded = table if kind == "trigram" else [[i, v] for i, v in enumerate(table) if v]
            for mode, length in (("line", 0), ("pair", 12)):
                book = [[0] + list(range(-7, 8)), [0] + list(range(7, -8, -1))][:1 if mode == "line" else 2]
                recipe = dict(axes=mode, mapping=dict(kind=kind, width=width, presence=False),
                              length=length, cuts=[-5, 2], book=book, codes=coded)
                expected = []
                for t, keys in zip(texts, ids):
                    def value(i):
                        v = sum(book[i][table[key]] for key in keys)
                        return v * 16 // (len(t.split()) + length) if length else v
                    d = value(0) + 5
                    e = value(1) if mode == "pair" else 0
                    expected.append("neutral" if not t.strip() or abs(d)+e <= 2 else
                                    "friendly" if d >= 0 else "hostile")
                source = engine.rebuild(json.loads(json.dumps(recipe)))
                self.assertEqual(engine.predict_source(source, texts), expected)
                self.assertEqual(engine.validation_labels(recipe, texts), expected)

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
            params = dict(recipe, style=spec)
            labels = engine.predict_source(engine.rebuild(params), texts)
            self.assertEqual(labels[:2], ["neutral", "neutral"])
            self.assertEqual(engine.validation_labels(params, texts), labels)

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
        # A private TSV has no survey labels and still gets both outputs.
        report, _ = engine.generation(18, 7, [], search, search, dev)
        self.assertEqual(report["mode"], "vq-pair")
