"""Check the observation studies and parity with the exported standalone predictor."""
from importlib.util import find_spec
import json
from pathlib import Path
import unittest
import zlib

from benchmarks.threeway import summary

ROOT = Path(__file__).resolve().parents[1] / "research"


def study(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_bytes())


class ObservationResults(unittest.TestCase):
    def test_shared_controls_and_published_metrics(self):
        original = study("order")
        docs = [f.read_text(encoding="utf8").splitlines() for f in ROOT.glob("OBSERVATIONS*.md")]
        for name in ("tokens", "positions", "selectors", "widths", "residuals", "losses", "mixtures", "ramps", "ablations"):
            trial = study(name)
            self.assertEqual(len(trial["folds"]), 5)
            for old, new in zip(original["folds"], trial["folds"]):
                for key in set(old) & set(new):
                    self.assertEqual(old[key]["sha256"], new[key]["sha256"])
            for key, overall in trial["all"]["models"].items():
                short = trial["short"]["models"][key]
                for result, n in ((overall, 6157), (short, 797)):
                    metrics = summary(result["matrix"])
                    self.assertEqual(metrics["n"], n)
                    for field in ("macro_f1", "accuracy"):
                        self.assertAlmostEqual(result[field], metrics[field])
                size = max(f[key]["bytes"] for f in trial["folds"])
                self.assertLessEqual(size, 1024)
                m = short["matrix"]
                self.assertEqual(sum(m[2]), 90)
                row = (f"| {key.removesuffix('-1024')} | {size} | {overall['macro_f1']:.5f} | "
                       f"{overall['accuracy']:.2%} | {short['macro_f1']:.5f} | {m[2][2]} | "
                       f"{m[0][2]+m[1][2]} |")
                for doc in docs:
                    self.assertIn(row, doc)
            for group in ("all", "short"):
                part = trial[group]
                for pair, record in part["paired"].items():
                    a, b = (part["models"][s]["macro_f1"] for s in pair.split(" - "))
                    self.assertAlmostEqual(a-b, record["delta"])

    def test_constant_width_and_adjusted_band(self):
        trial = study("ablations")
        for fold in trial["folds"]:
            control = fold["fixed-1024"]
            factor, width = control["calibration"]
            self.assertEqual(factor, 0)
            self.assertGreaterEqual(width, 0)
            self.assertNotIn("evidence", control["style"])
            for (x, e), (d, _) in zip(control["style"]["points"], fold["floor-1024"]["style"]["points"],
                                      strict=True):
                self.assertEqual((x, e), (d, -width))
            self.assertGreaterEqual(fold["gain-1024"]["search"] + 1e-12, control["search"])
            self.assertGreaterEqual(fold["gain-1024"]["search"] + 1e-12, fold["shift-1024"]["search"])
        self.assertEqual([f["fixed-1024"]["calibration"][1] for f in trial["folds"]], [94, 94, 57, 89, 89])

    def test_width_experiment_records_legal_fallbacks(self):
        trial = study("widths")
        for k in ("conditional-1024", "neutrality-1024"):
            self.assertEqual(trial["short"]["models"][k], trial["short"]["models"]["constant-1024"])
            self.assertEqual(sum(f[k]["peak"] > 0 for f in trial["folds"]), 3)
            for f in trial["folds"]:
                self.assertGreaterEqual(f[k]["search"], f["constant-1024"]["search"])
                if f[k]["peak"] == 0:
                    self.assertEqual(f[k]["sha256"], f["constant-1024"]["sha256"])

    def test_position_controls_keep_tokenization_and_size(self):
        old, trial = study("tokens"), study("positions")
        for a, b in zip(old["folds"], trial["folds"]):
            self.assertEqual(a["split-1024"], b["split-1024"])
            for k in (1, 3):
                edges = b[f"edges{k}-1024"]
                self.assertEqual(b[f"swap{k}-1024"]["bytes"], edges["bytes"])
                self.assertEqual(len(edges["group_sizes"]), 3)
                self.assertLessEqual(sum(edges["group_sizes"]), edges["size"])
        self.assertEqual(sum(f["edges3-1024"]["changed"] for f in trial["folds"]), 758)

    def test_distinct_id_coverage_keeps_the_same_short_group(self):
        result = study("tokens")
        self.assertEqual(sum(f["splitonce-1024"]["short_hits"]["hostile"] for f in result["folds"]), 90)
        for f in result["folds"]:
            for name, r in f.items():
                if name != "floor-1024":
                    self.assertEqual(r["presence"], name.endswith("once-1024"))
                    self.assertTrue(r["scores_api"])


@unittest.skipUnless(find_spec("sklearn"), "Install the optional training environment")
class ObservationTests(unittest.TestCase):
    def test_multinomial_projection_keeps_both_class_contrasts(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from sklearn.linear_model import LogisticRegression
        from benchmarks.iac import Response
        from discovery.frontier import axes, linear
        rows = [Response("fit", str(i), "ok", v, False) for i, v in enumerate((1, 1, 0, 0, -1))]
        x = csr_matrix([[1, 1, 0], [1, 0, 1], [0, 2, 0], [1, 3, 0], [0, 0, 2]], dtype=float)
        y = linear.targets(rows)
        ref = LogisticRegression(alpha=2., solver="lbfgs", tol=1e-7, max_iter=400)
        f, n, h = ref.fit(x, y, sample_weight=linear.balanced(y)).coef_
        d, e = axes.fit(x, rows, 6., 1., False, loss="logistic").T
        np.testing.assert_allclose(e+d, 2*(f-n))
        np.testing.assert_allclose(e-d, 2*(h-n))
        with self.assertRaises(ValueError):
            axes.fit(x, rows, 6., 1., False, loss="unknown")

    def test_balanced_loss_derivatives(self):
        import numpy as np
        from discovery.frontier import linear, residual
        values = np.array([[1., 2.], [-2., 3.], [5., 1.], [-1., 1.]])
        y = np.array([1, 2, 0, 1])
        scale = 2.5
        def loss(offset):
            d, w = (values/scale + offset).T
            logits = np.column_stack((d, w, -d))
            return linear.balanced(y)*(np.logaddexp.reduce(logits, axis=1)-logits[np.arange(len(y)), y])

        expected = residual.statistics(values, y, scale)
        x, z = np.eye(2) * 1e-4
        diff = np.column_stack([(loss(-v)-loss(v))/2e-4 for v in (x, z)])
        cross = (loss(x+z)-loss(x-z)-loss(-x+z)+loss(-x-z))/4e-8
        xx, zz = [(loss(v)+loss(-v)-2*loss(0))/1e-8 for v in (x, z)]
        np.testing.assert_allclose(expected, np.column_stack((diff, xx, cross, zz)), atol=2e-7)

    def test_ramp_preserves_direction_and_nonnegative_width(self):
        from discovery.frontier import engine
        key = zlib.crc32(b"yes") % 65536
        base = dict(mapping=dict(kind="trigram", width=7, presence=False), weights=[1]*7, bits=4,
                    codec="huffman", tree=["ratio", "score", "words"], correction=dict(weights=[[key, 3]], scale=4))
        texts = ("", "yes", "yes yes", "no", "ok then", "one two three", "1 2 3")
        for spec in (dict(mode="direction", features=["bang"], points=[[2, -5], [8, -5]], scores_api=True),
                     dict(mode="direction", features=["active"], points=[[3, -8], [4, -8]], minimum=5,
                          scores_api=True, evidence=dict(features=["digits"], values=[-6, -7]))):
            _, ref = engine.predict_source(engine.rebuild(dict(base, style=spec)), texts, with_scores=True)
            for a, b in ((0, 2), (8, 0), (4, 4), (-8, 3), (3, -8)):
                params = dict(base, style=dict(spec, ramp=[3, a, b]))
                labels, pairs = engine.predict_source(engine.rebuild(params), texts, with_scores=True)
                self.assertEqual(labels, engine.validation_labels(params, texts))
                for t, (d, w), actual in zip(texts, ref, pairs, strict=True):
                    rate = b if "yes" in t else a
                    self.assertEqual(actual, [d, max(0, w + rate*(3-len(t.split()))) if t else w])
        for ramp in ([33, 1, 0], [3, -65, 0], [2, 0, "invalid"]):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(base, style=dict(spec, ramp=ramp)))

    def test_one_condition_changes_both_scores_once(self):
        from discovery.frontier import engine
        key = zlib.crc32(b"go") % 65536
        update = dict(key=key, direction=-13, width=-7)
        spec = dict(mode="direction", features=["digits"], points=[[0, -10], [4, -10]],
                    evidence=dict(features=["bang"], values=[-12, -7]), scores_api=True)
        base = dict(mapping=dict(kind="trigram", width=7, presence=False), weights=[0]*7, bits=4,
                    codec="huffman", tree=["ratio", "score", "words"], correction=dict(weights=[[9, 1]], scale=4))
        texts = ("Go.", "go go!", "gopher", "GO 1", "  ", "!")
        for choice in (spec, dict(spec, minimum=5)):
            recipe = dict(base, style=dict(choice, update=update))
            labels, pairs = engine.predict_source(engine.rebuild(recipe), texts, with_scores=True)
            self.assertEqual(pairs, [[-13, 5], [-13, 0], [0, 12], [-9, 5], [0, 12], [0, 7]])
            self.assertEqual(labels, engine.validation_labels(recipe, texts))
            for bad in (dict(width=-8), dict(direction="attack()"), dict(key=65536)):
                with self.assertRaises(ValueError):
                    engine.rebuild(dict(base, style=dict(choice, update=update | bad)))

    def test_mixed_program_keeps_word_and_byte_observations_separate(self):
        from discovery.frontier import engine
        weights = sorted([[zlib.crc32(w) % 65536, v] for w, v in ((b"go", 5), (b"!", -2))])
        texts = ("go!go!", "go go!", "go!", "", "!!", "Go")
        spec = dict(mode="direction", features=["active"], points=[[0, -20], [2, -20]],
                    scores_api=True, minimum=5)
        for split, once, expected in ((False, False, [0, 10, 5, 0, 0, 5]), (True, False, [6, 8, 3, 0, -4, 5]),
                                      (False, True, [0, 5, 5, 0, 0, 5]), (True, True, [3, 3, 3, 0, -2, 5])):
            extra = dict(weights=weights, scale=4, split=split, presence=once)
            recipe = dict(mapping=dict(kind="trigram", width=7, presence=False), weights=[1]*7, bits=4,
                          codec="huffman", tree=["ratio", "score", "words"], correction=extra, style=spec)
            source = engine.rebuild(recipe)
            labels, pairs = engine.predict_source(source, texts, with_scores=True)
            self.assertEqual(labels, engine.validation_labels(recipe, texts))
            self.assertEqual(engine.word_sums(extra, texts).tolist(), expected)
            for t, m, (d, w) in zip(texts, expected, pairs, strict=True):
                b = 4*max(0, len(t)-2)
                self.assertEqual(d, 2*((b+m)*16//5) + 2*bool(m))
                self.assertEqual(w, 20)
        for field in (dict(presence=1), dict(split="unknown"), dict(rate=1)):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(recipe, correction=extra | field))

    def test_independent_word_weights_affect_only_width(self):
        from discovery.frontier import engine
        first, second = (zlib.crc32(w) % 65536 for w in (b"one", b"two"))
        table = sorted([(first, 5, 12), (second, 5, -12)])
        recipe = dict(mapping=dict(kind="trigram", width=7, presence=False), weights=[0]*7, bits=4,
                      codec="huffman", tree=["ratio", "score", "words"],
                      correction=dict(weights=[[k, v] for k, v, _ in table], scale=4),
                      style=dict(mode="direction", features=["digits"], points=[[0, -10], [4, -10]],
                                 minimum=5, scores_api=True),
                      word_width=dict(weights=[w for _, _, w in table]))
        texts = ("One.", "two!", "one two", "1", "", "  ", "one one", "two two")
        labels, pairs = engine.predict_source(engine.rebuild(recipe), texts, with_scores=True)
        self.assertEqual(pairs[:2], [[32, 48], [32, 0]])
        self.assertEqual(labels[:2], ["neutral", "friendly"])
        self.assertEqual(labels, engine.validation_labels(recipe, texts))
        self.assertEqual(pairs[-1], [64, 0])
        for bad in ([4], [128, 0], ["a", 9]):
            with self.assertRaises(ValueError):
                engine.rebuild(dict(recipe, word_width=dict(weights=bad)))

    def test_forward_selection_matches_exhaustive_single_additions(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from sklearn.linear_model import Ridge
        from discovery.frontier.selection import forward, refit
        rng = np.random.default_rng(72)
        x = rng.poisson(1., (27, 8)).astype(float)
        x[:, 3] = x[:, 6] + rng.binomial(1, .15, len(x))
        y = rng.normal(size=(len(x), 2))
        weights = rng.uniform(.2, 1.3, len(x))
        alpha = 4.25
        for gain in (0., .5, 2.):
            def evaluate(cols):
                design = x[:, cols]
                ridge = Ridge(alpha=alpha, solver="cholesky").fit(design, y, sample_weight=weights)
                loss = weights @ (y-ridge.predict(design))**2 + alpha * (ridge.coef_**2).sum(axis=1)
                return loss @ [1, gain**2], ridge.coef_.T

            support = set()
            path = forward(csr_matrix(x), y, weights, alpha, range(1, 9), gain)
            for i, (keys, coef) in enumerate(path, 1):
                choices = [sorted(support | {j}) for j in set(range(8)) - support]
                best = min(choices, key=lambda cols: evaluate(cols)[0])
                support = set(best)
                self.assertEqual(keys.tolist(), best)
                np.testing.assert_allclose(coef, evaluate(best)[1], atol=1e-11)
                np.testing.assert_allclose(coef, refit(csr_matrix(x[:, best]), y, weights, alpha), atol=1e-11)
            self.assertEqual(len(support), 8)

    def test_swapping_position_weights_preserves_the_shared_count(self):
        from discovery.frontier import features, engine
        from research.observations import swap_ends
        key = zlib.crc32(b"x") % 65536
        for k in (1, 3):
            recipe = dict(axes="pair", mapping=dict(kind=f"edges{k}", width=3*65536, presence=False),
                          scores_api=True, length=0, cuts=[0, 0], book=[[0, 1, 3, -3]+[0]*12, [0]*16],
                          codes=[[key+i*65536, i+1] for i in range(3)])
            texts = ("x a b c d", "d c b a x", "x", " ")
            reverse = swap_ends(recipe)
            self.assertEqual(recipe, swap_ends(reverse))
            for spec, expected in ((recipe, [4, -2, 1, 0]), (reverse, [-2, 4, 1, 0])):
                actual, pairs = engine.predict_source(engine.rebuild(spec), texts, with_scores=True)
                self.assertEqual(actual, engine.validation_labels(spec, texts))
                self.assertEqual([d for d, w in pairs], expected)
            pooled = list(features.hashes("x", f"pooled{k}"))
            self.assertEqual(pooled, [key, key+65536, key+65536])

    def test_split_and_presence_use_ids_before_quantization(self):
        from discovery.frontier import features, engine
        texts = ("", "  ", "Go go!", "go!!!!", "go!go?", "GO\tgo", "café go!", "go-"*18)
        ids = sorted({zlib.crc32(w.encode()) % 65536 for w in ("go", "!")})
        for presence in (False, True):
            spec = dict(mapping=dict(kind="split-word", width=65536, presence=presence), axes="pair",
                        book=[[0, 5]+[0]*14, [0, 1]+[0]*14], codes=[[i, 1] for i in ids],
                        scores_api=True, length=1, cuts=[0, 8])
            source = engine.rebuild(spec)
            labels, scores = engine.predict_source(source, texts, with_scores=True)
            self.assertEqual(labels, engine.validation_labels(spec, texts))
            hits = (0, 0, 2, 2, 2, 1, 2, 1) if presence else (0, 0, 3, 5, 3, 2, 2, 18)
            for t, pair, n in zip(texts, scores, hits):
                self.assertEqual(pair, [n*80//(len(t.split())+1), max(0, 8-n*16//(len(t.split())+1))])
        keys = list(features.hashes("ok?!", "split-pair"))
        self.assertEqual([i // 65536 for i in keys], [0, 0, 0, 1, 1])
        self.assertEqual(keys[-1], 65536 + zlib.crc32(b"? !") % 65536)
