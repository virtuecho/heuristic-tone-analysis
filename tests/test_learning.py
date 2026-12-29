"""Optional research tests run in the environment from research/requirements.txt."""
from importlib.util import find_spec
import unittest

from benchmarks.iac import Response


def sample():
    return [Response(str(j), "0", f"{word} sample {j}", value, False)
            for word, value in (("warm", 2), ("plain", 0), ("mean", -2)) for j in range(20)]


@unittest.skipUnless(find_spec("sklearn"), "Install the optional research requirements")
class LearningTests(unittest.TestCase):
    def test_compiler_rejects_syntax(self):
        from research.lexical import render
        for invalid in ("x|y", "'", ".", "a\\b", "bad\n", ""):
            with self.assertRaises(ValueError):
                render((0, 1, 2), [invalid], ["test"])

    def test_compact_control_uses_only_train_words(self):
        from research.lexical import select
        rows = sample()
        dev = [Response(x.discussion, x.key, x.text + " unseen", x.rating, False) for x in rows]
        models, trials = select(rows, dev)
        self.assertEqual(len(trials), 36)
        for name, source in models.items():
            self.assertLessEqual(len(source.encode()), int(name.split("-")[1]))
            self.assertNotIn("unseen", source)
            namespace = {}
            exec(source, namespace)
            for row in dev:
                self.assertEqual(namespace["predict"](row.text.upper()), row.label())

    def test_classical_controls(self):
        from research.classical import fit
        rows = sample()
        for model in fit(rows).values():
            self.assertEqual(list(model.predict([r.text for r in rows])), [r.label() for r in rows])
