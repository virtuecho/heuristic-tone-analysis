import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import unittest

from research.relocation import archived_inputs

ROOT = Path(__file__).resolve().parents[1]
FREEZE = json.loads((ROOT / "research/results/development.json").read_bytes())


class FrozenArtifacts(unittest.TestCase):
    def test_frozen_inputs(self):
        for name, digest in archived_inputs(FREEZE["input_sha256"]).items():
            self.assertEqual(sha256((ROOT / name).read_bytes()).hexdigest(), digest, name)

    def test_standalone_programs(self):
        for name, digest in FREEZE["program_sha256"].items():
            p = ROOT / "research/frozen" / (name.replace("-", "_") + ".py")
            source = p.read_bytes()
            self.assertEqual(sha256(source).hexdigest(), digest, name)
            self.assertEqual(len(source), FREEZE["source_bytes"][name])
            self.assertLessEqual(len(source), FREEZE["selected"][name].get("budget", 997))
            functions = [n.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)]
            self.assertEqual(functions, ["predict"])
            command = ("import runpy,sys; f=runpy.run_path(sys.argv[1])['predict']; "
                       "print(*(f(x) for x in ('', 'Hello!', 'You are wrong.')))")
            labels = subprocess.check_output([sys.executable, "-I", "-S", "-c", command, str(p)], text=True)
            self.assertEqual(len(labels.split()), 3)
            self.assertTrue(set(labels.split()) <= set(FREEZE["matrix_order"]))

    def test_development_selection(self):
        for name, selected in FREEZE["selected"].items():
            choices = [item for trials in FREEZE["trials"].values() for item in trials
                       if item.get("budget") == selected.get("budget")
                       and item.get("kind") == selected.get("kind")]
            self.assertEqual(max(choices, key=lambda item: (item["macro_f1"], -item["bytes"])), selected)
            self.assertEqual(FREEZE["dev"]["models"][name]["macro_f1"], selected["macro_f1"])
