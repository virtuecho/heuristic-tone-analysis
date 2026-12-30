import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmarks.evaluate import read_data
from discovery import micro


class MicroTests(unittest.TestCase):
    def test_offline_export(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "micro.py"
            subprocess.run([sys.executable, "-m", "discovery.micro", str(file)], check=True)
            source = file.read_bytes()
            checked_in = Path(__file__).resolve().parents[1] / "benchmarks" / "legacy" / file.name
            self.assertEqual(source, checked_in.read_bytes())
            self.assertLessEqual(len(source), 365)
            self.assertEqual([f.name for f in ast.walk(ast.parse(source))
                              if isinstance(f, ast.FunctionDef)], ["predict"])
            for text, expected in [("THANK YOU!", "friendly"), ("I disagree.", "neutral"),
                                   ("Please shut up.", "hostile"), ("displeased", "neutral")]:
                actual = subprocess.check_output(
                    [sys.executable, "-I", "-S", str(file), text], cwd=folder, text=True
                ).strip()
                self.assertEqual(actual, expected)
                self.assertEqual(actual, micro.predict(text))

    def test_nano_standalone(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "nano.py"
            subprocess.run([sys.executable, "-m", "discovery.micro", str(file), "--budget", "154"],
                           check=True, capture_output=True)
            source = file.read_bytes()
            checked_in = Path(__file__).resolve().parents[1] / "benchmarks" / "legacy" / file.name
            self.assertEqual(source, checked_in.read_bytes())
            self.assertEqual(len(source), 154)
            self.assertEqual([f.name for f in ast.walk(ast.parse(source))
                              if isinstance(f, ast.FunctionDef)], ["predict"])
            texts = ["Please shut up.", "THANK YOU!", "I disagree.", "displeased"]
            for split in ("test", "challenge", "context_test"):
                texts.extend(x for _, x in read_data(split))
            script = ("import json,runpy,sys; predict=runpy.run_path('nano.py')['predict']; "
                      "print(json.dumps([predict(x) for x in json.load(sys.stdin)]))")
            output = subprocess.check_output([sys.executable, "-I", "-S", "-c", script],
                                             input=json.dumps(texts), cwd=folder, text=True)
            actual = json.loads(output)
            self.assertEqual(actual[:4], ["hostile", "friendly", "neutral", "neutral"])
            self.assertEqual(actual, [micro.nano_predict(x) for x in texts])

    def test_nano_search(self):
        rows = [({"praise"}, "friendly"), ({"abuse"}, "hostile")]
        model = micro.fit(rows, 154, 0.5, nano=True)
        self.assertEqual((model["praise"], model["abuse"]), (1, -2))
        self.assertLessEqual(len(micro.nano_render(model).encode()), 154)
        self.assertFalse(micro.nano_match("displeased", {"please"}))
        self.assertIn(r"\bplease", micro.nano_match("PLEASE!", {"please"}))

    def test_training_and_size_limit(self):
        pool = {"praise", "abuse", "good point"}
        self.assertEqual(micro.match("PRAISE! Good point.", pool), {"praise", "good point"})
        self.assertNotIn("praise", micro.match("praises", pool))
        train = [({"praise"}, "friendly"), ({"abuse"}, "hostile")]
        model = micro.fit(train, 365, 0.5)
        self.assertEqual((model["praise"], model["abuse"]), (1, -2))
        self.assertLessEqual(len(micro.render(model).encode()), 365)
        with self.assertRaisesRegex(ValueError, "Budget too small"):
            micro.fit(train, 1, 0.5)
