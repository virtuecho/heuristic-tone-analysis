import ast
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from discovery import micro


class MicroTests(unittest.TestCase):
    def test_offline_export(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "micro.py"
            subprocess.run([sys.executable, "-m", "discovery.micro", str(file)], check=True)
            source = file.read_bytes()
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
