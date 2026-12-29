import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmarks import reference
from discovery.attacks import calibrate, direct_gate
from discovery.pack import pack


class StandaloneTests(unittest.TestCase):
    def test_isolated_copy(self):
        source = Path(reference.__file__).read_bytes()
        self.assertLess(len(source), 10000)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "arbitrary_name.py"
            path.write_bytes(source)
            for args, expected in [
                (["You're a disgusting liar."], "hostile"),
                (["--politeness", "Could you help me?"], "polite"),
                (["--attack", "You are a disgusting liar."], "attack"),
            ]:
                output = subprocess.check_output(
                    [sys.executable, "-I", "-S", str(path), "--explain", *args], cwd=folder
                )
                self.assertEqual(json.loads(output)["label"], expected)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_packing_round_trip(self):
        rebuilt = pack(reference.POLITE, reference.ATTACK)
        self.assertLess(len(rebuilt.encode()), 10000)
        self.assertEqual(rebuilt, pack(dict(reversed(list(reference.POLITE.items()))), reference.ATTACK))
        # zlib can produce different streams across platforms. Compare decoded data.
        import base64
        import zlib
        encoded = rebuilt.split("DATA = (\n")[1].split(")\n# End packed data")[0]
        data = "".join(json.loads(line) for line in encoded.splitlines())
        self.assertEqual(zlib.decompress(base64.b85decode(data)), zlib.decompress(base64.b85decode(reference.DATA)))

    def test_combined(self):
        for text, expected in [
            ("You are a disgusting liar.", "hostile"),
            ("You're not an idiot.", "neutral"),
            ('She wrote "shut up" twice.', "neutral"),
            ("The clown waved.", "neutral"),
            ("Kudos for coming!", "friendly"),
            ("Hi there!", "friendly"),
            ("This is a stupid bug.", "neutral"),
        ]:
            self.assertEqual(reference.analyze(text)["label"], expected, text)
        self.assertNotEqual(reference.analyze("You are great!")["label"], "hostile")

    def test_calibration(self):
        self.assertEqual(calibrate([(4, True), (2, False), (4, False)])[3], 4)
        self.assertEqual(direct_gate([(70, 20, True), (80, 10, False), (60, 20, False)]), [20, 70])
