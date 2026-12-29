from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("sklearn"), "Install the optional research requirements")
class FreezeTests(unittest.TestCase):
    def test_test_partition_stays_closed_on_mismatch(self):
        from research import study
        fields = ("input_sha256", "partition", "selected", "program_sha256", "prediction_sha256")
        report = {k: {"model": k} for k in fields}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "frozen.json"
            for key in fields:
                with self.subTest(key=key), patch.object(study.iac, "load", return_value=({}, {})) as loader, \
                        patch.object(study, "fit", return_value=(report, ())):
                    path.write_text(json.dumps({**report, key: {}}))
                    with self.assertRaisesRegex(ValueError, key):
                        study.run(root, path)
                    loader.assert_called_once_with(root)

    def test_development_is_the_default(self):
        from research import study
        with patch.object(study.iac, "load", return_value=({}, {})) as loader, \
                patch.object(study, "fit", return_value=({"dev": 1}, ())):
            self.assertEqual(study.run("path"), {"dev": 1})
            loader.assert_called_once_with("path")

    def test_subprocess_uses_standard_library(self):
        from research.study import standalone
        source = "import sys\ndef predict(x):return [sys.flags.isolated,sys.flags.no_site,len(x)]\n"
        self.assertEqual(standalone(source, ["abc", ""]), [[1, 1, 3], [1, 1, 0]])
