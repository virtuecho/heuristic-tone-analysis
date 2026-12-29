"""Keep translated instructions and published study tables in sync."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_links_and_commands(self):
        for directory in (ROOT, ROOT / "research"):
            for path in directory.glob("*.md"):
                text = path.read_text(encoding="utf8")
                for target in re.findall(r"\]\(([^)# ]+)", text):
                    if "://" not in target:
                        self.assertTrue((path.parent / target).exists(), (path, target))
                if "-zh_CN" not in path.stem:
                    partner = path.with_name(path.stem + "-zh_CN.md")
                    translation = partner.read_text(encoding="utf8")
                    self.assertIn(f"]({partner.name})", text.replace("](./", "]("))
                    self.assertIn(f"]({path.name})", translation.replace("](./", "]("))
                    blocks = re.compile(r"^```\w*\n(.*?)^```", re.M | re.S)
                    self.assertEqual(blocks.findall(text), blocks.findall(translation), path)

    def test_primary_scores(self):
        data = json.loads((ROOT / "research/results/held-out.json").read_bytes())
        for doc in ("README.md", "README-zh_CN.md"):
            text = (ROOT / "research" / doc).read_text(encoding="utf8")
            for name, row in data["primary"]["models"].items():
                with self.subTest(path=doc, name=name):
                    line, = [s for s in text.splitlines() if s.startswith(f"| {name} |")]
                    self.assertIn(f"| {row['macro_f1']:.3f} |", line)
