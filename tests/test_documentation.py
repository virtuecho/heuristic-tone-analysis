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

    def test_quick_start_and_training_tables_agree(self):
        commands = re.compile(r"`([^`\n]*src[\\/]tone\.py --train[^`\n]*)`")
        expected = None
        for suffix in (".md", "-zh_CN.md"):
            home = (ROOT / ("README" + suffix)).read_text(encoding="utf8")
            training = (ROOT / ("TRAINING" + suffix)).read_text(encoding="utf8")
            self.assertIn(f"**{(ROOT / 'src/tone.py').stat().st_size:,}", home)
            current = commands.findall(home)
            self.assertEqual(len(current), 8)
            self.assertEqual(current, commands.findall(training)[:8])
            expected = expected or current
            self.assertEqual(current, expected)
            for doc in (home, training):
                self.assertIn(".tone/run/checkpoint.json", doc)

    def test_vector_score_tables(self):
        record = json.loads((ROOT / "research/results/vectors.json").read_bytes())
        for path in (ROOT / "research").glob("VECTORS*.md"):
            lines = path.read_text(encoding="utf8").splitlines()
            for name, row in record["all"]["models"].items():
                short = record["short"]["models"][name]
                matrix = short["matrix"]
                size = max(fold[name].get("bytes", 0) for fold in record["folds"]) or "\u2014"
                self.assertIn(f"| {name} | {size} | {row['macro_f1']:.4f} | {row['accuracy']:.2%} | "
                              f"{short['macro_f1']:.4f} | {matrix[2][2]} | {matrix[0][2] + matrix[1][2]} |",
                              lines)

    def test_primary_scores(self):
        data = json.loads((ROOT / "research/results/held-out.json").read_bytes())
        for doc in ("README.md", "README-zh_CN.md"):
            text = (ROOT / "research" / doc).read_text(encoding="utf8")
            for name, row in data["primary"]["models"].items():
                with self.subTest(path=doc, name=name):
                    line, = [s for s in text.splitlines() if s.startswith(f"| {name} |")]
                    self.assertIn(f"| {row['macro_f1']:.3f} |", line)

    def test_calibration_table(self):
        for study in ("joint", "ratings", "teachers", "order", "short", "scaling", "states", "subgroup", "rounding"):
            data = json.loads((ROOT / "research/results" / (study + ".json")).read_bytes())
            for name, row in data["all"]["models"].items():
                if study == "joint" and name != "joint685742-1024":
                    continue
                short = data["short"]["models"][name]
                matrix = row["matrix"]
                expected = (f"| {name} | {row['macro_f1']:.5f} | {row['accuracy']:.2%} | "
                            f"{short['macro_f1']:.5f} | {matrix[2][2]} | {matrix[0][2] + matrix[1][2]} |")
                for path in (ROOT / "research").glob("VECTORS*.md"):
                    self.assertIn(expected, path.read_text(encoding="utf8").splitlines(), path)

    def test_word_coverage_table(self):
        data = json.loads((ROOT / "research/results/coverage.json").read_bytes())
        for name, power in (("r685742-1024", 0), ("sqrt-1024", .5), ("quarter-1024", .25)):
            row = data["all"]["models"][name]
            matrix = row["matrix"]
            counts = [f[name]["word_nonzero"] for f in data["folds"]]
            expected = (f"| {power} | {sum(c['all'] for c in counts):,} | {sum(c['short'] for c in counts)} | "
                        f"{row['macro_f1']:.5f} | {data['short']['models'][name]['macro_f1']:.5f} | "
                        f"{matrix[2][2]} | {matrix[0][2] + matrix[1][2]} |")
            for path in (ROOT / "research").glob("VECTORS*.md"):
                self.assertIn(expected, path.read_text(encoding="utf8").splitlines(), path)
