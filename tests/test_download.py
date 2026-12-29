from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.download import fetch, sources


class DataTests(unittest.TestCase):
    def test_minimal_and_extended_archives(self):
        self.assertEqual(len(list(sources())), 3)
        self.assertEqual(len(list(sources(True))), 7)
        for name, digest, url in sources(True):
            self.assertEqual(name, Path(name).name)
            self.assertEqual(len(digest), 64)
            self.assertTrue(url.startswith("https://"))

    def test_corrupt_files_are_not_accepted_or_replaced(self):
        contents = b"example"
        checksum = sha256(contents).hexdigest()
        with tempfile.TemporaryDirectory() as root, patch("research.download.subprocess.run") as curl:
            path = Path(root) / "file"
            path.write_bytes(contents)
            args = (path.parent, path.name, checksum, "https://example.org")
            fetch(*args)
            path.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                fetch(*args)
            self.assertEqual(path.read_bytes(), b"invalid")
            curl.assert_not_called()
            path.unlink()
            curl.side_effect = lambda cmd, **_: Path(cmd[-2]).write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                fetch(*args)
            self.assertFalse(path.exists())
