from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scimmr.construction.tools.standardize_other_inputs import standardize_article_dir


class StandardizeOtherInputsTests(unittest.TestCase):
    def test_standardize_article_dir_moves_vlm_files_to_article_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "paper-123"
            legacy_dir = article_dir / "vlm"
            (legacy_dir / "images").mkdir(parents=True)
            (legacy_dir / "paper-123_content_list_v2.json").write_text("[]", encoding="utf-8")
            (legacy_dir / "paper-123_content_list.json").write_text("[]", encoding="utf-8")
            (legacy_dir / "paper-123_model.json").write_text("{}", encoding="utf-8")
            (legacy_dir / "images" / "a.jpg").write_bytes(b"jpg")

            stats = standardize_article_dir(article_dir)

            self.assertEqual(stats["moved"], 4)
            self.assertFalse((article_dir / "vlm").exists())
            self.assertTrue((article_dir / "content_list_v2.json").is_file())
            self.assertTrue((article_dir / "content_list.json").is_file())
            self.assertTrue((article_dir / "model.json").is_file())
            self.assertTrue((article_dir / "images" / "a.jpg").is_file())

    def test_standardize_article_dir_supports_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "paper-123"
            legacy_dir = article_dir / "vlm"
            legacy_dir.mkdir(parents=True)
            (legacy_dir / "paper-123_content_list_v2.json").write_text("[]", encoding="utf-8")

            stats = standardize_article_dir(article_dir, dry_run=True)

            self.assertEqual(stats["planned"], 1)
            self.assertTrue((legacy_dir / "paper-123_content_list_v2.json").exists())
            self.assertFalse((article_dir / "content_list_v2.json").exists())


if __name__ == "__main__":
    unittest.main()
