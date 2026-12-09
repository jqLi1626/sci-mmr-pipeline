from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scimmr.construction.shared.article_dir_names import (
    ARTICLE_DIR_ID_MARKER,
    build_article_dirname,
    extract_article_id_from_dirname,
)


def _write_title_inputs(
    repo_root: Path,
    *,
    override_rows: list[dict[str, str]] | None = None,
    taxonomy_rows: list[dict[str, str]] | None = None,
) -> None:
    eval_dir = repo_root / "data" / "output" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    override_path = eval_dir / "article_title_manual_overrides.csv"
    taxonomy_path = eval_dir / "full_corpus_article_taxonomy_online.csv"
    with override_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "discipline",
                "article_id",
                "current_title",
                "override_title",
                "reason",
                "source_markdown_path",
            ],
        )
        writer.writeheader()
        writer.writerows(override_rows or [])
    with taxonomy_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "discipline",
                "article_id",
                "title",
            ],
        )
        writer.writeheader()
        writer.writerows(taxonomy_rows or [])


class ArticleDirNameTests(unittest.TestCase):
    def test_build_article_dirname_prefers_override_and_keeps_article_id_parseable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            _write_title_inputs(
                repo_root,
                override_rows=[
                    {
                        "discipline": "computer",
                        "article_id": "paper-123",
                        "current_title": "Abstract",
                        "override_title": "Better Paper Title",
                        "reason": "generic_or_empty_title",
                        "source_markdown_path": "",
                    }
                ],
                taxonomy_rows=[
                    {
                        "discipline": "computer",
                        "article_id": "paper-123",
                        "title": "Taxonomy Title",
                    }
                ],
            )

            dirname = build_article_dirname("computer", "paper-123", repo_root=repo_root)

        self.assertEqual(dirname, f"Better_Paper_Title{ARTICLE_DIR_ID_MARKER}paper-123")
        self.assertEqual(extract_article_id_from_dirname(dirname), "paper-123")

    def test_build_article_dirname_falls_back_to_article_id_for_placeholder_titles(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            _write_title_inputs(
                repo_root,
                taxonomy_rows=[
                    {
                        "discipline": "biology",
                        "article_id": "n_0077",
                        "title": "n 0077",
                    }
                ],
            )

            dirname = build_article_dirname("biology", "n_0077", repo_root=repo_root)

        self.assertEqual(dirname, "n_0077")


if __name__ == "__main__":
    unittest.main()
