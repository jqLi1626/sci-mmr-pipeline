from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scimmr.construction.title_override_review import (
    _INDEX_HTML,
    TitleOverrideReviewService,
    create_title_override_review_app,
)


def _write_override_csv(path: Path) -> None:
    rows = [
        {
            "discipline": "biology",
            "article_id": "paper_a",
            "current_title": "Abstract",
            "override_title": "",
            "reason": "generic_or_empty_title",
            "source_markdown_path": str(path.parent / "paper_a" / "paper_a.md"),
        },
        {
            "discipline": "physics",
            "article_id": "paper_b",
            "current_title": "n 0001",
            "override_title": "Existing Title",
            "reason": "internal_code_title",
            "source_markdown_path": str(path.parent / "paper_b"),
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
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
        writer.writerows(rows)


def _write_test_pdf(path: Path) -> None:
    import fitz  # type: ignore

    with fitz.open() as doc:
        page = doc.new_page(width=300, height=400)
        page.insert_text((40, 60), "Paper Preview", fontsize=18)
        doc.save(path)


class TitleOverrideReviewServiceTests(unittest.TestCase):
    def test_load_entries_marks_missing_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "article_title_manual_overrides.csv"
            _write_override_csv(csv_path)
            paper_a = root / "paper_a"
            paper_b = root / "paper_b"
            paper_a.mkdir()
            paper_b.mkdir()
            (paper_a / "paper_a.md").write_text("# Paper A\n", encoding="utf-8")
            _write_test_pdf(paper_a / "origin.pdf")

            service = TitleOverrideReviewService(csv_path)
            entries = service.list_entries()
            self.assertEqual(len(entries), 2)
            by_id = {entry.article_id: entry for entry in entries}
            self.assertTrue(by_id["paper_a"].has_pdf)
            self.assertIsNotNone(by_id["paper_a"].pdf_path)
            self.assertFalse(by_id["paper_b"].has_pdf)
            self.assertIsNone(by_id["paper_b"].pdf_path)

    def test_update_override_title_persists_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "article_title_manual_overrides.csv"
            _write_override_csv(csv_path)
            paper_a = root / "paper_a"
            paper_a.mkdir()
            (paper_a / "paper_a.md").write_text("# Paper A\n", encoding="utf-8")
            _write_test_pdf(paper_a / "origin.pdf")

            service = TitleOverrideReviewService(csv_path)
            service.update_override_title("biology:paper_a", "Resolved Paper A Title")

            with csv_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        updated = next(row for row in rows if row["article_id"] == "paper_a")
        self.assertEqual(updated["override_title"], "Resolved Paper A Title")


class TitleOverrideReviewRouteTests(unittest.TestCase):
    def test_api_entries_and_save_route(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "article_title_manual_overrides.csv"
            _write_override_csv(csv_path)
            paper_a = root / "paper_a"
            paper_a.mkdir()
            (paper_a / "paper_a.md").write_text("# Paper A\n", encoding="utf-8")
            _write_test_pdf(paper_a / "origin.pdf")

            app = create_title_override_review_app(csv_path)
            client = app.test_client()

            list_resp = client.get("/api/entries")
            detail_resp = client.get("/api/entries/biology%3Apaper_a")
            save_resp = client.post(
                "/api/entries/biology%3Apaper_a",
                json={"override_title": "Resolved Paper A Title"},
            )

            image_resp = client.get("/api/entries/biology%3Apaper_a/pages/1/image")
            text_resp = client.get("/api/entries/biology%3Apaper_a/pages/1/text")
            missing_pdf_resp = client.get("/api/entries/physics%3Apaper_b/pdf")

            with csv_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(list_resp.status_code, 200)
        list_payload = list_resp.get_json()
        self.assertEqual(len(list_payload["entries"]), 2)
        self.assertEqual(detail_resp.status_code, 200)
        self.assertEqual(detail_resp.get_json()["page_count"], 1)
        self.assertEqual(save_resp.status_code, 200)
        self.assertEqual(image_resp.status_code, 200)
        self.assertEqual(image_resp.mimetype, "image/png")
        self.assertEqual(text_resp.status_code, 200)
        text_payload = text_resp.get_json()
        self.assertEqual(text_payload["page_width"], 300.0)
        self.assertTrue(text_payload["spans"])
        self.assertEqual(missing_pdf_resp.status_code, 404)
        updated = next(row for row in rows if row["article_id"] == "paper_a")
        self.assertEqual(updated["override_title"], "Resolved Paper A Title")


class TitleOverrideReviewTemplateTests(unittest.TestCase):
    def test_index_template_mentions_missing_pdf_warning(self) -> None:
        self.assertIn("Missing local PDF", _INDEX_HTML)
        self.assertIn("override-title-input", _INDEX_HTML)
        self.assertIn("text-layer", _INDEX_HTML)
        self.assertIn("text-layer", _INDEX_HTML)

    def test_index_template_inline_script_has_valid_javascript_syntax(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not available")
        script_start = _INDEX_HTML.index("<script>") + len("<script>")
        script_end = _INDEX_HTML.index("</script>")
        script = _INDEX_HTML[script_start:script_end]
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "title_override_review_inline.js"
            script_path.write_text(script, encoding="utf-8")
            result = subprocess.run(
                [node, "--check", str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
