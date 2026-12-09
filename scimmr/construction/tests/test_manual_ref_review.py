from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scimmr.construction.manual_ref_review import (
    _INDEX_HTML,
    ManualReferenceReviewService,
    ReviewPaper,
    create_manual_reference_review_app,
)


def _review_paper(paper_dir: Path, *, paper_id: str) -> ReviewPaper:
    return ReviewPaper(
        paper_id=paper_id,
        paper_dir=paper_dir,
        content_list_path=paper_dir / "content_list_v2.json",
        pdf_path=paper_dir / "origin.pdf",
        title=paper_id,
        page_count=1,
    )


class ManualReferenceReviewServiceTests(unittest.TestCase):
    def test_available_papers_drops_missing_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            keep_dir = root / "keep"
            keep_dir.mkdir()
            (keep_dir / "content_list_v2.json").write_text("[]", encoding="utf-8")
            (keep_dir / "origin.pdf").write_bytes(b"%PDF-1.4\n")

            missing_dir = root / "missing"
            missing_dir.mkdir()
            (missing_dir / "origin.pdf").write_bytes(b"%PDF-1.4\n")

            service = ManualReferenceReviewService.__new__(ManualReferenceReviewService)
            service.root = root
            service.shard_index = 1
            service.shard_count = 1
            service.exclude_roots = []
            service._prewarm_thread = None
            service.papers = {
                "keep": _review_paper(keep_dir, paper_id="keep"),
                "missing": _review_paper(missing_dir, paper_id="missing"),
            }

            available = service.available_papers()

        self.assertEqual([paper.paper_id for paper in available], ["keep"])
        self.assertEqual(sorted(service.papers), ["keep"])

    def test_require_paper_rejects_moved_paper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_dir = root / "paper_a"
            paper_dir.mkdir()
            (paper_dir / "content_list_v2.json").write_text("[]", encoding="utf-8")
            (paper_dir / "origin.pdf").write_bytes(b"%PDF-1.4\n")

            service = ManualReferenceReviewService.__new__(ManualReferenceReviewService)
            service.root = root
            service.shard_index = 1
            service.shard_count = 1
            service.exclude_roots = []
            service._prewarm_thread = None
            service.papers = {"paper_a": _review_paper(paper_dir, paper_id="paper_a")}

            (paper_dir / "content_list_v2.json").unlink()

            with self.assertRaises(KeyError):
                service.require_paper("paper_a")

        self.assertEqual(service.papers, {})


class ManualReferenceReviewRouteTests(unittest.TestCase):
    def test_api_papers_skips_missing_paper_without_failing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            keep_dir = root / "keep"
            keep_dir.mkdir()
            (keep_dir / "content_list_v2.json").write_text("[]", encoding="utf-8")
            (keep_dir / "origin.pdf").write_bytes(b"%PDF-1.4\n")

            keep_paper = _review_paper(keep_dir, paper_id="keep")
            missing_paper = _review_paper(root / "missing", paper_id="missing")

            class FakeService:
                def __init__(self, *_args, **_kwargs) -> None:
                    self.root = root
                    self.shard_index = 1
                    self.shard_count = 1
                    self.exclude_roots = []
                    self.papers = {
                        "keep": keep_paper,
                        "missing": missing_paper,
                    }

                def start_page_prewarm(self) -> None:
                    return None

                def available_papers(self) -> list[ReviewPaper]:
                    return [keep_paper, missing_paper]

                def paper_candidates(self, paper: ReviewPaper):
                    if paper.paper_id == "missing":
                        raise FileNotFoundError("paper moved out of candidate root")
                    return [], []

                def require_paper(self, paper_id: str) -> ReviewPaper:
                    if paper_id == "keep":
                        return keep_paper
                    raise KeyError(paper_id)

                def _drop_missing_paper(self, paper_id: str) -> None:
                    self.papers.pop(paper_id, None)

            with patch("scimmr.construction.manual_ref_review.ManualReferenceReviewService", FakeService):
                app = create_manual_reference_review_app(root)
                with app.app_context():
                    response = app.view_functions["api_papers"]()

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual([row["paper_id"] for row in payload["papers"]], ["keep"])


class ManualReferenceReviewTemplateTests(unittest.TestCase):
    def test_index_template_marks_completed_papers_green_only_when_checked(self) -> None:
        self.assertIn(".paper-item.completed {", _INDEX_HTML)
        self.assertIn("button.className = \"paper-item\" + (paper.completed ? \" completed\" : \"\")", _INDEX_HTML)
        self.assertIn("Mark Completed", _INDEX_HTML)

    def test_index_template_supports_extended_data_table_parsing(self) -> None:
        self.assertIn("Extended Data Table", _INDEX_HTML)
        self.assertIn('group: "Extended Data Table"', _INDEX_HTML)

    def test_index_template_inline_script_has_valid_javascript_syntax(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not available")
        script_start = _INDEX_HTML.index("<script>") + len("<script>")
        script_end = _INDEX_HTML.index("</script>")
        script = _INDEX_HTML[script_start:script_end]
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "manual_ref_review_inline.js"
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
