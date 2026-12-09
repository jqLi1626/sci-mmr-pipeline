from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scimmr.construction.benchmark_subfigure_review import (
    _INDEX_HTML,
    BenchmarkSubfigureReviewService,
    create_benchmark_subfigure_review_app,
)


def _write_test_png(path: Path, *, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (48, 32), color=color)
    image.save(path)


class BenchmarkSubfigureReviewServiceTests(unittest.TestCase):
    def test_service_scans_images_and_loads_existing_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "benchmark"
            image_a = root / "biology" / "paper_a" / "images" / "manual_cand_001.png"
            image_b = root / "chemistry" / "paper_b" / "images" / "manual_cand_002.png"
            _write_test_png(image_a, color=(220, 90, 90))
            _write_test_png(image_b, color=(90, 120, 220))
            annotations_path = root / "subfigure_annotations.json"
            annotations_path.write_text(
                json.dumps(
                    {
                        "annotations": {
                            "biology/paper_a/images/manual_cand_001.png": {
                                "subfigure_count": 4,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            service = BenchmarkSubfigureReviewService(root, annotations_path=annotations_path)
            entries = service.list_entries()

        self.assertEqual(len(entries), 2)
        by_key = {entry.key: entry for entry in entries}
        self.assertEqual(by_key["biology/paper_a/images/manual_cand_001.png"].subfigure_count, 4)
        self.assertIsNone(by_key["chemistry/paper_b/images/manual_cand_002.png"].subfigure_count)

    def test_update_annotation_persists_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "benchmark"
            image_a = root / "physics" / "paper_c" / "images" / "manual_cand_003.png"
            _write_test_png(image_a, color=(60, 180, 90))
            annotations_path = root / "subfigure_annotations.json"
            service = BenchmarkSubfigureReviewService(root, annotations_path=annotations_path)

            updated = service.update_annotation("physics/paper_c/images/manual_cand_003.png", 6)

            payload = json.loads(annotations_path.read_text(encoding="utf-8"))

        self.assertEqual(updated.subfigure_count, 6)
        self.assertEqual(
            payload["annotations"]["physics/paper_c/images/manual_cand_003.png"]["subfigure_count"],
            6,
        )


class BenchmarkSubfigureReviewRouteTests(unittest.TestCase):
    def test_api_lists_entries_saves_annotation_and_serves_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "benchmark"
            image_a = root / "computer" / "paper_d" / "images" / "manual_cand_004.png"
            _write_test_png(image_a, color=(150, 70, 200))
            annotations_path = root / "subfigure_annotations.json"

            app = create_benchmark_subfigure_review_app(root, annotations_path=annotations_path)
            client = app.test_client()

            list_resp = client.get("/api/entries")
            save_resp = client.post(
                "/api/entries/computer/paper_d/images/manual_cand_004.png",
                json={"subfigure_count": 3},
            )
            image_resp = client.get("/api/entries/computer/paper_d/images/manual_cand_004.png/image")

            payload = json.loads(annotations_path.read_text(encoding="utf-8"))

        self.assertEqual(list_resp.status_code, 200)
        list_payload = list_resp.get_json()
        self.assertEqual(list_payload["stats"]["total"], 1)
        self.assertEqual(list_payload["stats"]["completed"], 0)
        self.assertEqual(
            list_payload["entries"][0]["image_url"],
            "api/entry-image?key=computer%2Fpaper_d%2Fimages%2Fmanual_cand_004.png",
        )
        self.assertEqual(
            list_payload["entries"][0]["save_url"],
            "api/entry-annotation?key=computer%2Fpaper_d%2Fimages%2Fmanual_cand_004.png",
        )
        self.assertEqual(save_resp.status_code, 200)
        self.assertEqual(save_resp.get_json()["entry"]["subfigure_count"], 3)
        self.assertEqual(image_resp.status_code, 200)
        self.assertEqual(image_resp.mimetype, "image/png")
        self.assertEqual(
            payload["annotations"]["computer/paper_d/images/manual_cand_004.png"]["subfigure_count"],
            3,
        )


class BenchmarkSubfigureReviewTemplateTests(unittest.TestCase):
    def test_index_template_mentions_subfigure_controls(self) -> None:
        self.assertIn("Subfigure Count Review", _INDEX_HTML)
        self.assertIn("subfigure-count-input", _INDEX_HTML)
        self.assertIn("Save Count", _INDEX_HTML)
        self.assertIn("image failed to load", _INDEX_HTML.lower())
        self.assertIn("entry.image_url", _INDEX_HTML)
        self.assertIn("Open image directly", _INDEX_HTML)
        self.assertIn("image-url-code", _INDEX_HTML)
        self.assertIn('saveButtonEl.addEventListener("click", () => moveCurrent(1, true));', _INDEX_HTML)

    def test_index_template_inline_script_has_valid_javascript_syntax(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not available")
        script_start = _INDEX_HTML.index("<script>") + len("<script>")
        script_end = _INDEX_HTML.index("</script>")
        script = _INDEX_HTML[script_start:script_end]
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "benchmark_subfigure_review_inline.js"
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
