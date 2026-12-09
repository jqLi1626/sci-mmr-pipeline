from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scimmr.construction.manual_ref_review import ManualReferenceReviewService
from scimmr.construction.tools.prepare_manual_ref_random_sample import (
    VlmPaper,
    prepare_manual_ref_random_sample,
    sample_papers_by_discipline,
    scan_vlm_papers,
)


def _write_vlm_paper(root: Path, discipline: str, paper_id: str) -> Path:
    vlm_dir = root / discipline / paper_id / "vlm"
    vlm_dir.mkdir(parents=True)
    (vlm_dir / f"{paper_id}_content_list_v2.json").write_text("[]", encoding="utf-8")
    (vlm_dir / f"{paper_id}_origin.pdf").write_bytes(b"%PDF-1.4\n")
    return vlm_dir


class ScanVlmPapersTests(unittest.TestCase):
    def test_scan_vlm_papers_reads_expected_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vlm_dir = _write_vlm_paper(root, "biology", "e_0001")

            papers = scan_vlm_papers(root)

        self.assertEqual(sorted(papers), ["biology"])
        self.assertEqual([paper.paper_id for paper in papers["biology"]], ["e_0001"])
        paper = papers["biology"][0]
        self.assertEqual(paper.vlm_dir, vlm_dir.resolve())
        self.assertEqual(paper.content_list_path.name, "e_0001_content_list_v2.json")
        self.assertEqual(paper.origin_pdf_path.name, "e_0001_origin.pdf")


class SamplePapersTests(unittest.TestCase):
    def test_sample_papers_by_discipline_is_deterministic(self) -> None:
        papers = {
            "biology": [
                VlmPaper("biology", f"e_{index:04d}", Path(f"/tmp/bio/{index}"), Path(f"/tmp/bio/{index}/c.json"), Path(f"/tmp/bio/{index}/o.pdf"))
                for index in range(1, 6)
            ],
            "physics": [
                VlmPaper("physics", f"n_{index:04d}", Path(f"/tmp/phy/{index}"), Path(f"/tmp/phy/{index}/c.json"), Path(f"/tmp/phy/{index}/o.pdf"))
                for index in range(1, 6)
            ],
        }

        sampled_once = sample_papers_by_discipline(papers, sample_size=2, base_seed=20260610)
        sampled_twice = sample_papers_by_discipline(papers, sample_size=2, base_seed=20260610)

        self.assertEqual(sampled_once, sampled_twice)
        self.assertEqual({key: len(value) for key, value in sampled_once.items()}, {"biology": 2, "physics": 2})


class PrepareManualRefRandomSampleTests(unittest.TestCase):
    def test_prepare_manual_ref_random_sample_writes_manifest_and_review_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "0608_output"
            _write_vlm_paper(root, "biology", "e_0001")
            _write_vlm_paper(root, "biology", "e_0002")
            _write_vlm_paper(root, "physics", "n_0001")
            _write_vlm_paper(root, "physics", "n_0002")
            manifest_path = root / "sample_manifest.json"
            review_root = root / "manual_ref_random"

            summary = prepare_manual_ref_random_sample(
                input_root=root,
                manifest_path=manifest_path,
                review_root=review_root,
                sample_size=1,
                base_seed=20260610,
            )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["selected_counts"], {"biology": 1, "physics": 1})
            self.assertEqual(manifest["sample_size"], 1)
            self.assertEqual(manifest["base_seed"], 20260610)
            self.assertEqual(sorted(manifest["disciplines"]), ["biology", "physics"])
            for discipline, rows in manifest["disciplines"].items():
                self.assertEqual(rows["source_count"], 2)
                self.assertEqual(rows["selected_count"], 1)
                self.assertEqual(len(rows["selected_papers"]), 1)
                paper_id = rows["selected_papers"][0]["paper_id"]
                paper_dir = review_root / discipline / paper_id
                self.assertTrue((paper_dir / "content_list_v2.json").is_file())
                self.assertTrue((paper_dir / "origin.pdf").is_file())
                self.assertTrue(Path(rows["selected_papers"][0]["content_list_path"]).samefile(paper_dir / "content_list_v2.json"))
                self.assertTrue(Path(rows["selected_papers"][0]["origin_pdf_path"]).samefile(paper_dir / "origin.pdf"))

    def test_prepare_manual_ref_random_sample_requires_enough_papers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "0608_output"
            _write_vlm_paper(root, "biology", "e_0001")

            with self.assertRaises(ValueError):
                prepare_manual_ref_random_sample(
                    input_root=root,
                    manifest_path=root / "sample_manifest.json",
                    review_root=root / "manual_ref_random",
                    sample_size=2,
                    base_seed=20260610,
                )

    def test_prepare_output_is_compatible_with_manual_ref_review(self) -> None:
        class _FakeDoc:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def __len__(self) -> int:
                return 1

        class _FakeFitz:
            @staticmethod
            def open(_path: Path) -> _FakeDoc:
                return _FakeDoc()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "0608_output"
            _write_vlm_paper(root, "biology", "e_0001")
            _write_vlm_paper(root, "physics", "n_0001")
            review_root = root / "manual_ref_random"

            prepare_manual_ref_random_sample(
                input_root=root,
                manifest_path=root / "sample_manifest.json",
                review_root=review_root,
                sample_size=1,
                base_seed=20260610,
            )

            with patch("scimmr.construction.manual_ref_review._fitz_module", return_value=_FakeFitz):
                service = ManualReferenceReviewService(review_root)

            self.assertEqual(sorted(service.papers), ["biology/e_0001", "physics/n_0001"])


if __name__ == "__main__":
    unittest.main()
