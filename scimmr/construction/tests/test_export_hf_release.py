from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

from scimmr.construction.tools.export_hf_release import (
    PACKAGE_ROOT,
    _clean_row,
    _clean_value,
    _identifier_info,
    _tasks,
    export,
)


def _csv_text(fieldnames: list[str], row: dict[str, object]) -> str:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerow(row)
    return stream.getvalue()


class ExportHfReleaseTests(unittest.TestCase):
    def _write_fixture(self, path: Path, article_id: str = "PMC123") -> None:
        sample_fields = [
            "key",
            "discipline",
            "article",
            "candidate_id",
            "article_group_id",
            "primary_subfield",
            "fine_subfield",
            "material_type",
            "difficulty_band",
            "question_text",
            "gold_answer",
            "reasoning_outline",
            "response_requirements_json",
            "focal_claim_id",
            "selected_reference_ids_json",
        ]
        sample = {
            "key": f"biology::{article_id}::candidate_01",
            "discipline": "biology",
            "article": article_id,
            "candidate_id": "candidate_01",
            "article_group_id": f"biology::{article_id}",
            "primary_subfield": "test",
            "fine_subfield": "test",
            "material_type": "figure_only",
            "difficulty_band": "easy",
            "question_text": "What does Figure 1 show?",
            "gold_answer": "It shows the result.",
            "reasoning_outline": "Read Figure 1.",
            "response_requirements_json": '{"require_evidence_attribution":true}',
            "focal_claim_id": "claim_1",
            "selected_reference_ids_json": '["image_1"]',
        }
        reference_fields = [
            "key",
            "reference_use_index",
            "reference_id",
            "reference_type",
            "linked_evidence_node_count",
            "caption_text",
            "citation_hint",
            "media_id",
            "media_path",
            "image_width",
            "image_height",
            "image_format",
            "image_bytes",
            "manual_subfigure_count",
            "manual_annotation_status",
            "manual_annotation_match_method",
            "manual_annotation_source",
            "chart_subtype",
            "series_or_column_count",
            "legend_present",
            "text_density",
            "requires_color_discrimination",
            "visual_complexity_notes",
        ]
        reference = {
            "key": sample["key"],
            "reference_use_index": 1,
            "reference_id": "image_1",
            "reference_type": "figure",
            "linked_evidence_node_count": 1,
            "caption_text": "Figure 1 caption",
            "citation_hint": "Figure 1",
            "media_id": "media_1",
            "media_path": "media/media_1.png",
            "image_width": 1,
            "image_height": 1,
            "image_format": "PNG",
            "image_bytes": 68,
            "manual_subfigure_count": 1,
            "manual_annotation_status": "matched",
            "manual_annotation_match_method": "fixture",
            "manual_annotation_source": "fixture",
        }
        evidence_fields = [
            "key",
            "evidence_id",
            "label",
            "original_label",
            "visual_evidence_text",
            "visual_support_status",
            "citation",
            "source_reference_ids_json",
            "source_reference_types_json",
            "key_region_bbox_json",
        ]
        evidence = {
            "key": sample["key"],
            "evidence_id": "evidence_1",
            "label": "An observation",
            "original_label": "An observation",
            "visual_evidence_text": "The plotted value rises.",
            "visual_support_status": "supported",
            "citation": "Figure 1",
            "source_reference_ids_json": '["image_1"]',
            "source_reference_types_json": '["figure"]',
            "key_region_bbox_json": "[0.0,0.0,1.0,1.0]",
        }
        generic_fields = ["key"]
        generic = {"key": sample["key"]}
        media_manifest_fields = [
            "media_id",
            "media_path",
            "sha256",
            "image_width",
            "image_height",
            "image_format",
            "image_bytes",
            "reference_use_count",
            "sample_count",
        ]
        media_manifest = {
            "media_id": "media_1",
            "media_path": "media/media_1.png",
            "sha256": "not-exported",
            "image_width": 1,
            "image_height": 1,
            "image_format": "PNG",
            "image_bytes": 68,
            "reference_use_count": 1,
            "sample_count": 1,
        }
        graph = {
            "key": sample["key"],
            "schema": "bench_v2_selected_reasoning_witness_v1",
            "focal_claim_id": "claim_1",
            "selected_reference_ids": ["image_1"],
            "nodes": [
                {"id": "claim_1", "type": "claim", "label": "The claim"},
                {"id": "evidence_1", "type": "evidence", "label": "The evidence", "visual_support_status": "supported"},
                {"id": "image_1", "type": "figure_ref", "label": "The figure"},
            ],
            "edges": [
                {"source": "claim_1", "target": "evidence_1", "type": "supported_by"},
                {"source": "evidence_1", "target": "image_1", "type": "proven_by"},
            ],
        }
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            root = f"{PACKAGE_ROOT}/"
            archive.writestr(root + "data/samples.csv", _csv_text(sample_fields, sample))
            for name in (
                "sample_features",
                "claim_nodes",
                "established_basis_nodes",
                "construction_provenance",
            ):
                archive.writestr(root + f"data/{name}.csv", _csv_text(generic_fields, generic))
            step = {
                "key": sample["key"], "step": 1, "step_kind": "observation",
                "derived_node_id": "evidence_1", "derived_statement": "The plotted value rises.",
                "source_reference_ids_json": '["image_1"]',
                "source_node_ids_json": '["image_1"]',
                "dependency_step_ids_json": "[]", "requires_all_inputs": "true",
            }
            archive.writestr(root + "data/reasoning_steps.csv", _csv_text(list(step), step))
            archive.writestr(root + "data/references.csv", _csv_text(reference_fields, reference))
            archive.writestr(root + "data/evidence_nodes.csv", _csv_text(evidence_fields, evidence))
            archive.writestr(root + "data/graphs.jsonl", json.dumps(graph) + "\n")
            archive.writestr(root + "media_manifest.csv", _csv_text(media_manifest_fields, media_manifest))
            # A tiny valid PNG-like payload is sufficient for copy/path tests.
            archive.writestr(root + "media/media_1.png", b"fixture-media")

    def test_identifier_and_unicode_helpers(self) -> None:
        self.assertEqual(_identifier_info("PMC123"), ("pmc", "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/"))
        self.assertEqual(
            _identifier_info("10.1101_2020.01.02.123456"),
            ("doi", "https://doi.org/10.1101/2020.01.02.123456"),
        )
        from collections import Counter

        counter = Counter()
        affected: set[str] = set()
        self.assertEqual(_clean_value("x\u0003b1", counter, affected), "xα")
        self.assertEqual(counter["normalized_unicode_sequences"], 1)
        self.assertEqual(_clean_value("x\x00d7y", counter, affected), "x×y")

    def test_public_questions_use_standard_notation(self) -> None:
        rows = [
            {
                "key": "physics::2404.03001v4::candidate_04",
                "article": "2404.03001v4",
                "candidate_id": "candidate_04",
                "article_group_id": "physics::2404.03001v4",
                "discipline": "physics",
                "primary_subfield": "test",
                "fine_subfield": "test",
                "material_type": "figure_only",
                "difficulty_band": "medium",
                "question_text": "What does Lyαʥ imply?",
                "response_requirements_json": "{}",
                "selected_reference_ids_json": "[]",
            },
            {
                "key": "physics::phase5_oa_20260612__0028::candidate_01",
                "article": "phase5_oa_20260612__0028",
                "candidate_id": "candidate_01",
                "article_group_id": "physics::phase5_oa_20260612__0028",
                "discipline": "physics",
                "primary_subfield": "test",
                "fine_subfield": "test",
                "material_type": "figure_only",
                "difficulty_band": "easy",
                "question_text": "How does the �-point change?",
                "response_requirements_json": "{}",
                "selected_reference_ids_json": "[]",
            },
        ]
        cleaned = [_clean_row(row, Counter(), set()) for row in rows]
        tasks = _tasks(cleaned, [], restricted=False)
        self.assertEqual(tasks[0]["question"], "What does Lyα imply?")
        self.assertEqual(tasks[1]["question"], "How does the Γ-point change?")

    def test_export_separates_public_and_restricted_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "handoff.zip"
            output = root / "release"
            self._write_fixture(archive)
            validation = export(archive, output, include_media=True, overwrite=False)

            public = json.loads((output / "public_candidate/benchmark.jsonl").read_text().splitlines()[0])
            restricted = json.loads((output / "restricted_candidate/benchmark.jsonl").read_text().splitlines()[0])
            self.assertNotIn("gold_answer", public)
            self.assertEqual(public["id"], "biology::article_0001::candidate_01")
            self.assertEqual(public["article_id"], "article_0001")
            source = json.loads((output / "public_candidate/metadata/source_manifest.jsonl").read_text())
            self.assertEqual(source["article_id"], "article_0001")
            self.assertEqual(source["source_url"], "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/")
            self.assertIn("license: cc-by-4.0", (output / "public_candidate/README.md").read_text())
            self.assertIn("third-party", (output / "restricted_candidate/LICENSE").read_text())
            self.assertEqual(public["reference_ids"], ["image_1"])
            self.assertEqual(public["response_requirements"], {"require_evidence_attribution": True})
            self.assertEqual(restricted["gold_answer"], "It shows the result.")
            self.assertFalse((output / "restricted_candidate/metadata/construction_provenance.jsonl").exists())
            self.assertFalse((output / "restricted_candidate/metadata/sample_features.jsonl").exists())
            self.assertTrue((output / "restricted_candidate/media/media_1.png").is_file())
            self.assertEqual(validation["counts"]["copied_media"], 1)
            self.assertEqual(validation["quality_flags"]["metadata_scan"]["control_characters"], 0)
            restricted_manifest = json.loads(
                (output / "restricted_candidate/metadata/media_manifest.jsonl").read_text().splitlines()[0]
            )
            self.assertNotIn("sha256", restricted_manifest)
            from scimmr.inference.core.qa_loader import load_task_view
            from scimmr.inference.core.media import resolve_reference_media_paths
            from scimmr.evaluation.core.evaluation_loader import load_samples_from_qa_json

            qa_path = output / "restricted_candidate/qa/article_0001/candidate_01/multihop_qa_output.json"
            task = load_task_view(qa_path)
            self.assertEqual(task.question, public["question"])
            self.assertEqual(task.selected_reference_ids, ["image_1"])
            self.assertEqual(len(task.evidence_steps), 1)
            paths = resolve_reference_media_paths(task.reference_nodes["image_1"], base_dir=qa_path.parent)
            self.assertTrue(paths[0].is_file())
            samples = load_samples_from_qa_json(qa_path)
            self.assertEqual(samples[0][0].standard_answer, "It shows the result.")
            self.assertEqual(samples[0][0].required_evidence_nodes, ["evidence_1"])
            for path in (output / "restricted_candidate").rglob("*"):
                if path.suffix in {".json", ".jsonl"}:
                    self.assertNotIn('"visual_support_status"', path.read_text(), str(path))
            evidence = json.loads((output / "restricted_candidate/metadata/evidence_nodes.jsonl").read_text())
            self.assertEqual(evidence["visual_evidence_text"], "The plotted value rises.")

    def test_release_ids_link_all_tables_without_collection_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "source.zip"
            output = root / "release"
            internal_id = "collection_batch_20260612__0017"
            self._write_fixture(archive, article_id=internal_id)
            export(archive, output, include_media=False, overwrite=False)
            task_id = "biology::article_0001::candidate_01"
            for folder in ("public_candidate", "restricted_candidate"):
                for path in (output / folder).rglob("*"):
                    if not path.is_file():
                        continue
                    text = path.read_text()
                    self.assertNotIn(internal_id, text, str(path))
                    if path.suffix == ".jsonl":
                        for line in text.splitlines():
                            row = json.loads(line)
                            for field in ("key", "task_id", "id"):
                                if field in row:
                                    self.assertEqual(row[field], task_id)

    def test_overwrite_preserves_existing_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "handoff.zip"
            output = root / "release"
            self._write_fixture(archive)
            export(archive, output, include_media=False, overwrite=False)
            note = output / "review-note.txt"
            note.write_text("retain this review", encoding="utf-8")
            export(archive, output, include_media=False, overwrite=True)
            backups = list(root.glob("release.backup-*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual((backups[0] / note.name).read_text(), "retain this review")

    def test_export_can_omit_review_media(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            archive = root / "handoff.zip"
            output = root / "release"
            self._write_fixture(archive)
            validation = export(archive, output, include_media=False, overwrite=False)
            self.assertEqual(validation["counts"]["copied_media"], 0)
            self.assertFalse((output / "restricted_candidate/media").exists())
            self.assertTrue(validation["checks"]["media_paths_resolve"])


if __name__ == "__main__":
    unittest.main()
