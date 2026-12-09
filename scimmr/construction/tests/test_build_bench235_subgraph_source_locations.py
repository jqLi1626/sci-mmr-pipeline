from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scimmr.construction.tools.build_bench235_subgraph_source_locations import (
    build_content_blocks,
    match_reference_node,
    match_text_node,
)


class BuildBench235SubgraphSourceLocationsTests(unittest.TestCase):
    def test_reference_match_uses_manual_candidate_id_from_recorded_media_path(self) -> None:
        node = {
            "id": "table_1",
            "type": "table_ref",
            "caption_text": "Table 1: Host range summary",
            "media_path": "../reference_media/manual_cand_002.png",
        }
        candidates = [
            {
                "candidate_id": "manual_cand_002",
                "ref_type": "table_ref",
                "caption_text": "Table 3: Host range summary",
                "page_index": 6,
                "source_block_index": 4,
                "source_pages": [6],
                "source_bboxes": [[1, 2, 3, 4]],
                "doc_order": 2,
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_path = root / "content_list_v2.json"
            content_path.write_text("[]", encoding="utf-8")
            result = match_reference_node(
                node,
                candidates,
                qa_path=root / "candidate_01/multihop_qa_output.json",
                content_path=content_path,
            )

        self.assertEqual(result["match"]["status"], "exact")
        self.assertEqual(result["match"]["method"], "candidate_id_from_media_path")
        self.assertEqual(result["manual_candidate_id"], "manual_cand_002")
        self.assertEqual(result["location"]["primary_pdf_page"], 6)

    def test_content_blocks_keep_pdf_page_block_bbox_and_section(self) -> None:
        payload = [
            [
                {"type": "title", "content": {"title_content": [{"content": "Results"}]}, "bbox": [0, 0, 1, 1]},
                {
                    "type": "paragraph",
                    "content": {"paragraph_content": [{"content": "The measured value was 42 units."}]},
                    "bbox": [1, 2, 3, 4],
                },
            ]
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "content_list_v2.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            blocks = build_content_blocks(path)

        self.assertEqual(blocks[1]["pdf_page"], 1)
        self.assertEqual(blocks[1]["source_block_index_0_based"], 1)
        self.assertEqual(blocks[1]["bbox"], [1, 2, 3, 4])
        self.assertEqual(blocks[1]["section_title"], "Results")

    def test_text_match_marks_complete_source_sentence_exact(self) -> None:
        node = {
            "id": "e_1",
            "type": "evidence",
            "label": "The measured value was 42 units.",
        }
        blocks = [
            {
                "pdf_page": 3,
                "source_block_index_0_based": 7,
                "block_type": "paragraph",
                "bbox": [1, 2, 3, 4],
                "section_title": "Results",
                "text": "In the experiment, the measured value was 42 units. This supported the conclusion.",
            }
        ]
        result = match_text_node(node, blocks)

        self.assertEqual(result["match"]["status"], "exact")
        self.assertEqual(result["location"]["pdf_page"], 3)
        self.assertEqual(result["location"]["source_block_index_0_based"], 7)

    def test_unresolved_text_match_retains_best_review_candidate(self) -> None:
        node = {"id": "e_2", "type": "evidence", "label": "Quantum topology controls the response."}
        blocks = [
            {
                "pdf_page": 4,
                "source_block_index_0_based": 2,
                "block_type": "paragraph",
                "bbox": [1, 2, 3, 4],
                "section_title": "Methods",
                "text": "Bananas were stored at room temperature.",
            }
        ]
        result = match_text_node(node, blocks)

        self.assertEqual(result["match"]["status"], "unresolved")
        self.assertIsNone(result["location"])
        self.assertEqual(result["alternatives"][0]["pdf_page"], 4)
        self.assertEqual(result["alternatives"][0]["source_block_index_0_based"], 2)


if __name__ == "__main__":
    unittest.main()
