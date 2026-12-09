from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scimmr.construction.core.graph.extract import (
    _apply_reference_resolution,
    _build_reference_rebuild_feedback,
    _cleanup_legacy_extract_artifacts,
    _ensure_node_defaults,
    _graph_ref_context,
    _merge_selected_reference_contexts,
    _reference_citation_keys,
    _reference_series_keys,
    _review_candidates_for_graph_ref,
    _sanitize_reference_links,
    _prune_null_node_fields,
    _write_extract_debug_artifacts,
    extract_argument_graph_raw,
    rewrite_reference_evidence_visual_raw,
    run_argument_extract,
)
from scimmr.construction.core.graph.normalize import normalize_argument_graph, prune_unclaimed_evidence_nodes


class NormalizeArgumentGraphTests(unittest.TestCase):
    def test_knowledge_supports_claims_and_visual_sources_anchor_evidence(self) -> None:
        doc = normalize_argument_graph(
            {
                "nodes": [
                    {"id": "c1", "type": "claim", "label": "interpretation"},
                    {"id": "e1", "type": "evidence", "label": "observation"},
                    {"id": "f1", "type": "figure_ref", "label": "measurement"},
                    {"id": "k1", "type": "established_basis", "label": "prior knowledge"},
                ],
                "edges": [
                    {"source": "c1", "target": "e1", "type": "supported_by"},
                    {"source": "c1", "target": "k1", "type": "supported_by"},
                    {"source": "e1", "target": "f1", "type": "proven_by"},
                    {"source": "e1", "target": "k1", "type": "proven_by"},
                ],
            },
            article_id="a1", content_list_path="content.json", text_truncated=False,
            body_char_count=100, reference_inventory_count=1, max_chars_applied=None,
        )
        keys = {(edge["source"], edge["target"], edge["type"]) for edge in doc["edges"]}
        self.assertIn(("c1", "k1", "supported_by"), keys)
        self.assertIn(("e1", "f1", "proven_by"), keys)
        self.assertNotIn(("e1", "k1", "proven_by"), keys)
        self.assertEqual(doc["meta"]["invalid_proven_by_edges"], 1)
        self.assertEqual(doc["meta"]["evidence_missing_ref_proven_by"], 0)
        self.assertEqual(doc["meta"]["established_basis_without_incoming_support"], 0)

    def test_prune_unclaimed_evidence_nodes_drops_orphan_evidence_and_its_edges(self) -> None:
        data = {
            "nodes": [
                {"id": "c1", "type": "claim", "label": "claim"},
                {"id": "e1", "type": "evidence", "label": "kept evidence"},
                {"id": "e2", "type": "evidence", "label": "orphan evidence"},
                {"id": "f1", "type": "figure_ref", "label": "figure 1"},
                {"id": "f2", "type": "figure_ref", "label": "figure 2"},
            ],
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "f1", "type": "proven_by"},
                {"source": "e2", "target": "f2", "type": "proven_by"},
            ],
        }

        out, meta = prune_unclaimed_evidence_nodes(data)
        node_ids = {node["id"] for node in out["nodes"]}
        edge_keys = {(edge["source"], edge["target"], edge["type"]) for edge in out["edges"]}

        self.assertEqual(meta["pruned_unclaimed_evidence_nodes"], 1)
        self.assertEqual(meta["pruned_unclaimed_evidence_ids"], ["e2"])
        self.assertIn("e1", node_ids)
        self.assertNotIn("e2", node_ids)
        self.assertIn(("c1", "e1", "supported_by"), edge_keys)
        self.assertIn(("e1", "f1", "proven_by"), edge_keys)
        self.assertNotIn(("e2", "f2", "proven_by"), edge_keys)

    def test_supported_by_allows_direct_established_basis(self) -> None:
        doc = normalize_argument_graph(
            {
                "article_summary": "summary",
                "nodes": [
                    {"id": "c1", "type": "claim", "label": "claim"},
                    {"id": "b1", "type": "established_basis", "label": "basis"},
                ],
                "edges": [
                    {"source": "c1", "target": "b1", "type": "supported_by"},
                ],
            },
            article_id="a1",
            discipline="biology",
            prompt_profile="biology",
            content_list_path="/tmp/content.json",
            text_truncated=False,
            body_char_count=100,
            reference_inventory_count=0,
            max_chars_applied=None,
        )

        self.assertEqual(doc["edges"], [{"source": "c1", "target": "b1", "type": "supported_by"}])
        self.assertEqual(doc["meta"]["invalid_supported_by_edges"], 0)
        self.assertEqual(doc["meta"]["established_basis_without_incoming_support"], 0)

    def test_invalid_supported_by_from_table_is_dropped(self) -> None:
        doc = normalize_argument_graph(
            {
                "article_summary": "summary",
                "nodes": [
                    {"id": "c1", "type": "claim", "label": "claim"},
                    {"id": "e1", "type": "evidence", "label": "evidence"},
                    {"id": "t1", "type": "table_ref", "label": "table"},
                ],
                "edges": [
                    {"source": "c1", "target": "e1", "type": "supported_by"},
                    {"source": "c1", "target": "t1", "type": "supported_by"},
                ],
            },
            article_id="a1",
            discipline="biology",
            prompt_profile="biology",
            content_list_path="/tmp/content.json",
            text_truncated=False,
            body_char_count=100,
            reference_inventory_count=1,
            max_chars_applied=None,
        )

        self.assertEqual(doc["edges"], [{"source": "c1", "target": "e1", "type": "supported_by"}])
        self.assertEqual(doc["meta"]["invalid_supported_by_edges"], 1)

    def test_multi_ref_evidence_is_rejected_by_normalization(self) -> None:
        doc = normalize_argument_graph(
            {
                "article_summary": "summary",
                "nodes": [
                    {"id": "e1", "type": "evidence", "label": "evidence"},
                    {"id": "f1", "type": "figure_ref", "label": "figure"},
                    {"id": "t1", "type": "table_ref", "label": "table"},
                ],
                "edges": [
                    {"source": "e1", "target": "f1", "type": "proven_by"},
                    {"source": "e1", "target": "t1", "type": "proven_by"},
                ],
            },
            article_id="a1",
            discipline="biology",
            prompt_profile="biology",
            content_list_path="/tmp/content.json",
            text_truncated=False,
            body_char_count=100,
            reference_inventory_count=2,
            max_chars_applied=None,
        )

        self.assertEqual(doc["edges"], [])
        self.assertEqual(doc["meta"]["evidence_multiple_ref_proven_by"], 1)
        self.assertEqual(doc["meta"]["evidence_missing_ref_proven_by"], 1)
        self.assertEqual(doc["meta"]["invalid_proven_by_edges"], 2)

    def test_single_ref_can_prove_multiple_evidences(self) -> None:
        doc = normalize_argument_graph(
            {
                "article_summary": "summary",
                "nodes": [
                    {"id": "e1", "type": "evidence", "label": "evidence 1"},
                    {"id": "e2", "type": "evidence", "label": "evidence 2"},
                    {"id": "f1", "type": "figure_ref", "label": "figure"},
                ],
                "edges": [
                    {"source": "e1", "target": "f1", "type": "proven_by"},
                    {"source": "e2", "target": "f1", "type": "proven_by"},
                ],
            },
            article_id="a1",
            discipline="biology",
            prompt_profile="biology",
            content_list_path="/tmp/content.json",
            text_truncated=False,
            body_char_count=100,
            reference_inventory_count=1,
            max_chars_applied=None,
        )

        self.assertEqual(len(doc["edges"]), 2)
        self.assertEqual(doc["meta"]["ref_nodes_with_multiple_evidence"], 1)
        self.assertEqual(doc["meta"]["max_evidence_per_ref"], 2)


class ReferenceResolutionTests(unittest.TestCase):
    def test_graph_ref_context_collects_neighboring_evidence_and_claims(self) -> None:
        data = {
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "Main conclusion"},
                    {"id": "e1", "type": "evidence", "label": "Observed lift in benchmark score"},
                    {"id": "graph_ref_1", "type": "figure_ref", "label": "Score figure"},
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "graph_ref_1", "type": "proven_by"},
            ],
        }

        evidence_labels, claim_labels = _graph_ref_context(data, "graph_ref_1")

        self.assertEqual(evidence_labels, ["Observed lift in benchmark score"])
        self.assertEqual(claim_labels, ["Main conclusion"])

    def test_apply_reference_resolution_merges_duplicate_graph_refs(self) -> None:
        data = {
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "Main claim"},
                    {"id": "e1", "type": "evidence", "label": "Observation one"},
                    {"id": "e2", "type": "evidence", "label": "Observation two"},
                    {
                        "id": "graph_ref_1",
                        "type": "figure_ref",
                        "label": "Training curves comparing the main methods on the benchmark.",
                        "attributes": {"citation": "Fig. 1"},
                    },
                    {
                        "id": "graph_ref_2",
                        "type": "figure_ref",
                        "label": "Benchmark training curves for the same methods with early-epoch detail.",
                        "attributes": {"citation": "Fig. 1A"},
                    },
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "c1", "target": "e2", "type": "supported_by"},
                {"source": "e1", "target": "graph_ref_1", "type": "proven_by"},
                {"source": "e2", "target": "graph_ref_2", "type": "proven_by"},
            ],
        }
        resolved = [
            {
                "reference_id": "ref_001",
                "candidate_id": "cand_003",
                "ref_type": "figure_ref",
                "caption_text": "Figure 3. Training curves comparing the main methods on the benchmark.",
                "doc_order": 3,
                "media_path": "/tmp/stitched_refs/cand_003.jpg",
                "note": "stitched_from_bbox_group",
            }
        ]
        links = [
            {
                "graph_ref_id": "graph_ref_1",
                "matched_candidate_id": "cand_003",
                "confidence": "high",
                "rationale": "Caption semantics align.",
            },
            {
                "graph_ref_id": "graph_ref_2",
                "matched_candidate_id": "cand_003",
                "confidence": "medium",
                "rationale": "Neighbor evidence aligns with the same figure.",
            },
        ]

        out = _apply_reference_resolution(data, resolved_rows=resolved, graph_ref_links=links)
        node_by_id = {node["id"]: node for node in out["nodes"]}

        self.assertIn("ref_001", node_by_id)
        self.assertNotIn("graph_ref_1", node_by_id)
        self.assertNotIn("graph_ref_2", node_by_id)
        self.assertEqual(node_by_id["ref_001"]["caption_text"], resolved[0]["caption_text"])
        self.assertEqual(node_by_id["ref_001"]["doc_order"], 3)
        self.assertEqual(node_by_id["ref_001"]["media_path"], "/tmp/stitched_refs/cand_003.jpg")
        self.assertIn("merged_from=graph_ref_1,graph_ref_2", node_by_id["ref_001"]["note"])
        self.assertEqual(node_by_id["ref_001"]["attributes"]["citation"], "Figure 3")
        self.assertEqual(
            sorted((edge["source"], edge["target"], edge["type"]) for edge in out["edges"]),
            [
                ("c1", "e1", "supported_by"),
                ("c1", "e2", "supported_by"),
                ("e1", "ref_001", "proven_by"),
                ("e2", "ref_001", "proven_by"),
            ],
        )

    def test_apply_reference_resolution_serializes_media_path_relative_to_output_dir(self) -> None:
        with TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            data = {
                "nodes": _ensure_node_defaults(
                    [
                        {"id": "e1", "type": "evidence", "label": "Observation one"},
                        {
                            "id": "graph_ref_1",
                            "type": "figure_ref",
                            "label": "Training curves comparing the main methods on the benchmark.",
                            "attributes": {"citation": "Fig. 1"},
                        },
                    ]
                ),
                "edges": [{"source": "e1", "target": "graph_ref_1", "type": "proven_by"}],
            }
            stitched_dir = out_dir / "reference_media"
            stitched_dir.mkdir(parents=True)
            stitched_path = stitched_dir / "cand_003.jpg"
            stitched_path.write_bytes(b"fake image")
            resolved = [
                {
                    "reference_id": "ref_001",
                    "candidate_id": "cand_003",
                    "ref_type": "figure_ref",
                    "caption_text": "Figure 3. Training curves comparing the main methods on the benchmark.",
                    "doc_order": 3,
                    "media_path": str(stitched_path),
                }
            ]
            links = [
                {
                    "graph_ref_id": "graph_ref_1",
                    "matched_candidate_id": "cand_003",
                    "confidence": "high",
                    "rationale": "Caption semantics align.",
                }
            ]

            out = _apply_reference_resolution(
                data,
                resolved_rows=resolved,
                graph_ref_links=links,
                base_dir=out_dir,
            )

        node_by_id = {node["id"]: node for node in out["nodes"]}
        self.assertEqual(node_by_id["ref_001"]["media_path"], "reference_media/cand_003.jpg")

    def test_rewrite_reference_evidence_visual_raw_resolves_graph_relative_media_path(self) -> None:
        with TemporaryDirectory() as tmpdir:
            graph_dir = Path(tmpdir)
            media_dir = graph_dir / "reference_media"
            media_dir.mkdir(parents=True)
            (media_dir / "cand_001.png").write_bytes(b"fake image bytes")
            captured: dict[str, object] = {}

            def _fake_invoke_structured_llm(_llm, _schema, messages, **_kwargs):
                captured["user_content"] = messages[1].content
                return {"parsed": {"items": []}, "raw_text": "{\"items\": []}"}

            with (
                patch("scimmr.construction.core.graph.extract.build_llm", return_value=object()),
                patch("scimmr.construction.core.graph.extract.invoke_structured_llm", side_effect=_fake_invoke_structured_llm),
            ):
                items, raw = rewrite_reference_evidence_visual_raw(
                    reference_node={
                        "id": "ref_001",
                        "type": "figure_ref",
                        "media_path": "reference_media/cand_001.png",
                    },
                    evidence_rows=[
                        {
                            "evidence_id": "e1",
                            "original_evidence_text": "Observed increase",
                            "parent_claim_labels": ["Main claim"],
                            "candidate_ref_ids": ["ref_001"],
                        }
                    ],
                    discipline="biology",
                    base_dir=graph_dir,
                )

        self.assertEqual(items, [])
        self.assertEqual(raw, "{\"items\": []}")
        user_content = captured["user_content"]
        self.assertIsInstance(user_content, list)
        self.assertEqual(user_content[1]["type"], "image_url")

    def test_run_argument_extract_serializes_content_list_path_relative_to_output_dir(self) -> None:
        graph = {
            "article_summary": "",
            "nodes": _ensure_node_defaults([{"id": "c1", "type": "claim", "label": "claim"}]),
            "edges": [],
        }

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_path = root / "paper_inputs" / "physics" / "paper-123" / "content_list_v2.json"
            content_path.parent.mkdir(parents=True)
            content_path.write_text("[]", encoding="utf-8")
            out_dir = root / "output" / "graph" / "physics" / "paper-123"

            with (
                patch(
                    "scimmr.construction.core.graph.extract.build_context_bundle",
                    return_value={
                        "body_text": "Claim text.",
                        "reference_candidates": [],
                        "candidate_warnings": [],
                        "truncated": False,
                    },
                ),
                patch(
                    "scimmr.construction.core.graph.extract.extract_argument_graph_raw",
                    return_value=(graph, "raw"),
                ),
                patch(
                    "scimmr.construction.core.graph.extract._resolve_graph_references",
                    return_value=([], "", [], []),
                ),
                patch(
                    "scimmr.construction.core.graph.extract._apply_reference_resolution",
                    return_value=graph,
                ),
                patch(
                    "scimmr.construction.core.graph.extract._rewrite_evidence_with_visual_references",
                    return_value=(graph, [], {"total_evidence": 0, "supported": 0, "weak": 0, "unsupported": 0, "ambiguous": 0, "rewrite_calls": 0}),
                ),
            ):
                dest = run_argument_extract(
                    article_id="paper-123",
                    discipline="physics",
                    content_list_json=content_path,
                    out_dir=out_dir,
                )

            saved = json.loads(dest.read_text(encoding="utf-8"))

        expected = os.path.relpath(content_path.resolve(), start=out_dir.resolve()).replace("\\", "/")
        self.assertEqual(saved["content_list_path"], expected)

    def test_sanitize_reference_links_rejects_cross_family_figure_match(self) -> None:
        graph_refs = [
            {
                "id": "graph_ref_1",
                "type": "figure_ref",
                "label": "Heat map showing metabolite recovery.",
                "attributes": {"citation": "Extended Data Fig. 3d-f"},
            }
        ]
        candidates = [
            {
                "candidate_id": "cand_002",
                "ref_type": "figure_ref",
                "citation_hint": "Figure 2",
                "caption_text": "Figure 2. Functional recovery is severely impaired in mice on WD.",
            },
            {
                "candidate_id": "cand_003",
                "ref_type": "figure_ref",
                "citation_hint": "Extended Data Figure 3",
                "caption_text": "Extended Data Figure 3. Metabolomic evaluations show distinct recovery dynamics.",
            },
        ]

        sanitized = _sanitize_reference_links(
            graph_refs,
            candidates,
            [
                {
                    "graph_ref_id": "graph_ref_1",
                    "matched_candidate_id": "cand_002",
                    "confidence": "high",
                    "rationale": "Caption semantics align.",
                    "alternative_candidate_ids": ["cand_003"],
                    "needs_visual_disambiguation": False,
                }
            ],
        )

        self.assertIsNone(sanitized[0]["matched_candidate_id"])
        self.assertTrue(sanitized[0]["needs_visual_disambiguation"])
        self.assertEqual(sanitized[0]["alternative_candidate_ids"], ["cand_002", "cand_003"])

    def test_reference_family_keys_keep_extended_data_table_separate_from_table(self) -> None:
        self.assertEqual(_reference_series_keys("Extended Data Table 2"), {"extended_data_table:2"})
        self.assertEqual(_reference_series_keys("Table 2"), {"table:2"})
        self.assertEqual(_reference_citation_keys("Extended Data Table 2"), {"extended_data_table:2"})
        self.assertEqual(_reference_citation_keys("Table 2"), {"table:2"})

    def test_review_candidates_for_graph_ref_prefers_same_reference_family(self) -> None:
        graph_ref = {
            "id": "graph_ref_1",
            "type": "figure_ref",
            "label": "Heat map showing metabolite recovery.",
            "attributes": {"citation": "Extended Data Fig. 3d-f"},
        }
        candidates = [
            {
                "candidate_id": "cand_002",
                "ref_type": "figure_ref",
                "citation_hint": "Figure 2",
                "caption_text": "Figure 2. Functional recovery is severely impaired in mice on WD.",
            },
            {
                "candidate_id": "cand_003",
                "ref_type": "figure_ref",
                "citation_hint": "Extended Data Figure 3",
                "caption_text": "Extended Data Figure 3. Metabolomic evaluations show distinct recovery dynamics.",
            },
        ]
        link = {
            "graph_ref_id": "graph_ref_1",
            "matched_candidate_id": "cand_002",
            "alternative_candidate_ids": ["cand_003"],
        }

        review_candidates = _review_candidates_for_graph_ref(graph_ref, link, candidates)

        self.assertEqual([row["candidate_id"] for row in review_candidates], ["cand_003"])

    def test_sanitize_reference_links_rejects_cross_family_extended_data_table_match(self) -> None:
        graph_refs = [
            {
                "id": "graph_ref_1",
                "type": "table_ref",
                "label": "Background component summary.",
                "attributes": {"citation": "Extended Data Table 2"},
            }
        ]
        candidates = [
            {
                "candidate_id": "cand_001",
                "ref_type": "table_ref",
                "citation_hint": "Table 2",
                "caption_text": "Table 2. Background components.",
            },
            {
                "candidate_id": "cand_002",
                "ref_type": "table_ref",
                "citation_hint": "Extended Data Table 2",
                "caption_text": "Extended Data Table 2. Background components.",
            },
        ]

        sanitized = _sanitize_reference_links(
            graph_refs,
            candidates,
            [
                {
                    "graph_ref_id": "graph_ref_1",
                    "matched_candidate_id": "cand_001",
                    "confidence": "high",
                    "rationale": "Caption semantics align.",
                    "alternative_candidate_ids": ["cand_002"],
                    "needs_visual_disambiguation": False,
                }
            ],
        )

        self.assertIsNone(sanitized[0]["matched_candidate_id"])
        self.assertTrue(sanitized[0]["needs_visual_disambiguation"])
        self.assertEqual(sanitized[0]["alternative_candidate_ids"], ["cand_001", "cand_002"])

    def test_apply_reference_resolution_keeps_unlinked_graph_ref(self) -> None:
        data = {
            "nodes": _ensure_node_defaults(
                [
                    {"id": "e1", "type": "evidence", "label": "Observation"},
                    {"id": "graph_ref_9", "type": "figure_ref", "label": "Unmatched ref"},
                ]
            ),
            "edges": [{"source": "e1", "target": "graph_ref_9", "type": "proven_by"}],
        }

        out = _apply_reference_resolution(data, resolved_rows=[], graph_ref_links=[])
        node_by_id = {node["id"]: node for node in out["nodes"]}

        self.assertIn("graph_ref_9", node_by_id)
        self.assertEqual(node_by_id["graph_ref_9"]["note"], "unlinked_reference")

    def test_build_reference_rebuild_feedback_triggers_for_unlinked_refs(self) -> None:
        data = {
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "Main claim"},
                    {
                        "id": "e1",
                        "type": "evidence",
                        "label": "Observation attributed to a non-existent Table 2.",
                        "attributes": {"citation": "Table 2"},
                    },
                    {
                        "id": "graph_ref_2",
                        "type": "table_ref",
                        "label": "Invented Table 2 placeholder.",
                        "attributes": {"citation": "Table 2"},
                    },
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "graph_ref_2", "type": "proven_by"},
            ],
        }

        feedback = _build_reference_rebuild_feedback(
            data=data,
            graph_ref_links=[{"graph_ref_id": "graph_ref_2", "matched_candidate_id": None}],
            candidate_rows=[
                {
                    "candidate_id": "cand_001",
                    "ref_type": "table_ref",
                    "citation_hint": "Table 1",
                    "caption_text": "Table 1. Real parsed table.",
                }
            ],
            body_text="The paper only mentions Table 1 in the main text.",
            qualification_failures=["1 evidence node(s) have no proven_by edge to figure_ref/table_ref"],
        )

        self.assertIn("graph_ref_2", feedback)
        self.assertIn("Table 2", feedback)
        self.assertIn("EVERY figure_ref/table_ref node can be linked to a real parsed candidate", feedback)
        self.assertIn("Correctness comes first", feedback)
        self.assertIn("1 evidence node(s) have no proven_by edge", feedback)


class ArgumentExtractRetryTests(unittest.TestCase):
    def test_run_argument_extract_retries_until_all_refs_resolve(self) -> None:
        candidate_rows = [
            {
                "candidate_id": "cand_001",
                "ref_type": "table_ref",
                "citation_hint": "Table 1",
                "caption_text": "Table 1. Real parsed table.",
            }
        ]
        first_graph = {
            "article_summary": "",
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "claim"},
                    {"id": "e1", "type": "evidence", "label": "bad evidence", "attributes": {"citation": "Table 2"}},
                    {"id": "graph_ref_2", "type": "table_ref", "label": "bad ref", "attributes": {"citation": "Table 2"}},
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "graph_ref_2", "type": "proven_by"},
            ],
        }
        second_graph = {
            "article_summary": "",
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "claim"},
                    {"id": "e1", "type": "evidence", "label": "good evidence", "attributes": {"citation": "Table 1"}},
                    {"id": "graph_ref_1", "type": "table_ref", "label": "good ref", "attributes": {"citation": "Table 1"}},
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "graph_ref_1", "type": "proven_by"},
            ],
        }

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_path = root / "content_list_v2.json"
            content_path.write_text("[]", encoding="utf-8")
            out_dir = root / "out"

            with (
                patch(
                    "scimmr.construction.core.graph.extract.build_context_bundle",
                    return_value={
                        "body_text": "The paper only supports Table 1.",
                        "reference_candidates": candidate_rows,
                        "candidate_warnings": [],
                        "truncated": False,
                    },
                ),
                patch(
                    "scimmr.construction.core.graph.extract.extract_argument_graph_raw",
                    side_effect=[(first_graph, "raw-first"), (second_graph, "raw-second")],
                ) as extract_mock,
                patch(
                    "scimmr.construction.core.graph.extract._resolve_graph_references",
                    side_effect=[
                        ([{"graph_ref_id": "graph_ref_2", "matched_candidate_id": None}], "", [], []),
                        (
                            [{"graph_ref_id": "graph_ref_1", "matched_candidate_id": "cand_001"}],
                            "",
                            [],
                            [
                                {
                                    "reference_id": "ref_001",
                                    "candidate_id": "cand_001",
                                    "ref_type": "table_ref",
                                    "caption_text": "Table 1. Real parsed table.",
                                    "doc_order": 1,
                                    "media_path": "/tmp/ref_001.png",
                                }
                            ],
                        ),
                    ],
                ),
                patch(
                    "scimmr.construction.core.graph.extract._apply_reference_resolution",
                    return_value={"nodes": [], "edges": []},
                ),
                patch(
                    "scimmr.construction.core.graph.extract.prune_unclaimed_evidence_nodes",
                    return_value=({"nodes": [], "edges": []}, {}),
                ),
                patch(
                    "scimmr.construction.core.graph.extract.normalize_argument_graph",
                    side_effect=[
                        {"nodes": [], "edges": [], "meta": {}},
                        {"nodes": [], "edges": [], "meta": {}},
                        {"nodes": [], "edges": [], "meta": {}},
                    ],
                ),
            ):
                dest = run_argument_extract(
                    article_id="paper-1",
                    discipline="biology",
                    content_list_json=content_path,
                    out_dir=out_dir,
                )
                saved = json.loads(dest.read_text(encoding="utf-8"))

        self.assertEqual(extract_mock.call_count, 2)
        self.assertEqual(extract_mock.call_args_list[0].kwargs["references"], [])
        self.assertEqual(extract_mock.call_args_list[1].kwargs["references"], candidate_rows)
        self.assertIn("graph_ref_2", extract_mock.call_args_list[1].kwargs["feedback_text"])
        self.assertEqual(saved["llm_token_usage"]["call_count"], 0)

    def test_run_argument_extract_raises_after_three_unresolved_attempts(self) -> None:
        candidate_rows = [
            {
                "candidate_id": "cand_001",
                "ref_type": "table_ref",
                "citation_hint": "Table 1",
                "caption_text": "Table 1. Real parsed table.",
            }
        ]
        graph = {
            "article_summary": "",
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "claim"},
                    {"id": "e1", "type": "evidence", "label": "bad evidence", "attributes": {"citation": "Table 9"}},
                    {"id": "graph_ref_9", "type": "table_ref", "label": "bad ref", "attributes": {"citation": "Table 9"}},
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "graph_ref_9", "type": "proven_by"},
            ],
        }

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_path = root / "content_list_v2.json"
            content_path.write_text("[]", encoding="utf-8")
            out_dir = root / "out"

            with (
                patch(
                    "scimmr.construction.core.graph.extract.build_context_bundle",
                    return_value={
                        "body_text": "The paper only supports Table 1.",
                        "reference_candidates": candidate_rows,
                        "candidate_warnings": [],
                        "truncated": False,
                    },
                ),
                patch(
                    "scimmr.construction.core.graph.extract.extract_argument_graph_raw",
                    side_effect=[(graph, "raw-1"), (graph, "raw-2"), (graph, "raw-3")],
                ) as extract_mock,
                patch(
                    "scimmr.construction.core.graph.extract._resolve_graph_references",
                    return_value=([{"graph_ref_id": "graph_ref_9", "matched_candidate_id": None}], "", [], []),
                ),
                patch(
                    "scimmr.construction.core.graph.extract.normalize_argument_graph",
                    return_value={"nodes": graph["nodes"], "edges": graph["edges"], "meta": {}},
                ),
            ):
                with self.assertRaises(RuntimeError):
                    run_argument_extract(
                        article_id="paper-2",
                        discipline="biology",
                        content_list_json=content_path,
                        out_dir=out_dir,
                    )

        self.assertEqual(extract_mock.call_count, 3)

    def test_run_argument_extract_retries_on_structural_failure_even_when_refs_resolve(self) -> None:
        candidate_rows = [
            {
                "candidate_id": "cand_001",
                "ref_type": "figure_ref",
                "citation_hint": "Figure 1",
                "caption_text": "Figure 1. Real parsed figure.",
            }
        ]
        first_graph = {
            "article_summary": "",
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "claim"},
                    {"id": "e1", "type": "evidence", "label": "bad evidence", "attributes": {"citation": "Figure 1"}},
                    {"id": "graph_ref_1", "type": "figure_ref", "label": "good ref", "attributes": {"citation": "Figure 1"}},
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
            ],
        }
        second_graph = {
            "article_summary": "",
            "nodes": _ensure_node_defaults(
                [
                    {"id": "c1", "type": "claim", "label": "claim"},
                    {"id": "e1", "type": "evidence", "label": "good evidence", "attributes": {"citation": "Figure 1"}},
                    {"id": "graph_ref_1", "type": "figure_ref", "label": "good ref", "attributes": {"citation": "Figure 1"}},
                ]
            ),
            "edges": [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "graph_ref_1", "type": "proven_by"},
            ],
        }

        resolved_rows = [
            {
                "reference_id": "ref_001",
                "candidate_id": "cand_001",
                "ref_type": "figure_ref",
                "caption_text": "Figure 1. Real parsed figure.",
                "doc_order": 1,
                "media_path": "/tmp/ref_001.png",
            }
        ]

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_path = root / "content_list_v2.json"
            content_path.write_text("[]", encoding="utf-8")
            out_dir = root / "out"

            with (
                patch(
                    "scimmr.construction.core.graph.extract.build_context_bundle",
                    return_value={
                        "body_text": "The paper only supports Figure 1.",
                        "reference_candidates": candidate_rows,
                        "candidate_warnings": [],
                        "truncated": False,
                    },
                ),
                patch(
                    "scimmr.construction.core.graph.extract.extract_argument_graph_raw",
                    side_effect=[(first_graph, "raw-first"), (second_graph, "raw-second")],
                ) as extract_mock,
                patch(
                    "scimmr.construction.core.graph.extract._resolve_graph_references",
                    return_value=(
                        [{"graph_ref_id": "graph_ref_1", "matched_candidate_id": "cand_001"}],
                        "",
                        [],
                        resolved_rows,
                    ),
                ),
                patch(
                    "scimmr.construction.core.graph.extract._apply_reference_resolution",
                    return_value={"nodes": [], "edges": []},
                ),
                patch(
                    "scimmr.construction.core.graph.extract.prune_unclaimed_evidence_nodes",
                    return_value=({"nodes": [], "edges": []}, {}),
                ),
                patch(
                    "scimmr.construction.core.graph.extract.normalize_argument_graph",
                    side_effect=[
                        {
                            "nodes": first_graph["nodes"],
                            "edges": first_graph["edges"],
                            "meta": {
                                "evidence_missing_proven_by": 1,
                                "evidence_missing_ref_proven_by": 1,
                                "evidence_multiple_ref_proven_by": 0,
                                "evidence_proven_by_non_ref": 0,
                            },
                        },
                        {
                            "nodes": second_graph["nodes"],
                            "edges": second_graph["edges"],
                            "meta": {
                                "evidence_missing_proven_by": 0,
                                "evidence_missing_ref_proven_by": 0,
                                "evidence_multiple_ref_proven_by": 0,
                                "evidence_proven_by_non_ref": 0,
                            },
                        },
                        {"nodes": [], "edges": [], "meta": {}},
                    ],
                ),
            ):
                run_argument_extract(
                    article_id="paper-3",
                    discipline="biology",
                    content_list_json=content_path,
                    out_dir=out_dir,
                )

        self.assertEqual(extract_mock.call_count, 2)
        self.assertIn(
            "Every evidence node must have at least one proven_by edge",
            extract_mock.call_args_list[1].kwargs["feedback_text"],
        )


class Stage1ModeTests(unittest.TestCase):
    def test_extract_argument_graph_raw_can_skip_structured_and_use_plain_json_path(self) -> None:
        with (
            patch("scimmr.construction.core.graph.extract.build_llm", return_value=object()),
            patch("scimmr.construction.core.graph.extract.invoke_structured_llm") as structured_mock,
            patch(
                "scimmr.construction.core.graph.extract.invoke_llm",
                return_value=type("Reply", (), {"content": '{"article_summary":"x","nodes":[],"edges":[]}'}),
            ),
        ):
            data, raw = extract_argument_graph_raw(
                article_id="a1",
                discipline="biology",
                body_text="body",
                references=[],
                model="dummy",
                prefer_structured=False,
            )

        structured_mock.assert_not_called()
        self.assertEqual(data, {"article_summary": "x", "nodes": [], "edges": []})
        self.assertEqual(raw, '{"article_summary":"x","nodes":[],"edges":[]}')


class OutputPruneTests(unittest.TestCase):
    def test_prune_null_node_fields_removes_only_null_placeholders(self) -> None:
        doc = {
            "nodes": [
                {
                    "id": "ref_1",
                    "type": "figure_ref",
                    "label": "Figure",
                    "caption_text": None,
                    "doc_order": None,
                    "media_path": "/tmp/x.png",
                    "introduction": None,
                    "note": None,
                    "confidence": None,
                }
            ],
            "edges": [],
        }

        out = _prune_null_node_fields(doc)
        node = out["nodes"][0]

        self.assertNotIn("caption_text", node)
        self.assertNotIn("doc_order", node)
        self.assertNotIn("introduction", node)
        self.assertNotIn("note", node)
        self.assertNotIn("confidence", node)
        self.assertEqual(node["media_path"], "/tmp/x.png")

    def test_cleanup_legacy_extract_artifacts_removes_old_debug_files_and_preview_dir(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for name in [
                "argument_graph.stage1_input.txt",
                "argument_graph.raw.txt",
                "reference_link_batch_raw.txt",
                "reference_link_visual_review_raw.txt",
                "resolved_reference_links.json",
                "reference_candidate_warnings.json",
                "selected_reference_context.raw.txt",
                "selected_reference_context_cards.json",
            ]:
                (root / name).write_text("x", encoding="utf-8")
            preview_dir = root / "candidate_previews"
            preview_dir.mkdir()
            (preview_dir / "cand_001.png").write_text("x", encoding="utf-8")

            _cleanup_legacy_extract_artifacts(root)
            for name in [
                "argument_graph.stage1_input.txt",
                "argument_graph.raw.txt",
                "reference_link_batch_raw.txt",
                "reference_link_visual_review_raw.txt",
                "resolved_reference_links.json",
                "reference_candidate_warnings.json",
                "selected_reference_context.raw.txt",
                "selected_reference_context_cards.json",
            ]:
                self.assertFalse((root / name).exists())
            self.assertFalse(preview_dir.exists())


class ReferenceContextMergeTests(unittest.TestCase):
    def test_merge_selected_reference_contexts_keeps_caption_backed_intro_when_llm_is_weaker(self) -> None:
        selected_references = [
            {
                "reference_id": "ref_001",
                "ref_type": "figure_ref",
                "citation_hint": "Figure 4",
                "caption_text": (
                    "Figure 4. Accuracy on GSM8K under zero-shot evaluation. "
                    "We compare the proposed method against the baseline with the same metric. "
                    "The proposed method achieves higher accuracy than the baseline."
                ),
                "source_media_paths": ["/tmp/fig4.png"],
                "note": None,
            }
        ]

        merged = _merge_selected_reference_contexts(
            selected_references,
            llm_cards=[{"reference_id": "ref_001", "introduction": "Accuracy on GSM8K."}],
            body_text="As shown in Figure 4, we evaluate both methods on GSM8K under the zero-shot setting.",
        )

        introduction = str(merged[0]["introduction"] or "")
        self.assertIn("Accuracy on GSM8K under zero-shot evaluation", introduction)
        self.assertIn("compare the proposed method against the baseline", introduction)
        self.assertNotIn("higher accuracy", introduction)

    def test_merge_selected_reference_contexts_drops_observation_style_llm_intro(self) -> None:
        selected_references = [
            {
                "reference_id": "ref_001",
                "ref_type": "figure_ref",
                "citation_hint": "Figure 4",
                "caption_text": "Figure 4. Logit dynamics comparison for Qwen3-4B-Base at Epoch 3 between WMSS and standard SFT.",
                "source_media_paths": ["/tmp/fig4.png"],
                "note": None,
            }
        ]

        merged = _merge_selected_reference_contexts(
            selected_references,
            llm_cards=[
                {
                    "reference_id": "ref_001",
                    "introduction": (
                        "Logit dynamics comparison for Qwen3-4B-Base at Epoch 3 between WMSS and standard SFT. "
                        "It shows saturation and a larger target-background gap."
                    ),
                }
            ],
            body_text="Figure 4 compares WMSS and standard SFT at Epoch 3 on Qwen3-4B-Base.",
        )

        introduction = str(merged[0]["introduction"] or "")
        self.assertEqual(
            introduction,
            "Logit dynamics comparison for Qwen3-4B-Base at Epoch 3 between WMSS and standard SFT.",
        )
        self.assertNotIn("shows saturation", introduction)
        self.assertNotIn("larger target-background gap", introduction)

    def test_write_extract_debug_artifacts_merges_debug_payload_into_single_file(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            _write_extract_debug_artifacts(
                root,
                article_id="paper-1",
                content_list_json=root / "content_list_v2.json",
                body_text="body text",
                argument_graph_raw='{"nodes":[]}',
                batch_link_raw='{"matches":[]}',
                visual_review_logs=["## graph_ref_1\nreview"],
                raw_reference_links=[{"graph_ref_id": "graph_ref_1", "matched_candidate_id": "cand_001"}],
                candidate_warnings=[{"reason": "missing_total_figure_caption"}],
                selected_reference_context_raw='{"cards":[]}',
                selected_reference_context_cards=[{"reference_id": "ref_001"}],
            )

            payload = (root / "extract_debug.json").read_text(encoding="utf-8")
            self.assertIn('"article_id": "paper-1"', payload)
            self.assertIn('"stage1_input": "body text"', payload)
            self.assertIn('"resolved_reference_links"', payload)
            self.assertIn('"selected_reference_context_cards"', payload)


if __name__ == "__main__":
    unittest.main()
