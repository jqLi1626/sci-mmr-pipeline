from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scimmr.construction.core.viz.edge_gallery import infer_images_dir
from scimmr.construction.core.viz.graph_html import (
    build_vis_payload,
    resolve_default_graph_path,
    write_interactive_html,
)
from scimmr.construction.core.viz.qa_html import write_multihop_qa_html
from scimmr.construction.core.viz.trajectory_review_html import write_trajectory_rubric_review_html


class VizModuleTests(unittest.TestCase):
    def test_build_vis_payload_smoke(self) -> None:
        payload = build_vis_payload(
            [
                {"id": "e1", "type": "evidence", "label": "Evidence"},
                {"id": "c1", "type": "claim", "label": "Claim"},
            ],
            [
                {
                    "source": "c1",
                    "target": "e1",
                    "type": "supported_by",
                    "rationale": "",
                    "attributes": {
                        "citation": None,
                        "detail": None,
                        "quote": None,
                        "rationale": None,
                    },
                    "confidence": None,
                }
            ],
            max_label=42,
        )
        self.assertIn("nodes", payload)
        self.assertIn("edges", payload)
        self.assertEqual(len(payload["nodes"]), 2)
        self.assertEqual(len(payload["edges"]), 1)
        self.assertEqual(payload["edges"][0]["from"], "c1")
        self.assertEqual(payload["edges"][0]["to"], "e1")
        self.assertEqual(payload["edges"][0]["label"], "supported_by")

    def test_build_vis_payload_accepts_normalized_label_edges(self) -> None:
        payload = build_vis_payload(
            [
                {"id": "e1", "type": "evidence", "label": "Evidence"},
                {"id": "c1", "type": "claim", "label": "Claim"},
            ],
            [
                {
                    "source": "c1",
                    "target": "e1",
                    "label": "supported_by",
                }
            ],
            max_label=42,
        )
        self.assertEqual(payload["edges"][0]["from"], "c1")
        self.assertEqual(payload["edges"][0]["to"], "e1")
        self.assertEqual(payload["edges"][0]["label"], "supported_by")

    def test_build_vis_payload_assigns_levels_with_all_edges_downward(self) -> None:
        payload = build_vis_payload(
            [
                {"id": "c1", "type": "claim", "label": "Claim"},
                {"id": "e1", "type": "evidence", "label": "Evidence"},
                {"id": "f1", "type": "figure_ref", "label": "Figure"},
            ],
            [
                {"source": "c1", "target": "e1", "type": "supported_by"},
                {"source": "e1", "target": "f1", "type": "proven_by"},
            ],
            max_label=42,
        )
        node_levels = {node["id"]: node["level"] for node in payload["nodes"]}
        self.assertLess(node_levels["c1"], node_levels["e1"])
        self.assertLess(node_levels["e1"], node_levels["f1"])

    def test_resolve_default_graph_path_prefers_argument_graph_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            target = out_dir / "argument_graph.json"
            target.write_text("{}", encoding="utf-8")
            self.assertEqual(resolve_default_graph_path(out_dir), target)

    def test_write_interactive_html_uses_local_static_vis_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_json = root / "argument_graph.json"
            graph_json.write_text(
                """
                {
                  "nodes": [
                    {"id": "e1", "type": "evidence", "label": "Evidence"},
                    {"id": "c1", "type": "claim", "label": "Claim"}
                  ],
                  "edges": [
                    {"source": "c1", "target": "e1", "type": "supported_by"}
                  ]
                }
                """,
                encoding="utf-8",
            )
            out_html = root / "argument_graph.html"
            write_interactive_html(graph_json, out_html)
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("_static/vis-network.local.js", html)
            self.assertTrue((root / "_static" / "vis-network.local.js").is_file())

    def test_write_multihop_qa_html_uses_local_static_vis_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_html = root / "multihop_qa_output.html"
            write_multihop_qa_html(
                {
                    "article_id": "paper-x",
                    "subgraph": {
                        "article_summary": "summary",
                        "nodes": [
                            {"id": "e1", "type": "evidence", "label": "Evidence"},
                            {"id": "c1", "type": "claim", "label": "Claim"},
                        ],
                        "edges": [
                            {"source": "c1", "target": "e1", "type": "supported_by"}
                        ],
                    },
                },
                out_html,
            )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("_static/vis-network.local.js", html)
            self.assertTrue((root / "_static" / "vis-network.local.js").is_file())
            self.assertIn("workspace-shell", html)
            self.assertIn("gallery-viewport", html)
            self.assertIn(".vis-tooltip", html)
            self.assertIn("tooltipDelay: 80", html)
            self.assertIn("问题", html)
            self.assertIn("答案", html)
            self.assertIn("标准轨迹", html)
            self.assertIn("论证子图（可视化）", html)
            self.assertIn("viewer-shell", html)
            self.assertIn("trajectory-scroll", html)
            self.assertIn("ref-zoom-in", html)
            self.assertNotIn("内部提示槽规划", html)
            self.assertNotIn("程序金标准（合取推导）", html)

    def test_write_multihop_qa_html_can_embed_assets_for_single_file_share(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "images"
            images_dir.mkdir()
            (images_dir / "fig1.jpg").write_bytes(b"fake")
            out_html = root / "multihop_qa_output.html"
            with mock.patch(
                "scimmr.construction.core.viz.qa_html.infer_images_dir",
                return_value=images_dir,
            ):
                write_multihop_qa_html(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["f1"],
                        "llm_question": {
                            "question": "What does the figure suggest?",
                            "involved_reference_ids": ["f1"],
                        },
                        "llm_standard_answer": {
                            "answer": "Observation A supports the claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observation A",
                                    "summary": "From Figure 1, establish Observation A.",
                                    "source_node_ids": ["f1"],
                                    "source_reference_ids": ["f1"],
                                    "source_basis_ids": [],
                                }
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "f1",
                                    "type": "figure_ref",
                                    "label": "Figure label",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "media_path": "fig1.jpg",
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                                {"id": "c1", "type": "claim", "label": "Claim"},
                            ],
                            "edges": [
                                {"source": "c1", "target": "e1", "type": "supported_by"}
                            ],
                        },
                    },
                    out_html,
                    embed_assets=True,
                )
            html = out_html.read_text(encoding="utf-8")
            self.assertNotIn('src="_static/vis-network.local.js"', html)
            self.assertIn("data:image/jpeg;base64,", html)

    def test_write_multihop_qa_html_renders_reference_gallery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "images"
            images_dir.mkdir()
            (images_dir / "fig1.jpg").write_bytes(b"fake")
            out_html = root / "multihop_qa_output.html"
            with mock.patch(
                "scimmr.construction.core.viz.qa_html.infer_images_dir",
                return_value=images_dir,
            ):
                write_multihop_qa_html(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["f1"],
                        "llm_question": {
                            "question": "What does the figure suggest?",
                            "involved_reference_ids": ["f1"],
                        },
                        "llm_standard_answer": {
                            "answer": "Observation A supports the claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observation A",
                                    "summary": "From Figure 1, establish Observation A.",
                                    "source_node_ids": ["f1"],
                                    "source_reference_ids": ["f1"],
                                    "source_basis_ids": [],
                                }
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "f1",
                                    "type": "figure_ref",
                                    "label": "Figure label",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "introduction": "Figure 1 compares the main methods under the same benchmark setting.",
                                    "media_path": "fig1.jpg",
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                                {"id": "c1", "type": "claim", "label": "Claim"},
                            ],
                            "edges": [
                                {"source": "c1", "target": "e1", "type": "supported_by"}
                            ],
                        },
                    },
                    out_html,
                )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("Figure 1", html)
            self.assertIn("images/fig1.jpg", html)
            self.assertIn("Figure 1. Figure label.", html)
            self.assertIn("ref-prev", html)
            self.assertIn("ref-next", html)
            self.assertIn("ref-stage-viewport", html)
            self.assertIn("#ref-stage-link", html)
            self.assertIn("适应", html)
            self.assertNotIn("gallery-thumb", html)
            self.assertNotIn("当前步骤直接依赖图像材料", html)

    def test_write_multihop_qa_html_resolves_reference_media_relative_to_qa_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            media_path = root / "reference_media" / "fig1.jpg"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"fake")
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(
                json.dumps(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["image_1"],
                        "llm_question": {
                            "question": "What does the figure suggest?",
                            "involved_reference_ids": ["image_1"],
                        },
                        "llm_standard_answer": {
                            "answer": "Observation A supports the claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observation A",
                                    "summary": "From Figure 1, establish Observation A.",
                                    "source_node_ids": ["image_1"],
                                    "source_reference_ids": ["image_1"],
                                    "source_basis_ids": [],
                                }
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "image_1",
                                    "type": "figure_ref",
                                    "label": "Figure label",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "media_path": "reference_media/fig1.jpg",
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                                {"id": "c1", "type": "claim", "label": "Claim"},
                            ],
                            "edges": [
                                {"source": "c1", "target": "e1", "type": "supported_by"}
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_html = root / "multihop_qa_output.html"

            write_multihop_qa_html(qa_path, out_html)

            html = out_html.read_text(encoding="utf-8")
            self.assertIn("reference_media/fig1.jpg", html)

    def test_write_multihop_qa_html_falls_back_to_gold_derivation_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            media_path = root / "reference_media" / "fig1.jpg"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"fake")
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(
                json.dumps(
                    {
                        "article_id": "paper-x",
                        "focal_claim_id": "c1",
                        "selected_reference_ids": ["image_1"],
                        "llm_question": {
                            "question": "What does the figure suggest?",
                            "involved_reference_ids": ["image_1"],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "image_1",
                                    "type": "figure_ref",
                                    "label": "Figure label",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "media_path": "reference_media/fig1.jpg",
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                                {"id": "c1", "type": "claim", "label": "Claim"},
                            ],
                            "edges": [
                                {"source": "c1", "target": "e1", "type": "supported_by"},
                                {"source": "e1", "target": "image_1", "type": "proven_by"},
                            ],
                        },
                        "gold_derivation": {
                            "preferred_claim_trajectory": {
                                "steps": [
                                    {
                                        "step": 1,
                                        "derived_node_id": "e1",
                                        "derived_node_type": "evidence",
                                        "derived_statement": "Observation A",
                                        "source_node_ids": ["image_1"],
                                        "source_reference_ids": ["image_1"],
                                        "source_basis_ids": [],
                                    },
                                    {
                                        "step": 2,
                                        "derived_node_id": "c1",
                                        "derived_node_type": "claim",
                                        "derived_statement": "Final claim statement",
                                        "source_node_ids": ["e1"],
                                        "source_reference_ids": [],
                                        "source_basis_ids": [],
                                    },
                                ]
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_html = root / "multihop_qa_output.html"

            write_multihop_qa_html(qa_path, out_html)

            html = out_html.read_text(encoding="utf-8")
            self.assertNotIn("未运行第二轮标准轨迹生成", html)
            self.assertIn("Observation A", html)
            self.assertIn("Final claim statement", html)
            self.assertIn("reference_media/fig1.jpg", html)
            self.assertIn('data-step-index="0"', html)

    def test_write_multihop_qa_html_trajectory_cards_ignore_overview_card_for_step_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_html = root / "multihop_qa_output.html"
            write_multihop_qa_html(
                {
                    "article_id": "paper-x",
                    "subgraph": {
                        "article_summary": "summary",
                        "nodes": [
                            {"id": "e1", "type": "evidence", "label": "Evidence"},
                            {"id": "c1", "type": "claim", "label": "Claim"},
                        ],
                        "edges": [
                            {"source": "c1", "target": "e1", "type": "supported_by"}
                        ],
                    },
                    "llm_standard_answer": {
                        "answer": "Claim",
                        "reasoning_outline": "Outline",
                        "trajectory_steps": [
                            {
                                "step": 1,
                                "derived_node_id": "e1",
                                "derived_node_type": "evidence",
                                "derived_statement": "Evidence",
                                "summary": "Summary",
                                "source_node_ids": [],
                                "source_reference_ids": [],
                                "source_basis_ids": [],
                            }
                        ],
                    },
                },
                out_html,
            )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("querySelectorAll('.trajectory-step[data-step-index]')", html)
            self.assertIn('data-step-index="0"', html)
            self.assertIn("Overview", html)

    def test_write_trajectory_rubric_review_html_renders_review_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            image_path.write_bytes(b"fake image")
            out_html = root / "trajectory_rubric_review.html"
            write_trajectory_rubric_review_html(
                {
                    "article_id": "paper-x",
                    "discipline": "computer",
                    "candidate_id": "candidate_01",
                    "llm_question": {"question": "Question text"},
                    "llm_question_planner": {
                        "evidence_dialogues": [
                            {
                                "step": 1,
                                "derived_node_id": "e1",
                                "key_region": [0.1, 0.2, 0.8, 0.9],
                            }
                        ]
                    },
                    "llm_standard_answer": {
                        "answer": "Final answer text",
                        "trajectory_steps": [
                            {"step": 1, "summary": "Step one summary"},
                            {"step": 2, "summary": "Step two summary"},
                        ],
                    },
                    "subgraph": {
                        "nodes": [
                            {"id": "c1", "type": "claim", "label": "Final claim"},
                            {"id": "e1", "type": "evidence", "label": "Evidence node"},
                            {
                                "id": "ref_001",
                                "type": "figure_ref",
                                "label": "Figure 1",
                                "caption_text": "Figure 1",
                                "media_path": str(image_path),
                            },
                        ],
                        "edges": [
                            {"source": "c1", "target": "e1", "type": "supported_by"},
                            {"source": "e1", "target": "ref_001", "type": "proven_by"},
                        ],
                    },
                    "gold_derivation": {
                        "preferred_claim_execution_plan": {
                            "steps": [
                                {
                                    "step": 1,
                                    "step_kind": "observation",
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observe evidence",
                                    "source_node_ids": ["ref_001"],
                                    "source_reference_ids": ["ref_001"],
                                    "dependency_step_ids": [],
                                },
                                {
                                    "step": 2,
                                    "step_kind": "final_claim",
                                    "derived_node_id": "c1",
                                    "derived_node_type": "claim",
                                    "derived_statement": "Final claim statement",
                                    "source_node_ids": ["e1"],
                                    "source_reference_ids": [],
                                    "dependency_step_ids": [1],
                                },
                            ]
                        }
                    },
                },
                out_html,
            )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("_static/vis-network.local.js", html)
            self.assertIn("Gold Trajectory Rubric Review", html)
            self.assertIn("图/表是否与轨迹对应", html)
            self.assertIn("key_region 是否正确", html)
            self.assertIn("ref-match-fail", html)
            self.assertIn("bbox-fail", html)
            self.assertIn("window.getTrajectoryRubricReviewOutput", html)
            self.assertIn("Step one summary", html)
            self.assertIn("0.1,0.2,0.8,0.9", html.replace(" ", ""))
            self.assertIn("Final answer text", html)
            self.assertNotIn("IntersectionObserver", html)

    def test_write_trajectory_rubric_review_html_resolves_reference_media_relative_to_qa_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            media_path = root / "reference_media" / "figure.png"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"fake image")
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(
                json.dumps(
                    {
                        "article_id": "paper-x",
                        "discipline": "computer",
                        "candidate_id": "candidate_01",
                        "llm_question": {"question": "Question text"},
                        "llm_question_planner": {
                            "evidence_dialogues": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "key_region": [0.1, 0.2, 0.8, 0.9],
                                }
                            ]
                        },
                        "llm_standard_answer": {
                            "answer": "Final answer text",
                            "trajectory_steps": [
                                {"step": 1, "summary": "Step one summary"},
                                {"step": 2, "summary": "Step two summary"},
                            ],
                        },
                        "subgraph": {
                            "nodes": [
                                {"id": "c1", "type": "claim", "label": "Final claim"},
                                {"id": "e1", "type": "evidence", "label": "Evidence node"},
                                {
                                    "id": "ref_001",
                                    "type": "figure_ref",
                                    "label": "Figure 1",
                                    "caption_text": "Figure 1",
                                    "media_path": "reference_media/figure.png",
                                },
                            ],
                            "edges": [
                                {"source": "c1", "target": "e1", "type": "supported_by"},
                                {"source": "e1", "target": "ref_001", "type": "proven_by"},
                            ],
                        },
                        "gold_derivation": {
                            "preferred_claim_execution_plan": {
                                "steps": [
                                    {
                                        "step": 1,
                                        "step_kind": "observation",
                                        "derived_node_id": "e1",
                                        "derived_node_type": "evidence",
                                        "derived_statement": "Observe evidence",
                                        "source_node_ids": ["ref_001"],
                                        "source_reference_ids": ["ref_001"],
                                        "dependency_step_ids": [],
                                    },
                                    {
                                        "step": 2,
                                        "step_kind": "final_claim",
                                        "derived_node_id": "c1",
                                        "derived_node_type": "claim",
                                        "derived_statement": "Final claim statement",
                                        "source_node_ids": ["e1"],
                                        "source_reference_ids": [],
                                        "dependency_step_ids": [1],
                                    },
                                ]
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_html = root / "trajectory_rubric_review.html"

            write_trajectory_rubric_review_html(qa_path, out_html)

            html = out_html.read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", html)

    def test_write_multihop_qa_html_uses_source_node_ref_as_gallery_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "images"
            images_dir.mkdir()
            (images_dir / "fig1.jpg").write_bytes(b"fake")
            out_html = root / "multihop_qa_output.html"
            with mock.patch(
                "scimmr.construction.core.viz.qa_html.infer_images_dir",
                return_value=images_dir,
            ):
                write_multihop_qa_html(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["f1"],
                        "llm_question": {
                            "question": "What does the figure suggest?",
                            "involved_reference_ids": ["f1"],
                        },
                        "llm_standard_answer": {
                            "answer": "Observation A supports the claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observation A",
                                    "summary": "From Figure 1, establish Observation A.",
                                    "source_node_ids": ["f1"],
                                    "source_reference_ids": [],
                                    "source_basis_ids": [],
                                }
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "f1",
                                    "type": "figure_ref",
                                    "label": "Figure label",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "media_path": "fig1.jpg",
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                                {"id": "c1", "type": "claim", "label": "Claim"},
                            ],
                            "edges": [
                                {"source": "c1", "target": "e1", "type": "supported_by"}
                            ],
                        },
                    },
                    out_html,
                )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("images/fig1.jpg", html)
            self.assertIn("图表: <code>f1</code>", html)
            self.assertIn("syncFitScale", html)

    def test_write_multihop_qa_html_uses_compact_media_labels_without_caption(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "images"
            images_dir.mkdir()
            for name in ("fig1.jpg", "fig2.jpg"):
                (images_dir / name).write_bytes(b"fake")
            out_html = root / "multihop_qa_output.html"
            with mock.patch(
                "scimmr.construction.core.viz.qa_html.infer_images_dir",
                return_value=images_dir,
            ):
                write_multihop_qa_html(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["f1"],
                        "llm_question": {
                            "question": "What does the figure suggest?",
                            "involved_reference_ids": ["f1"],
                        },
                        "llm_standard_answer": {
                            "answer": "Observation A supports the claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observation A",
                                    "summary": "From Figure 1, establish Observation A.",
                                    "source_node_ids": ["f1"],
                                    "source_reference_ids": ["f1"],
                                    "source_basis_ids": [],
                                }
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "f1",
                                    "type": "figure_ref",
                                    "label": "Long caption text that should not appear in the left image meta",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "source_media_paths": ["fig1.jpg", "fig2.jpg"],
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                            ],
                            "edges": [],
                        },
                    },
                    out_html,
                )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("Figure 1 [1]", html)
            self.assertIn("Figure 1 [2]", html)
            self.assertIn('"description":"Figure1.Figurelabel."', html.replace(" ", ""))

    def test_write_multihop_qa_html_uses_local_aliases_in_display(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "images"
            images_dir.mkdir()
            for name in ("fig9.jpg", "tab2.jpg", "tab4.jpg"):
                (images_dir / name).write_bytes(b"fake")
            out_html = root / "multihop_qa_output.html"
            with mock.patch(
                "scimmr.construction.core.viz.qa_html.infer_images_dir",
                return_value=images_dir,
            ):
                write_multihop_qa_html(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["figure_ref_9", "table_ref_2", "table_ref_4"],
                        "llm_question": {
                            "question": "When Figure 9 is read together with Table 2 and Table 4, what follows?",
                            "involved_reference_ids": ["figure_ref_9", "table_ref_2", "table_ref_4"],
                        },
                        "llm_standard_answer": {
                            "answer": "The combined evidence supports the preferred claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Table 4 reports the gains.",
                                    "summary": "From Table 4, identify the gain pattern.",
                                    "source_node_ids": ["table_ref_4"],
                                    "source_reference_ids": ["table_ref_4"],
                                    "source_basis_ids": [],
                                },
                                {
                                    "step": 2,
                                    "derived_node_id": "c1",
                                    "derived_node_type": "claim",
                                    "derived_statement": "Claim",
                                    "summary": "Combine the earlier evidence to support the claim.",
                                    "source_node_ids": ["e1"],
                                    "source_reference_ids": [],
                                    "source_basis_ids": [],
                                },
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "figure_ref_9",
                                    "type": "figure_ref",
                                    "label": "Figure 9 training dynamics comparison",
                                    "caption_text": "Figure 9. Training dynamics comparison.",
                                    "attributes": {"citation": "Figure 9"},
                                    "media_path": "fig9.jpg",
                                },
                                {
                                    "id": "table_ref_2",
                                    "type": "table_ref",
                                    "label": "Table 2 token efficiency summary",
                                    "caption_text": "Table 2. Token efficiency summary.",
                                    "attributes": {"citation": "Table 2"},
                                    "media_path": "tab2.jpg",
                                },
                                {
                                    "id": "table_ref_4",
                                    "type": "table_ref",
                                    "label": "Table 4 benchmark comparison",
                                    "caption_text": "Table 4. Benchmark comparison.",
                                    "attributes": {"citation": "Table 4"},
                                    "media_path": "tab4.jpg",
                                },
                                {"id": "e1", "type": "evidence", "label": "Table 4 reports the gains."},
                                {"id": "c1", "type": "claim", "label": "Claim"},
                            ],
                            "edges": [
                                {"source": "c1", "target": "e1", "type": "supported_by"},
                                {"source": "e1", "target": "table_ref_4", "type": "proven_by"},
                            ],
                        },
                    },
                    out_html,
                )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("Figure 1", html)
            self.assertIn("Table 1", html)

    def test_write_multihop_qa_html_renders_evidence_overlay_from_planner_key_region(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "images"
            images_dir.mkdir()
            (images_dir / "fig1.jpg").write_bytes(b"fake")
            out_html = root / "multihop_qa_output.html"
            with mock.patch(
                "scimmr.construction.core.viz.qa_html.infer_images_dir",
                return_value=images_dir,
            ):
                write_multihop_qa_html(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["f1"],
                        "llm_question": {
                            "question": "What does the figure suggest?",
                            "involved_reference_ids": ["f1"],
                        },
                        "llm_question_planner": {
                            "evidence_dialogues": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_statement": "Observation A",
                                    "source_reference_ids": ["f1"],
                                    "source_basis_ids": [],
                                    "key_region": [0.1, 0.2, 0.4, 0.6],
                                    "sample_count": 1,
                                    "samples": [
                                        {
                                            "sample_index": 1,
                                            "observation_question": "Which pattern matters most?",
                                        }
                                    ],
                                }
                            ]
                        },
                        "llm_standard_answer": {
                            "answer": "Observation A supports the claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observation A",
                                    "summary": "From Figure 1, establish Observation A.",
                                    "source_node_ids": ["f1"],
                                    "source_reference_ids": ["f1"],
                                    "source_basis_ids": [],
                                }
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "f1",
                                    "type": "figure_ref",
                                    "label": "Figure label",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "media_path": "fig1.jpg",
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                            ],
                            "edges": [{"source": "e1", "target": "f1", "type": "proven_by"}],
                        },
                    },
                    out_html,
                )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("ref-stage-scene", html)
            self.assertIn("ref-stage-overlay", html)
            self.assertIn("renderOverlay", html)
            self.assertIn("bbox-rect", html)
            self.assertIn('"overlay":{"enabled":true,"region":[0.1,0.2,0.4,0.6],"message":""}', html.replace(" ", ""))

    def test_write_multihop_qa_html_does_not_render_overlay_for_claim_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_html = root / "multihop_qa_output.html"
            write_multihop_qa_html(
                {
                    "article_id": "paper-x",
                    "llm_question_planner": {
                        "evidence_dialogues": [
                            {
                                "step": 1,
                                "derived_node_id": "e1",
                                "derived_statement": "Observation A",
                                "source_reference_ids": ["f1"],
                                "source_basis_ids": [],
                                "key_region": [0.1, 0.2, 0.4, 0.6],
                                "sample_count": 1,
                                "samples": [{"sample_index": 1, "observation_question": "Question"}],
                            }
                        ]
                    },
                    "llm_standard_answer": {
                        "answer": "Claim",
                        "trajectory_steps": [
                            {
                                "step": 1,
                                "derived_node_id": "c1",
                                "derived_node_type": "claim",
                                "derived_statement": "Claim",
                                "summary": "Combine the earlier evidence to support the claim.",
                                "source_node_ids": ["e1"],
                                "source_reference_ids": [],
                                "source_basis_ids": [],
                            }
                        ],
                    },
                    "subgraph": {
                        "article_summary": "summary",
                        "nodes": [
                            {"id": "e1", "type": "evidence", "label": "Evidence"},
                            {"id": "c1", "type": "claim", "label": "Claim"},
                        ],
                        "edges": [{"source": "c1", "target": "e1", "type": "supported_by"}],
                    },
                },
                out_html,
            )
            html = out_html.read_text(encoding="utf-8")
            self.assertNotIn('"overlay":{"enabled":true', html.replace(" ", ""))

    def test_write_multihop_qa_html_skips_overlay_for_multi_media_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "images"
            images_dir.mkdir()
            for name in ("fig1.jpg", "fig2.jpg"):
                (images_dir / name).write_bytes(b"fake")
            out_html = root / "multihop_qa_output.html"
            with mock.patch(
                "scimmr.construction.core.viz.qa_html.infer_images_dir",
                return_value=images_dir,
            ):
                write_multihop_qa_html(
                    {
                        "article_id": "paper-x",
                        "selected_reference_ids": ["f1"],
                        "llm_question_planner": {
                            "evidence_dialogues": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_statement": "Observation A",
                                    "source_reference_ids": ["f1"],
                                    "source_basis_ids": [],
                                    "key_region": [0.1, 0.2, 0.4, 0.6],
                                    "sample_count": 1,
                                    "samples": [{"sample_index": 1, "observation_question": "Question"}],
                                }
                            ]
                        },
                        "llm_standard_answer": {
                            "answer": "Observation A supports the claim.",
                            "trajectory_steps": [
                                {
                                    "step": 1,
                                    "derived_node_id": "e1",
                                    "derived_node_type": "evidence",
                                    "derived_statement": "Observation A",
                                    "summary": "From Figure 1, establish Observation A.",
                                    "source_node_ids": ["f1"],
                                    "source_reference_ids": ["f1"],
                                    "source_basis_ids": [],
                                }
                            ],
                        },
                        "subgraph": {
                            "article_summary": "summary",
                            "nodes": [
                                {
                                    "id": "f1",
                                    "type": "figure_ref",
                                    "label": "Figure label",
                                    "caption_text": "Figure 1. Figure label.",
                                    "attributes": {"citation": "Figure 1"},
                                    "source_media_paths": ["fig1.jpg", "fig2.jpg"],
                                },
                                {"id": "e1", "type": "evidence", "label": "Evidence"},
                            ],
                            "edges": [{"source": "e1", "target": "f1", "type": "proven_by"}],
                        },
                    },
                    out_html,
                )
            html = out_html.read_text(encoding="utf-8")
            self.assertIn("当前不叠加框以避免将单个 bbox 误标到错误图片", html)
            self.assertIn('"overlay":{"enabled":false', html.replace(" ", ""))

    def test_infer_images_dir_uses_current_paper_inputs_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            images_dir = root / "computer" / "output_results" / "2603.13398v1_parsed" / "images"
            images_dir.mkdir(parents=True)
            with mock.patch(
                "scimmr.construction.core.viz.edge_gallery._paper_inputs_root",
                return_value=root,
            ):
                found = infer_images_dir({"article_id": "2603.13398v1"}, root / "argument_graph.json")
            self.assertEqual(found, images_dir)

    def test_infer_images_dir_prefers_content_list_neighbor_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content_list = root / "other" / "paper-123" / "content_list_v2.json"
            images_dir = content_list.parent / "images"
            images_dir.mkdir(parents=True)
            content_list.write_text("[]", encoding="utf-8")
            qa_json_path = root / "output" / "paper-123" / "multihop_qa_output.json"
            relative_content_list = os.path.relpath(content_list.resolve(), start=qa_json_path.parent.resolve()).replace(
                "\\", "/"
            )

            found = infer_images_dir(
                {
                    "article_id": "paper-123",
                    "content_list_path": relative_content_list,
                },
                qa_json_path,
            )

            self.assertEqual(found, images_dir.resolve())

    def test_write_interactive_html_includes_hover_tooltip_css(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_json = root / "argument_graph.json"
            graph_json.write_text(
                """
                {
                  "nodes": [
                    {"id": "e1", "type": "evidence", "label": "Evidence detail"},
                    {"id": "c1", "type": "claim", "label": "Claim detail"}
                  ],
                  "edges": [
                    {"source": "c1", "target": "e1", "type": "supported_by", "rationale": "because"}
                  ]
                }
                """,
                encoding="utf-8",
            )
            out_html = root / "argument_graph.html"
            write_interactive_html(graph_json, out_html)
            html = out_html.read_text(encoding="utf-8")
            self.assertIn(".vis-tooltip", html)
            self.assertIn("tooltipDelay: 80", html)


if __name__ == "__main__":
    unittest.main()
