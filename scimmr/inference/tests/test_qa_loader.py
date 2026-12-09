from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scimmr.inference.core.qa_loader import load_task_view


def _candidate_payload(*, candidate_id: str, image_path: str) -> dict:
    return {
        "article_id": "paper-1",
        "discipline": "biology",
        "prompt_profile": "biology",
        "candidate_id": candidate_id,
        "selected_reference_ids": ["image_1"],
        "subgraph": {
            "nodes": [
                {"id": "image_1", "type": "figure_ref", "media_path": image_path, "caption_text": "Figure 1"},
                {"id": "evidence_a", "type": "evidence", "label": "Observation"},
                {"id": "claim_mid", "type": "claim", "label": "Intermediate claim"},
                {"id": "claim_final", "type": "claim", "label": "Final claim"},
            ],
            "edges": [],
        },
        "gold_derivation": {
            "preferred_claim_execution_plan": {
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation",
                        "source_node_ids": ["image_1"],
                        "source_reference_ids": ["image_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [],
                        "requires_all_inputs": True,
                    },
                    {
                        "step": 2,
                        "step_kind": "intermediate_claim",
                        "derived_node_id": "claim_mid",
                        "derived_node_type": "claim",
                        "derived_statement": "Intermediate claim",
                        "source_node_ids": ["evidence_a"],
                        "source_reference_ids": ["image_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [1],
                        "requires_all_inputs": True,
                    },
                    {
                        "step": 3,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_final",
                        "derived_node_type": "claim",
                        "derived_statement": "Final claim",
                        "source_node_ids": ["claim_mid"],
                        "source_reference_ids": ["image_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [2],
                        "requires_all_inputs": True,
                    },
                ]
            }
        },
        "llm_question_planner": {
            "preferred_claim_id": "claim_final",
            "preferred_claim_label": "Final claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation",
                    "source_reference_ids": ["image_1"],
                    "source_basis_ids": [],
                    "key_region": [0.0, 0.0, 1.0, 1.0],
                    "sample_count": 1,
                    "samples": [{"sample_index": 1, "observation_question": "What do you see?"}],
                }
            ],
            "transition_bridges": [
                {
                    "step": 2,
                    "derived_node_id": "claim_mid",
                    "bridge_question": "How does the observation support the claim?",
                    "support_status": "sufficient",
                    "support_gap_rationale": "",
                    "missing_knowledge_units": [],
                    "covered_basis_ids": [],
                }
            ],
        },
        "llm_question": {"question": "What does Figure 1 imply?"},
    }


class TaskLoaderTests(unittest.TestCase):
    def test_loads_legacy_root_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multihop_qa_output.json"
            payload = _candidate_payload(candidate_id="root", image_path="/tmp/x.png")
            path.write_text(json.dumps(payload), encoding="utf-8")
            task = load_task_view(path)

        self.assertEqual(task.candidate_id, "root")
        self.assertEqual(task.article_id, "paper-1")
        self.assertEqual([step.derived_node_id for step in task.evidence_steps], ["evidence_a"])
        self.assertEqual([step.derived_node_id for step in task.claim_steps], ["claim_mid"])
        self.assertEqual(task.final_step.derived_node_id if task.final_step else "", "claim_final")

    def test_loads_root_payload_without_explicit_selected_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multihop_qa_output.json"
            payload = _candidate_payload(candidate_id="root", image_path="/tmp/x.png")
            payload["candidate_outputs"] = [
                {
                    "candidate_id": "candidate_01",
                    "output_json_path": "/tmp/a.json",
                    "output_html_path": "/tmp/a.html",
                },
                {
                    "candidate_id": "candidate_02",
                    "output_json_path": "/tmp/b.json",
                    "output_html_path": "/tmp/b.html",
                },
            ]
            path.write_text(json.dumps(payload), encoding="utf-8")
            task = load_task_view(path)

        self.assertEqual(task.candidate_id, "root")
        self.assertEqual(task.reference_nodes["image_1"]["media_path"], "/tmp/x.png")

    def test_loads_candidate_json_directly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "candidate_01.json"
            payload = _candidate_payload(candidate_id="candidate_01", image_path="/tmp/c.png")
            path.write_text(json.dumps(payload), encoding="utf-8")
            task = load_task_view(path, candidate_id="candidate_01")

        self.assertEqual(task.candidate_id, "candidate_01")
        self.assertEqual(task.question, "What does Figure 1 imply?")
