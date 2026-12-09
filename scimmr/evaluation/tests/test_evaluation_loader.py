from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scimmr.evaluation.core.evaluation_loader import (
    _compute_dependency_depth_from_payload,
    _extract_dependency_path,
    _extract_final_claim,
    _extract_missing_knowledge_units,
    _extract_required_basis_nodes,
    _extract_required_evidence_nodes,
    _extract_required_intermediate_claims,
    _extract_standard_answer,
    _extract_witness_node_ids,
    _validate_qa_local_reference_ids,
    load_samples_from_qa_json,
    normalize_sample,
)
from scimmr.evaluation.core.evaluation_schemas import EvaluationSample


def _minimal_payload(**overrides: object) -> dict:
    payload: dict = {
        "article_id": "paper-1",
        "selected_reference_ids": ["image_1"],
        "subgraph": {
            "nodes": [
                {"id": "image_1", "type": "figure_ref", "label": "Fig 1"},
                {"id": "evidence_a", "type": "evidence", "label": "Observation A"},
                {"id": "claim_final", "type": "claim", "label": "Final claim text"},
                {"id": "basis_1", "type": "established_basis", "label": "Background"},
            ],
            "edges": [],
        },
        "gold_derivation": {
            "witness_node_ids": ["image_1", "evidence_a", "claim_final"],
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_final",
                "preferred_claim_label": "Final claim text",
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_statement": "Observation A",
                        "source_reference_ids": ["image_1"],
                        "dependency_step_ids": [],
                    },
                    {
                        "step": 2,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_final",
                        "derived_statement": "Final claim text",
                        "source_node_ids": ["evidence_a"],
                        "dependency_step_ids": [1],
                    },
                ],
            },
        },
        "llm_question_planner": {
            "transition_bridges": [
                {
                    "step": 2,
                    "derived_node_id": "claim_final",
                    "missing_knowledge_units": ["background context needed"],
                    "support_status": "insufficient",
                }
            ],
        },
        "llm_question": {"question": "What does the figure show?"},
    }
    payload.update(overrides)
    return payload


class WitnessExtractionTests(unittest.TestCase):
    def test_direct_witness_field(self) -> None:
        payload = _minimal_payload()
        ids = _extract_witness_node_ids(payload)
        self.assertEqual(set(ids), {"image_1", "evidence_a", "claim_final"})

    def test_trajectory_witness_fallback(self) -> None:
        payload = _minimal_payload()
        del payload["gold_derivation"]["witness_node_ids"]
        payload["gold_derivation"]["preferred_claim_trajectory"] = {
            "witness_node_ids": ["image_1", "evidence_a"],
        }
        ids = _extract_witness_node_ids(payload)
        self.assertEqual(set(ids), {"image_1", "evidence_a"})

    def test_execution_plan_fallback(self) -> None:
        payload = _minimal_payload()
        del payload["gold_derivation"]["witness_node_ids"]
        ids = _extract_witness_node_ids(payload)
        self.assertIn("evidence_a", ids)
        self.assertIn("claim_final", ids)

    def test_empty_when_missing(self) -> None:
        payload = _minimal_payload()
        payload["gold_derivation"] = {}
        ids = _extract_witness_node_ids(payload)
        self.assertEqual(ids, [])


class EvidenceNodesTests(unittest.TestCase):
    def test_filters_witness_by_evidence_type(self) -> None:
        payload = _minimal_payload()
        nodes = _extract_required_evidence_nodes(payload, payload["subgraph"])
        self.assertEqual(nodes, ["evidence_a"])

    def test_fallback_to_execution_plan_observation(self) -> None:
        payload = _minimal_payload()
        # Remove evidence from subgraph nodes
        payload["subgraph"]["nodes"] = [
            {"id": "image_1", "type": "figure_ref", "label": "Fig 1"},
            {"id": "claim_final", "type": "claim", "label": "Final claim text"},
        ]
        nodes = _extract_required_evidence_nodes(payload, payload["subgraph"])
        self.assertEqual(nodes, ["evidence_a"])

    def test_empty_when_no_evidence(self) -> None:
        payload = _minimal_payload()
        payload["gold_derivation"]["preferred_claim_execution_plan"]["steps"] = [
            {
                "step": 1,
                "step_kind": "final_claim",
                "derived_node_id": "claim_final",
                "derived_statement": "Final",
            }
        ]
        payload["gold_derivation"]["witness_node_ids"] = ["claim_final"]
        nodes = _extract_required_evidence_nodes(payload, payload["subgraph"])
        self.assertEqual(nodes, [])


class IntermediateClaimsTests(unittest.TestCase):
    def test_extracts_intermediate_claims(self) -> None:
        payload = _minimal_payload()
        payload["gold_derivation"]["preferred_claim_execution_plan"]["steps"] = [
            {
                "step": 1,
                "step_kind": "observation",
                "derived_node_id": "evidence_a",
                "derived_statement": "Evidence A",
            },
            {
                "step": 2,
                "step_kind": "intermediate_claim",
                "derived_node_id": "claim_mid",
                "derived_statement": "Mid claim",
            },
            {
                "step": 3,
                "step_kind": "final_claim",
                "derived_node_id": "claim_final",
                "derived_statement": "Final claim",
            },
        ]
        claims = _extract_required_intermediate_claims(payload)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["node_id"], "claim_mid")

    def test_empty_without_gold_derivation(self) -> None:
        payload = _minimal_payload()
        payload.pop("gold_derivation", None)
        claims = _extract_required_intermediate_claims(payload)
        self.assertEqual(claims, [])


class MissingKnowledgeTests(unittest.TestCase):
    def test_extracts_from_bridges(self) -> None:
        payload = _minimal_payload()
        units = _extract_missing_knowledge_units(payload)
        self.assertIn("background context needed", units)

    def test_empty_without_planner(self) -> None:
        payload = _minimal_payload()
        payload.pop("llm_question_planner", None)
        units = _extract_missing_knowledge_units(payload)
        self.assertEqual(units, [])


class FinalClaimTests(unittest.TestCase):
    def test_extracts_from_execution_plan(self) -> None:
        payload = _minimal_payload()
        claim = _extract_final_claim(payload)
        self.assertEqual(claim["node_id"], "claim_final")
        self.assertIn("Final claim", claim["statement"])

    def test_fallback_to_plan_metadata(self) -> None:
        payload = _minimal_payload()
        payload["gold_derivation"]["preferred_claim_execution_plan"]["steps"] = []
        claim = _extract_final_claim(payload)
        self.assertEqual(claim["node_id"], "claim_final")
        self.assertEqual(claim["statement"], "Final claim text")


class DependencyPathTests(unittest.TestCase):
    def test_extracts_ordered_path(self) -> None:
        payload = _minimal_payload()
        path = _extract_dependency_path(payload)
        self.assertEqual(path, ["evidence_a", "claim_final"])

    def test_computes_dependency_depth_from_execution_plan(self) -> None:
        payload = _minimal_payload()
        depth = _compute_dependency_depth_from_payload(payload, ["image_1", "evidence_a", "claim_final"])
        self.assertEqual(depth, 2)

    def test_uses_trajectory_dependency_depth_when_present(self) -> None:
        payload = _minimal_payload()
        payload["gold_derivation"]["preferred_claim_trajectory"] = {"dependency_depth": 5}
        depth = _compute_dependency_depth_from_payload(payload, ["image_1", "evidence_a", "claim_final"])
        self.assertEqual(depth, 5)

    def test_uses_top_level_candidate_selection_dependency_depth(self) -> None:
        payload = _minimal_payload()
        payload["candidate_selection"] = {"dependency_depth": 5}
        depth = _compute_dependency_depth_from_payload(payload, ["image_1", "evidence_a", "claim_final"])
        self.assertEqual(depth, 5)

    def test_uses_subgraph_meta_candidate_selection_dependency_depth(self) -> None:
        payload = _minimal_payload()
        payload["subgraph"]["subgraph_meta"] = {
            "candidate_selection": {"dependency_depth": 5}
        }
        depth = _compute_dependency_depth_from_payload(payload, ["image_1", "evidence_a", "claim_final"])
        self.assertEqual(depth, 5)


class StandardAnswerTests(unittest.TestCase):
    def test_prefers_llm_standard_answer_when_present(self) -> None:
        payload = _minimal_payload()
        payload["llm_standard_answer"] = {"answer": "Canonical standard answer"}
        payload["gold_derivation"]["standard_answer"] = "Older gold answer"
        answer = _extract_standard_answer(payload)
        self.assertEqual(answer, "Canonical standard answer")

    def test_uses_gold_answer_when_llm_standard_answer_missing(self) -> None:
        payload = _minimal_payload()
        payload["gold_derivation"]["standard_answer"] = "Gold answer here"
        answer = _extract_standard_answer(payload)
        self.assertEqual(answer, "Gold answer here")

    def test_fallback_to_final_claim(self) -> None:
        payload = _minimal_payload()
        answer = _extract_standard_answer(payload)
        self.assertEqual(answer, "Final claim text")


class NormalizeSampleTests(unittest.TestCase):
    def test_normalizes_basic_sample(self) -> None:
        payload = _minimal_payload()
        sample, flags = normalize_sample(
            payload,
            article_id="paper-1",
            candidate_id="c1",
            sample_id="paper-1:c1",
        )
        self.assertIsInstance(sample, EvaluationSample)
        self.assertEqual(sample.sample_id, "paper-1:c1")
        self.assertEqual(sample.question, "What does the figure show?")
        self.assertEqual(sample.selected_reference_ids, ["image_1"])
        # standard_answer_from_final_claim_fallback is no longer a review flag (normal path)
        self.assertEqual(sample.standard_answer, "Final claim text")

    def test_normalize_with_missing_fields(self) -> None:
        payload: dict = {
            "selected_reference_ids": [],
            "subgraph": {"nodes": [], "edges": []},
            "llm_question": {"question": "Q?"},
        }
        sample, flags = normalize_sample(
            payload,
            article_id="paper-x",
            candidate_id="c1",
            sample_id="paper-x:c1",
        )
        self.assertEqual(sample.sample_id, "paper-x:c1")
        self.assertEqual(sample.witness_node_ids, [])
        self.assertIn("empty_witness_node_ids", flags)
        self.assertIn("empty_standard_answer", flags)

    def test_query_profile_uses_graph_depth_bucket(self) -> None:
        payload = _minimal_payload(
            selected_reference_ids=["image_1", "image_2", "image_3"],
            gold_derivation={
                "witness_node_ids": ["image_1", "image_2", "e1", "c1", "e2", "c2", "claim_final"],
                "preferred_claim_trajectory": {"dependency_depth": 5},
                "preferred_claim_execution_plan": {
                    "preferred_claim_id": "claim_final",
                    "preferred_claim_label": "Final claim text",
                    "steps": [
                        {"step": 1, "step_kind": "observation", "derived_node_id": "e1", "derived_statement": "E1", "source_node_ids": ["image_1"]},
                        {"step": 2, "step_kind": "intermediate_claim", "derived_node_id": "c1", "derived_statement": "C1", "source_node_ids": ["e1"]},
                        {"step": 3, "step_kind": "observation", "derived_node_id": "e2", "derived_statement": "E2", "source_node_ids": ["image_2"]},
                        {"step": 4, "step_kind": "intermediate_claim", "derived_node_id": "c2", "derived_statement": "C2", "source_node_ids": ["c1", "e2"]},
                        {"step": 5, "step_kind": "final_claim", "derived_node_id": "claim_final", "derived_statement": "Final claim text", "source_node_ids": ["c2"]},
                    ],
                },
            },
        )
        sample, _ = normalize_sample(
            payload,
            article_id="paper-1",
            candidate_id="c1",
            sample_id="paper-1:c1",
        )
        self.assertEqual(sample.query_profile.derivation_depth, "deep_derivation")
        self.assertEqual(sample.query_profile.evidence_breadth, "medium")


class LoadSamplesTests(unittest.TestCase):
    def test_loads_root_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multihop_qa_output.json"
            payload = _minimal_payload()
            path.write_text(json.dumps(payload), encoding="utf-8")
            results = load_samples_from_qa_json(path)
        self.assertEqual(len(results), 1)
        sample, flags = results[0]
        self.assertEqual(sample.candidate_id, "root")
        self.assertEqual(sample.standard_answer, "Final claim text")

    def test_loads_candidate_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multihop_qa_output.json"
            payload = dict(_minimal_payload())
            payload["question_candidates"] = [
                dict(_minimal_payload(candidate_id="candidate_01")),
                dict(_minimal_payload(candidate_id="candidate_02")),
            ]
            path.write_text(json.dumps(payload), encoding="utf-8")
            results = load_samples_from_qa_json(path)
        self.assertEqual(len(results), 2)
        cids = {s.candidate_id for s, _ in results}
        self.assertEqual(cids, {"candidate_01", "candidate_02"})


class BasisNodesTests(unittest.TestCase):
    def test_extracts_basis_nodes_in_witness(self) -> None:
        payload = _minimal_payload()
        payload["gold_derivation"]["witness_node_ids"].append("basis_1")
        nodes = _extract_required_basis_nodes(payload, payload["subgraph"])
        self.assertEqual(nodes, ["basis_1"])

    def test_empty_when_basis_not_in_witness(self) -> None:
        payload = _minimal_payload()
        nodes = _extract_required_basis_nodes(payload, payload["subgraph"])
        self.assertEqual(nodes, [])


class OldRefIdRejectionTests(unittest.TestCase):
    def test_valid_qa_local_ids_pass(self) -> None:
        payload = _minimal_payload(
            selected_reference_ids=["image_1", "table_2"],
        )
        invalid = _validate_qa_local_reference_ids(payload)
        self.assertEqual(invalid, [])

    def test_old_ref_ids_are_detected(self) -> None:
        payload = _minimal_payload(
            selected_reference_ids=["ref_001"],
        )
        invalid = _validate_qa_local_reference_ids(payload)
        self.assertIn("ref_001", invalid)

    def test_mixed_ids_detects_old_only(self) -> None:
        payload = _minimal_payload(
            selected_reference_ids=["image_1", "ref_002", "table_1"],
        )
        invalid = _validate_qa_local_reference_ids(payload)
        self.assertEqual(invalid, ["ref_002"])

    def test_old_ref_in_execution_plan_detected(self) -> None:
        payload = _minimal_payload(
            selected_reference_ids=["image_1"],
            gold_derivation={
                "witness_node_ids": ["image_1", "evidence_a", "claim_final"],
                "preferred_claim_execution_plan": {
                    "preferred_claim_id": "claim_final",
                    "preferred_claim_label": "Final",
                    "steps": [{
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_statement": "Evidence",
                        "source_reference_ids": ["ref_003"],
                    }],
                },
            },
        )
        invalid = _validate_qa_local_reference_ids(payload)
        self.assertIn("ref_003", invalid)

    def test_normalize_sample_flags_old_ref(self) -> None:
        payload = _minimal_payload(
            selected_reference_ids=["ref_001"],
            gold_derivation={
                "witness_node_ids": ["ref_001", "evidence_a", "claim_final"],
                "preferred_claim_execution_plan": {
                    "preferred_claim_id": "claim_final",
                    "preferred_claim_label": "Final claim text",
                    "steps": [{
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_statement": "Observation A",
                        "source_reference_ids": ["ref_001"],
                    }, {
                        "step": 2,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_final",
                        "derived_statement": "Final claim text",
                        "source_node_ids": ["evidence_a"],
                    }],
                },
            },
        )
        sample, flags = normalize_sample(
            payload,
            article_id="paper-1",
            candidate_id="c1",
            sample_id="paper-1:c1",
        )
        self.assertIn("invalid_qa_reference_contract", flags)
