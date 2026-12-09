from __future__ import annotations

import unittest

from scimmr.evaluation.core.query_profile import (
    _classify_derivation_depth,
    _classify_evidence_breadth,
    _classify_support_openness,
    build_query_profile,
)
from scimmr.evaluation.core.evaluation_schemas import QueryProfile


class EvidenceBreadthTests(unittest.TestCase):
    def test_low_single_ref_two_evidence(self) -> None:
        result = _classify_evidence_breadth(["ref_001"], ["ev1", "ev2"])
        self.assertEqual(result, "low")

    def test_low_two_refs_two_evidence(self) -> None:
        result = _classify_evidence_breadth(["ref_001", "ref_002"], ["ev1", "ev2"])
        self.assertEqual(result, "low")

    def test_medium_three_refs(self) -> None:
        result = _classify_evidence_breadth(["ref_001", "ref_002", "ref_003"], ["ev1"])
        self.assertEqual(result, "medium")

    def test_medium_three_evidence(self) -> None:
        result = _classify_evidence_breadth(["ref_001"], ["ev1", "ev2", "ev3"])
        self.assertEqual(result, "medium")

    def test_high_five_refs(self) -> None:
        result = _classify_evidence_breadth(
            ["r1", "r2", "r3", "r4", "r5"], ["ev1"]
        )
        self.assertEqual(result, "high")

    def test_high_five_evidence(self) -> None:
        result = _classify_evidence_breadth(
            ["ref_001"], ["ev1", "ev2", "ev3", "ev4", "ev5"]
        )
        self.assertEqual(result, "high")

    def test_conflict_takes_higher(self) -> None:
        # ref_count=3 -> medium, evidence_count=5 -> high
        result = _classify_evidence_breadth(
            ["r1", "r2", "r3"], ["e1", "e2", "e3", "e4", "e5"]
        )
        self.assertEqual(result, "high")


class SupportOpennessTests(unittest.TestCase):
    def test_closed_no_basis_no_missing_knowledge(self) -> None:
        result = _classify_support_openness(
            question="What does the figure show?",
            required_basis_nodes=[],
            missing_knowledge_units=[],
            final_claim_statement="The figure shows a visible trend.",
        )
        self.assertEqual(result, "closed")

    def test_contextual_with_basis_nodes(self) -> None:
        result = _classify_support_openness(
            question="What does the figure show?",
            required_basis_nodes=["basis_1"],
            missing_knowledge_units=[],
            final_claim_statement="The figure shows a visible trend.",
        )
        self.assertEqual(result, "contextual")

    def test_contextual_with_missing_knowledge(self) -> None:
        result = _classify_support_openness(
            question="What does the figure show?",
            required_basis_nodes=[],
            missing_knowledge_units=["needs domain context"],
            final_claim_statement="The figure shows a visible trend.",
        )
        self.assertEqual(result, "contextual")

    def test_contextual_when_claim_not_visual(self) -> None:
        result = _classify_support_openness(
            question="What does the figure show?",
            required_basis_nodes=[],
            missing_knowledge_units=[],
            final_claim_statement="The method requires external domain knowledge.",
        )
        self.assertEqual(result, "contextual")

    def test_research_open_by_keyword(self) -> None:
        result = _classify_support_openness(
            question="Explain the mechanism of action and future work.",
            required_basis_nodes=[],
            missing_knowledge_units=[],
            final_claim_statement="The figure shows a visible trend.",
        )
        self.assertEqual(result, "research_open")

    def test_research_open_by_broader_implication(self) -> None:
        result = _classify_support_openness(
            question="What broader implication does this have?",
            required_basis_nodes=[],
            missing_knowledge_units=[],
            final_claim_statement="The figure shows a visible trend.",
        )
        self.assertEqual(result, "research_open")


class DerivationDepthTests(unittest.TestCase):
    def test_shallow_by_depth_three(self) -> None:
        result = _classify_derivation_depth([], ["ev1", "claim_final"])
        self.assertEqual(result, "shallow_derivation")

    def test_shallow_by_depth_three_with_intermediate(self) -> None:
        result = _classify_derivation_depth(
            [{"node_id": "c1", "statement": "Mid"}],
            ["ev1", "c1", "claim_final"],
        )
        self.assertEqual(result, "shallow_derivation")

    def test_medium_by_depth_four(self) -> None:
        result = _classify_derivation_depth(
            [],
            ["step1", "step2", "step3", "step4"],
        )
        self.assertEqual(result, "medium_derivation")

    def test_deep_by_depth_five(self) -> None:
        result = _classify_derivation_depth(
            [
                {"node_id": "c1", "statement": "Mid1"},
                {"node_id": "c2", "statement": "Mid2"},
            ],
            ["s1", "s2", "s3", "s4", "s5"],
        )
        self.assertEqual(result, "deep_derivation")

    def test_depth_from_dependency_depths(self) -> None:
        result = _classify_derivation_depth(
            [],
            [],
            dependency_depths={1: 5},
        )
        self.assertEqual(result, "deep_derivation")


class BuildQueryProfileTests(unittest.TestCase):
    def test_returns_query_profile(self) -> None:
        profile = build_query_profile(
            required_reference_ids=["ref_001"],
            required_evidence_nodes=["ev1"],
            required_intermediate_claims=[],
            required_basis_nodes=[],
            missing_knowledge_units=[],
            final_claim_statement="The figure shows a visible trend.",
            question="What does the figure show?",
            dependency_path=["ev1", "claim_final"],
        )
        self.assertIsInstance(profile, QueryProfile)
        self.assertEqual(profile.evidence_breadth, "low")
        self.assertEqual(profile.support_openness, "closed")
        self.assertEqual(profile.derivation_depth, "shallow_derivation")

    def test_complex_profile(self) -> None:
        profile = build_query_profile(
            required_reference_ids=["r1", "r2", "r3"],
            required_evidence_nodes=["e1", "e2", "e3", "e4"],
            required_intermediate_claims=[
                {"node_id": "c1", "statement": "Mid1"},
                {"node_id": "c2", "statement": "Mid2"},
            ],
            required_basis_nodes=["basis_1"],
            missing_knowledge_units=["some context"],
            final_claim_statement="Method requires domain knowledge.",
            question="Explain the mechanism.",
            dependency_path=["e1", "c1", "c2", "claim_final"],
        )
        self.assertEqual(profile.evidence_breadth, "medium")
        self.assertEqual(profile.support_openness, "contextual")
        self.assertEqual(profile.derivation_depth, "medium_derivation")
