from __future__ import annotations

import unittest

from scimmr.construction.core.qa.constants import (
    QUESTION_RUBRIC_DIMENSION_WEIGHTS,
    QUESTION_RUBRIC_PASSING_SCORE,
)
from scimmr.construction.core.qa.trajectory import (
    _default_response_requirements,
    build_preferred_claim_execution_plan,
)
from scimmr.construction.core.qa.validation import (
    _evidence_dialogue_output_valid,
    _fallback_question_payload,
    _fallback_question_planner_payload,
    _question_output_valid,
    _question_planner_output_valid,
    _question_rubric_output_valid,
    _standard_output_valid,
    _transition_question_output_valid,
)
from scimmr.construction.tests.qa_fixtures import sample_gold_derivation


def rubric_payload(
    *,
    normalized: dict[str, float] | None = None,
    rewrite_recommended: bool = False,
) -> dict:
    normalized = normalized or {}
    dimensions: dict[str, dict] = {}
    for key, weight in QUESTION_RUBRIC_DIMENSION_WEIGHTS.items():
        score = float(normalized.get(key, 0.8))
        dimensions[key] = {
            "raw_score": score,
            "max_score": 1,
            "normalized_score": score,
            "weight": weight,
        }
    total_weight = sum(QUESTION_RUBRIC_DIMENSION_WEIGHTS.values())
    overall_score = sum(
        item["normalized_score"] * item["weight"]
        for item in dimensions.values()
    ) / total_weight * 100
    issues = []
    if rewrite_recommended:
        issues.append(
            {
                "dimension": "stem_naturalness",
                "severity": "medium",
                "reason": "The question has a rewrite-relevant issue.",
                "fix": "Make the question more natural without leaking the answer.",
            }
        )
    return {
        "dimensions": dimensions,
        "overall_score": round(overall_score, 3),
        "rewrite_recommended": rewrite_recommended,
        "summary": "The question is mostly strong.",
        "issues": issues,
    }


class QAValidationTests(unittest.TestCase):
    def test_question_output_valid_allows_location_hints(self) -> None:
        ok, reason = _question_output_valid(
            {
                "question": "Across Figure 1 and Table 1, what broader conclusion is most strongly supported?",
                "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            ["figure_ref_1", "table_ref_1"],
        )
        self.assertTrue(ok, reason)

    def test_question_output_valid_rejects_claim_wording_leak(self) -> None:
        ok, reason = _question_output_valid(
            {
                "question": "Why does the paper support the preferred claim?",
                "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            ["figure_ref_1", "table_ref_1"],
            "Preferred claim",
        )
        self.assertFalse(ok)
        self.assertIn("too close", reason)

    def test_question_output_valid_rejects_direct_final_claim_as_question(self) -> None:
        ok, reason = _question_output_valid(
            {
                "question": "Does Figure 1 and Table 1 show that treatment improves delayed response sensitivity?",
                "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            ["figure_ref_1", "table_ref_1"],
            "Treatment improves delayed response sensitivity",
        )
        self.assertFalse(ok)
        self.assertIn("too close", reason)

    def test_question_output_valid_rejects_intermediate_claim_wording_leak(self) -> None:
        ok, reason = _question_output_valid(
            {
                "question": "Does the evidence show the intermediate claim about delayed-response sensitivity?",
                "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            ["figure_ref_1", "table_ref_1"],
            "",
            ["intermediate claim about delayed-response sensitivity"],
        )
        self.assertFalse(ok)
        self.assertIn("intermediate claim", reason)

    def test_question_output_valid_requires_response_contract(self) -> None:
        payload = {
            "question": "Analyze the key observations in the relevant materials and judge whether they support a consistent mechanistic explanation.",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": False,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "table_ref_1"],
            "",
            None,
            {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        )
        self.assertFalse(ok)
        self.assertIn("planner contract", reason)

    def test_question_output_valid_rejects_meta_reasoning_leak(self) -> None:
        payload = {
            "question": "Please summarize the intermediate conclusion first, then explain the dependency relationship, and finally give the overall judgment.",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(payload, ["figure_ref_1", "table_ref_1"])
        self.assertFalse(ok)
        self.assertIn("meta-reasoning", reason)

    def test_question_output_valid_rejects_proof_style(self) -> None:
        payload = {
            "question": "How can one prove that the framework not only achieves decoupling but also supports accelerated sampling?",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(payload, ["figure_ref_1", "table_ref_1"])
        self.assertFalse(ok)
        self.assertIn("proof", reason)

    def test_question_output_valid_rejects_duplicate_anchor_cluster(self) -> None:
        payload = {
            "question": "When Figure 1 is read together with Table 1 and Table 1, what follows?",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1", "table_ref_2"],
            "response_requirements": {
                "min_intermediate_conclusions": 2,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(payload, ["figure_ref_1", "table_ref_1", "table_ref_2"])
        self.assertFalse(ok)
        self.assertIn("repeats the same figure/table anchor", reason)

    def test_question_output_valid_allows_professional_terms(self) -> None:
        payload = {
            "question": "Across Figure 1 and Table 1, how does Fast-dLLM behave under the plug-and-play setting?",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "table_ref_1"],
        )
        self.assertTrue(ok, reason)

    def test_question_output_valid_rejects_missing_selected_reference_id(self) -> None:
        payload = {
            "question": "Across Figure 1 and Table 1, what broader conclusion is most strongly supported?",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "table_ref_1", "table_ref_2"],
        )
        self.assertFalse(ok)
        self.assertIn("exactly all provided ids", reason)

    def test_question_output_valid_rejects_missing_selected_anchor_in_stem(self) -> None:
        payload = {
            "question": "Across Figure 1 and Table 1, what broader conclusion is most strongly supported?",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1", "table_ref_2"],
            "response_requirements": {
                "min_intermediate_conclusions": 2,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "table_ref_1", "table_ref_2"],
            reference_aliases=[
                {
                    "reference_id": "figure_ref_1",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 7",
                    "question_alias_label": "Figure 1",
                },
                {
                    "reference_id": "table_ref_1",
                    "reference_type": "table_ref",
                    "paper_label": "Table 11",
                    "question_alias_label": "Table 1",
                },
                {
                    "reference_id": "table_ref_2",
                    "reference_type": "table_ref",
                    "paper_label": "Table 12",
                    "question_alias_label": "Table 2",
                },
            ],
        )
        self.assertFalse(ok)
        self.assertIn("must cover every selected anchor", reason)
        self.assertIn("Table 2", reason)

    def test_question_output_valid_allows_anchor_ranges(self) -> None:
        payload = {
            "question": "Across Figures 1-3 and Tables 1-2, what model best connects the local readouts?",
            "involved_reference_ids": ["figure_ref_1", "figure_ref_2", "figure_ref_3", "table_ref_1", "table_ref_2"],
            "response_requirements": {
                "min_intermediate_conclusions": 3,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "figure_ref_2", "figure_ref_3", "table_ref_1", "table_ref_2"],
            reference_aliases=[
                {
                    "reference_id": "figure_ref_1",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 7",
                    "question_alias_label": "Figure 1",
                },
                {
                    "reference_id": "figure_ref_2",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 8",
                    "question_alias_label": "Figure 2",
                },
                {
                    "reference_id": "figure_ref_3",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 9",
                    "question_alias_label": "Figure 3",
                },
                {
                    "reference_id": "table_ref_1",
                    "reference_type": "table_ref",
                    "paper_label": "Table 11",
                    "question_alias_label": "Table 1",
                },
                {
                    "reference_id": "table_ref_2",
                    "reference_type": "table_ref",
                    "paper_label": "Table 12",
                    "question_alias_label": "Table 2",
                },
            ],
        )
        self.assertTrue(ok, reason)

    def test_question_output_valid_allows_anchor_lists(self) -> None:
        payload = {
            "question": "Across Figures 1 and 3 and Tables 1, 2, and 4, what shared interpretation best connects the local readouts?",
            "involved_reference_ids": [
                "figure_ref_1",
                "figure_ref_3",
                "table_ref_1",
                "table_ref_2",
                "table_ref_4",
            ],
            "response_requirements": {
                "min_intermediate_conclusions": 3,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "figure_ref_3", "table_ref_1", "table_ref_2", "table_ref_4"],
            reference_aliases=[
                {
                    "reference_id": "figure_ref_1",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 7",
                    "question_alias_label": "Figure 1",
                },
                {
                    "reference_id": "figure_ref_3",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 9",
                    "question_alias_label": "Figure 3",
                },
                {
                    "reference_id": "table_ref_1",
                    "reference_type": "table_ref",
                    "paper_label": "Table 11",
                    "question_alias_label": "Table 1",
                },
                {
                    "reference_id": "table_ref_2",
                    "reference_type": "table_ref",
                    "paper_label": "Table 12",
                    "question_alias_label": "Table 2",
                },
                {
                    "reference_id": "table_ref_4",
                    "reference_type": "table_ref",
                    "paper_label": "Table 14",
                    "question_alias_label": "Table 4",
                },
            ],
        )
        self.assertTrue(ok, reason)

    def test_question_output_valid_allows_mixed_anchor_range_and_list(self) -> None:
        payload = {
            "question": "Across Figures 1-2 and 4, what pattern in the provided results supports the final comparison?",
            "involved_reference_ids": ["figure_ref_1", "figure_ref_2", "figure_ref_4"],
            "response_requirements": {
                "min_intermediate_conclusions": 2,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "figure_ref_2", "figure_ref_4"],
            reference_aliases=[
                {
                    "reference_id": "figure_ref_1",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 7",
                    "question_alias_label": "Figure 1",
                },
                {
                    "reference_id": "figure_ref_2",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 8",
                    "question_alias_label": "Figure 2",
                },
                {
                    "reference_id": "figure_ref_4",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 10",
                    "question_alias_label": "Figure 4",
                },
            ],
        )
        self.assertTrue(ok, reason)

    def test_question_output_valid_allows_collective_material_reference(self) -> None:
        payload = {
            "question": "From the provided materials, what broader pattern best connects the local readouts?",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1", "table_ref_2"],
            "response_requirements": {
                "min_intermediate_conclusions": 2,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        ok, reason = _question_output_valid(
            payload,
            ["figure_ref_1", "table_ref_1", "table_ref_2"],
            reference_aliases=[
                {
                    "reference_id": "figure_ref_1",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 7",
                    "question_alias_label": "Figure 1",
                },
                {
                    "reference_id": "table_ref_1",
                    "reference_type": "table_ref",
                    "paper_label": "Table 11",
                    "question_alias_label": "Table 1",
                },
                {
                    "reference_id": "table_ref_2",
                    "reference_type": "table_ref",
                    "paper_label": "Table 12",
                    "question_alias_label": "Table 2",
                },
            ],
        )
        self.assertTrue(ok, reason)

    def test_fallback_question_payload_prefers_compact_synthesis_style(self) -> None:
        payload = _fallback_question_payload(["figure_ref_1", "table_ref_1"])
        question = payload["question"]
        self.assertIn("Across", question)
        self.assertIn("overall answer", question)
        self.assertIn("evaluate", question)
        self.assertNotIn("intermediate conclusion", question)
        self.assertNotIn("dependency relationship", question)
        self.assertNotIn("How can one prove", question)

    def test_fallback_question_payload_uses_bridge_free_wording_when_only_observation_groups_exist(self) -> None:
        payload = _fallback_question_payload(
            ["figure_ref_1", "table_ref_1"],
            response_requirements={
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
            hint_profile={
                "reference_aliases": [
                    {
                        "reference_id": "figure_ref_1",
                        "reference_type": "figure_ref",
                        "paper_label": "Figure 7",
                        "question_alias_label": "Figure 1",
                    },
                    {
                        "reference_id": "table_ref_1",
                        "reference_type": "table_ref",
                        "paper_label": "Table 11",
                        "question_alias_label": "Table 1",
                    },
                ],
                "evidence_observation_questions": [
                    "What should be checked in Figure 1?",
                    "What should be checked in Table 1?",
                ],
                "final_claim_text": "Preferred claim",
            },
        )
        self.assertIn("neutral pattern", payload["question"])
        self.assertIn("target conclusion", payload["question"])
        self.assertNotIn("what feature of the materials should be established first", payload["question"])

    def test_fallback_question_payload_uses_evidence_groups_without_checklist_expansion(self) -> None:
        payload = _fallback_question_payload(
            ["figure_ref_1", "table_ref_1", "table_ref_2"],
            hint_profile={
                "reference_aliases": [
                    {
                        "reference_id": "figure_ref_1",
                        "reference_type": "figure_ref",
                        "paper_label": "Figure 7",
                        "question_alias_label": "Figure 1",
                    },
                    {
                        "reference_id": "table_ref_1",
                        "reference_type": "table_ref",
                        "paper_label": "Table 11",
                        "question_alias_label": "Table 1",
                    },
                    {
                        "reference_id": "table_ref_2",
                        "reference_type": "table_ref",
                        "paper_label": "Table 12",
                        "question_alias_label": "Table 2",
                    },
                ],
                "evidence_groups": [
                    {
                        "derived_node_id": "e2",
                        "source_reference_ids": ["figure_ref_1"],
                        "derived_statement": "Learning behavior differs across training curves.",
                        "observation_questions": [
                            "What observable pattern should be determined about relative learning behavior?"
                        ],
                    },
                    {
                        "derived_node_id": "e7",
                        "source_reference_ids": ["table_ref_1"],
                        "derived_statement": "Reward usability differs in score and zero-reward behavior.",
                        "observation_questions": [
                            "What observable pattern should be determined about reward usability?"
                        ],
                    },
                    {
                        "derived_node_id": "e8",
                        "source_reference_ids": ["table_ref_2"],
                        "derived_statement": "Intermittent dosing outperforms continuous dosing.",
                        "observation_questions": [
                            "What observable pattern should be determined about dosing schedule choice?"
                        ],
                    },
                ],
            },
        )
        question = payload["question"]
        self.assertIn("Figure 1", question)
        self.assertIn("Table 1", question)
        self.assertIn("Table 2", question)
        self.assertIn("overall answer", question)
        self.assertNotIn("relative learning behavior", question)
        self.assertNotIn("reward usability", question)
        self.assertNotIn("dosing schedule choice", question)

    def test_question_rubric_output_valid_enforces_high_score_consistency(self) -> None:
        payload = rubric_payload(
            normalized={key: QUESTION_RUBRIC_PASSING_SCORE / 100 for key in QUESTION_RUBRIC_DIMENSION_WEIGHTS},
            rewrite_recommended=True,
        )
        ok, reason = _question_rubric_output_valid(payload)
        self.assertFalse(ok)
        self.assertIn(f"overall_score >= {QUESTION_RUBRIC_PASSING_SCORE}", reason)

        payload = rubric_payload(rewrite_recommended=False)
        payload["overall_score"] = 12
        ok, reason = _question_rubric_output_valid(payload)
        self.assertTrue(ok, reason)

        ok, reason = _question_rubric_output_valid(rubric_payload(rewrite_recommended=False))
        self.assertTrue(ok, reason)

    def test_fallback_question_payload_uses_bridge_questions_when_available(self) -> None:
        payload = _fallback_question_payload(
            ["figure_ref_1", "table_ref_1"],
            hint_profile={
                "reference_aliases": [
                    {
                        "reference_id": "figure_ref_1",
                        "reference_type": "figure_ref",
                        "paper_label": "Figure 7",
                        "question_alias_label": "Figure 1",
                    },
                    {
                        "reference_id": "table_ref_1",
                        "reference_type": "table_ref",
                        "paper_label": "Table 11",
                        "question_alias_label": "Table 1",
                    },
                ],
                "bridge_questions": [
                    "what conclusion about the local mechanism is supported",
                ],
            },
        )

        question = payload["question"]
        self.assertIn("Figure 1", question)
        self.assertIn("Table 1", question)
        self.assertNotIn("Figure 7", question)
        self.assertNotIn("Table 11", question)
        self.assertIn("overall answer", question)
        self.assertIn("evidence-based question", question)

    def test_question_rubric_output_valid_accepts_compact_llm_rubric(self) -> None:
        ok, reason = _question_rubric_output_valid(rubric_payload())
        self.assertTrue(ok, reason)

    def test_question_rubric_output_valid_accepts_failed_issue_fixes(self) -> None:
        payload = rubric_payload(
            normalized={"stem_naturalness": 0.5},
            rewrite_recommended=True,
        )
        ok, reason = _question_rubric_output_valid(payload)
        self.assertTrue(ok, reason)
        self.assertEqual(payload["issues"][0]["dimension"], "stem_naturalness")

    def test_fallback_question_planner_covers_all_non_final_steps(self) -> None:
        gold = sample_gold_derivation()
        trajectory = gold.get("preferred_claim_trajectory")
        planner = _fallback_question_planner_payload(gold, sample_count=3)
        ok, reason = _question_planner_output_valid(planner, trajectory)
        self.assertTrue(ok, reason)
        self.assertEqual(
            [item["derived_node_id"] for item in planner["evidence_dialogues"]],
            ["evidence_a", "evidence_b"],
        )
        self.assertEqual(
            [item["derived_node_id"] for item in planner["transition_bridges"]],
            ["claim_mid"],
        )
        self.assertEqual(planner["preferred_claim_label"], "Preferred claim")
        self.assertEqual(planner["evidence_dialogues"][0]["sample_count"], 3)
        self.assertEqual(len(planner["evidence_dialogues"][0]["samples"]), 3)
        self.assertEqual(
            planner["evidence_dialogues"][0]["key_region"],
            [0.0, 0.0, 1.0, 1.0],
        )
        self.assertEqual(planner["transition_bridges"][0]["support_status"], "sufficient")
        self.assertEqual(planner["transition_bridges"][0]["missing_knowledge_units"], [])

    def test_default_response_requirements_caps_intermediate_conclusions_at_three(self) -> None:
        steps = [{"step": idx} for idx in range(1, 7)]
        requirements = _default_response_requirements(steps)
        self.assertEqual(requirements["min_intermediate_conclusions"], 1)

    def test_default_response_requirements_counts_only_intermediate_claim_steps(self) -> None:
        steps = [
            {"step": 1, "derived_node_type": "evidence"},
            {"step": 2, "derived_node_type": "claim"},
            {"step": 3, "derived_node_type": "evidence"},
            {"step": 4, "derived_node_type": "claim"},
            {"step": 5, "derived_node_type": "claim"},
        ]
        requirements = _default_response_requirements(steps)
        self.assertEqual(requirements["min_intermediate_conclusions"], 2)

    def test_evidence_dialogue_output_valid_requires_alignment(self) -> None:
        step = {
            "step": 1,
            "derived_node_id": "evidence_a",
            "source_reference_ids": ["figure_ref_1"],
        }
        ok, reason = _evidence_dialogue_output_valid(
            {
                "step": 1,
                "derived_node_id": "evidence_a",
                "key_region": [0.1, 0.2, 0.8, 0.6],
                "sample_count": 2,
                "samples": [
                    {
                        "sample_index": 1,
                        "observation_question": "Which method is higher, and by about how much?",
                    },
                    {
                        "sample_index": 2,
                        "observation_question": "How much earlier does one method reach the same level?",
                    },
                ],
            },
            step,
            2,
        )
        self.assertTrue(ok, reason)

        ok, reason = _evidence_dialogue_output_valid(
            {
                "step": 2,
                "derived_node_id": "evidence_a",
                "sample_count": 2,
                "samples": [],
            },
            step,
            2,
        )
        self.assertFalse(ok)
        self.assertIn("step", reason)

    def test_evidence_dialogue_output_rejects_duplicate_observation_questions(self) -> None:
        step = {
            "step": 1,
            "derived_node_id": "evidence_a",
            "source_reference_ids": ["figure_ref_1"],
        }
        ok, reason = _evidence_dialogue_output_valid(
            {
                "step": 1,
                "derived_node_id": "evidence_a",
                "key_region": [0.1, 0.2, 0.85, 0.55],
                "sample_count": 2,
                "samples": [
                    {
                        "sample_index": 1,
                        "observation_question": "Which curve is higher?",
                    },
                    {
                        "sample_index": 2,
                        "observation_question": "Which curve is higher?",
                    },
                ],
            },
            step,
            2,
        )
        self.assertFalse(ok)
        self.assertIn("distinct", reason)

    def test_evidence_dialogue_output_rejects_invalid_bbox(self) -> None:
        step = {
            "step": 1,
            "derived_node_id": "evidence_a",
            "source_reference_ids": ["figure_ref_1"],
        }
        ok, reason = _evidence_dialogue_output_valid(
            {
                "step": 1,
                "derived_node_id": "evidence_a",
                "key_region": [0.7, 0.2, 0.4, 0.6],
                "sample_count": 1,
                "samples": [
                    {
                        "sample_index": 1,
                        "observation_question": "Which curve is higher?",
                    }
                ],
            },
            step,
            1,
        )
        self.assertFalse(ok)
        self.assertIn("x_min < x_max", reason)

    def test_evidence_dialogue_output_rejects_malformed_key_region(self) -> None:
        step = {
            "step": 1,
            "derived_node_id": "evidence_a",
            "source_reference_ids": ["figure_ref_1"],
        }
        cases = [
            (
                "non-list key_region",
                "bad",
                "key_region must be a list of 4 numbers",
            ),
            (
                "empty key_region",
                [],
                "key_region must be a list of 4 numbers",
            ),
            (
                "non-4 bbox",
                [0.1, 0.2, 0.6],
                "key_region must be a list of 4 numbers",
            ),
            (
                "out-of-range bbox",
                [0.1, 0.2, 1.2, 0.6],
                "between 0 and 1",
            ),
            (
                "invalid y ordering",
                [0.1, 0.7, 0.6, 0.4],
                "x_min < x_max and y_min < y_max",
            ),
        ]
        for case_name, key_region, expected_reason in cases:
            with self.subTest(case=case_name):
                ok, reason = _evidence_dialogue_output_valid(
                    {
                        "step": 1,
                        "derived_node_id": "evidence_a",
                        "key_region": key_region,
                        "sample_count": 1,
                        "samples": [
                            {
                                "sample_index": 1,
                                "observation_question": "Which curve is higher?",
                            }
                        ],
                    },
                    step,
                    1,
                )
                self.assertFalse(ok)
                self.assertIn(expected_reason, reason)

    def test_question_planner_output_valid_requires_key_region(self) -> None:
        gold = sample_gold_derivation()
        trajectory = gold.get("preferred_claim_trajectory")
        planner = _fallback_question_planner_payload(gold, sample_count=1)
        del planner["evidence_dialogues"][0]["key_region"]

        ok, reason = _question_planner_output_valid(planner, trajectory)

        self.assertFalse(ok)
        self.assertIn("key_region", reason)

    def test_evidence_dialogue_output_rejects_non_atomic_reference_alignment(self) -> None:
        step = {
            "step": 1,
            "derived_node_id": "evidence_a",
            "source_reference_ids": ["figure_ref_1", "table_ref_1"],
        }
        ok, reason = _evidence_dialogue_output_valid(
            {
                "step": 1,
                "derived_node_id": "evidence_a",
                "key_region": [0.1, 0.2, 0.45, 0.6],
                "sample_count": 1,
                "samples": [
                    {
                        "sample_index": 1,
                        "observation_question": "Which local pattern should be checked first?",
                    },
                ],
            },
            step,
            1,
        )
        self.assertFalse(ok)
        self.assertIn("exactly one source_reference_id", reason)

    def test_transition_question_output_valid_requires_alignment(self) -> None:
        step = {
            "step": 2,
            "derived_node_id": "claim_mid",
            "source_node_ids": ["evidence_b"],
        }
        ok, reason = _transition_question_output_valid(
            {
                "step": 2,
                "derived_node_id": "claim_mid",
                "bridge_question": "Given those observations, what conclusion is supported?",
                "support_status": "sufficient",
                "support_gap_rationale": "The observation is treated as enough for the bridge.",
                "missing_knowledge_units": [],
                "covered_basis_ids": ["basis_common"],
            },
            step,
            supporting_observation_dialogues=[
                {
                    "derived_node_id": "evidence_b",
                    "source_basis_ids": ["basis_common"],
                }
            ],
        )
        self.assertTrue(ok, reason)

        ok, reason = _transition_question_output_valid(
            {
                "step": 2,
                "derived_node_id": "wrong_claim",
                "bridge_question": "",
                "support_status": "sufficient",
                "support_gap_rationale": "",
                "missing_knowledge_units": [],
                "covered_basis_ids": [],
            },
            step,
        )
        self.assertFalse(ok)
        self.assertIn("derived_node_id", reason)

    def test_transition_question_output_valid_requires_missing_units_when_insufficient(self) -> None:
        step = {
            "step": 2,
            "derived_node_id": "claim_mid",
            "source_node_ids": ["evidence_b"],
        }
        ok, reason = _transition_question_output_valid(
            {
                "step": 2,
                "derived_node_id": "claim_mid",
                "bridge_question": "Given those observations, what conclusion is supported?",
                "support_status": "insufficient",
                "support_gap_rationale": "The jump from observation to claim still needs an extra premise.",
                "missing_knowledge_units": [],
                "covered_basis_ids": [],
            },
            step,
        )
        self.assertFalse(ok)
        self.assertIn("missing_knowledge_units", reason)

    def test_transition_question_output_valid_rejects_unknown_covered_basis(self) -> None:
        step = {
            "step": 2,
            "derived_node_id": "claim_mid",
            "source_node_ids": ["evidence_b"],
        }
        ok, reason = _transition_question_output_valid(
            {
                "step": 2,
                "derived_node_id": "claim_mid",
                "bridge_question": "Given those observations, what conclusion is supported?",
                "support_status": "sufficient",
                "support_gap_rationale": "The observation is treated as enough for the bridge.",
                "missing_knowledge_units": [],
                "covered_basis_ids": ["basis_missing"],
            },
            step,
            supporting_observation_dialogues=[
                {
                    "derived_node_id": "evidence_b",
                    "source_basis_ids": ["basis_common"],
                }
            ],
        )
        self.assertFalse(ok)
        self.assertIn("covered_basis_ids", reason)

    def test_standard_output_valid_requires_canonical_alignment(self) -> None:
        gold = sample_gold_derivation()
        trajectory = gold["preferred_claim_trajectory"]
        plan = build_preferred_claim_execution_plan(trajectory)
        self.assertIsNotNone(trajectory)
        self.assertIsNotNone(plan)
        valid_payload = {
            "preferred_claim_id": "claim_pref",
            "answer": "Preferred claim",
            "reasoning_outline": "Step by step to the preferred claim.",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
            "required_intermediate_node_ids": ["claim_mid"],
            "dependency_pairs": [
                {"from_node_id": "evidence_a", "to_node_id": "claim_mid"},
                {"from_node_id": "claim_mid", "to_node_id": "claim_pref"},
                {"from_node_id": "evidence_b", "to_node_id": "claim_pref"},
            ],
            "trajectory_steps": [
                {**step, "summary": f"derive {step['derived_node_id']}"}
                for step in plan["steps"]
            ],
        }
        ok, reason = _standard_output_valid(
            valid_payload,
            ["figure_ref_1", "table_ref_1"],
            trajectory,
            plan,
        )
        self.assertTrue(ok, reason)

        broken_payload = {
            **valid_payload,
            "trajectory_steps": [
                {
                    **valid_payload["trajectory_steps"][0],
                    "derived_node_id": "claim_pref",
                },
                *valid_payload["trajectory_steps"][1:],
            ],
        }
        ok, reason = _standard_output_valid(
            broken_payload,
            ["figure_ref_1", "table_ref_1"],
            trajectory,
            plan,
        )
        self.assertFalse(ok)
        self.assertIn("derived_node_id", reason)


if __name__ == "__main__":
    unittest.main()
