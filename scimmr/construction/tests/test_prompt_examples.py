from __future__ import annotations

import json
import unittest

from scimmr.construction.core.graph.prompts import (
    ARGUMENT_KG_SYSTEM,
    ARGUMENT_REPAIR_SYSTEM,
    REFERENCE_LINK_BATCH_SYSTEM,
    REFERENCE_LINK_VISUAL_REVIEW_SYSTEM,
    build_argument_user_prompt,
    build_argument_repair_user_prompt,
    build_reference_link_batch_user_prompt,
    build_reference_link_visual_review_prompt,
)
from scimmr.construction.core.qa.prompts import (
    _EVIDENCE_DIALOGUE_SYSTEM,
    _QUESTION_RUBRIC_SYSTEM,
    _QUESTION_REWRITE_SYSTEM,
    _QUESTION_PLANNER_SYSTEM,
    _QUESTION_SYSTEM,
    _STANDARD_TRAJECTORY_SYSTEM,
    _TRANSITION_BRIDGE_SYSTEM,
    build_evidence_dialogue_prompt,
    build_question_planner_prompt,
    build_question_prompt_from_planner,
    build_question_rewrite_prompt,
    build_question_rubric_prompt,
    build_standard_trajectory_prompt,
    build_transition_bridge_prompt,
)
from scimmr.construction.core.graph.minimality import MINIMALITY_AUDIT_SYSTEM
from scimmr.construction.prompts.registry import get_graph_prompt_bundle, get_qa_prompt_bundle


class PromptExamplesTests(unittest.TestCase):
    def test_rewrite_prompt_uses_most_recent_failed_candidate_only(self) -> None:
        doc = {
            "article_id": "demo",
            "article_summary": "demo summary",
            "nodes": [
                {
                    "id": "figure_ref_1",
                    "type": "figure_ref",
                    "caption_text": "Figure 7. Training curves for the compared methods.",
                    "attributes": {"citation": "Figure 7"},
                    "introduction": "Training curves for the compared methods.",
                },
            ],
        }
        gold = {
            "focal_claim_id": "claim_main",
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {
                        "step": 1,
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation A",
                        "source_node_ids": ["figure_ref_1"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                    }
                ],
            },
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation A",
                        "source_node_ids": ["figure_ref_1"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [],
                        "requires_all_inputs": True,
                    }
                ],
            },
            "claims_detail": [
                {"claim_id": "claim_main", "label": "Main claim", "supporters": ["evidence_a"]},
            ],
            "by_reference": [],
        }
        planner_payload = {
            "preferred_claim_id": "claim_main",
            "preferred_claim_label": "Main claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "sample_count": 1,
                    "samples": [
                        {
                            "sample_index": 1,
                            "observation_question": "Which local change is most important to verify first?",
                        }
                    ],
                }
            ],
            "transition_bridges": [],
        }
        question_payload = {
            "question": "Across Figure 1, what explanation is best supported?",
            "involved_reference_ids": ["figure_ref_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rubric_payload = {
            "dimensions": {},
            "overall_score": 10,
            "rewrite_recommended": True,
            "summary": "Needs rewrite.",
            "issues": [
                {
                    "dimension": "stem_naturalness",
                    "severity": "medium",
                    "reason": "The question sounds like an exam prompt.",
                    "fix": "Rewrite as a natural research question.",
                }
            ],
        }

        rewrite_prompt = build_question_rewrite_prompt(
            doc,
            gold,
            ["figure_ref_1"],
            planner_payload,
            question_payload,
            rubric_payload,
            rewrite_attempts=[
                {
                    "accepted": False,
                    "accept_reason": "score_regressed",
                    "candidate_question_payload": {"question": "Failed candidate."},
                    "candidate_question_llm_rubric": {"overall_score": 72},
                },
                {
                    "accepted": True,
                    "accept_reason": "score_improved",
                    "candidate_question_payload": {"question": "Accepted candidate."},
                    "candidate_question_llm_rubric": {"overall_score": 88},
                },
            ],
            discipline="computer",
        )

        payload = json.loads(rewrite_prompt.split("\n\n", 1)[1])
        self.assertEqual(payload["recent_failed_candidate"]["question"], "Failed candidate.")
        self.assertEqual(payload["recent_failed_candidate"]["accept_reason"], "score_regressed")
        self.assertEqual(payload["recent_failed_candidate"]["score"], 72)

    def test_rewrite_prompt_omits_recent_failed_candidate_when_all_attempts_accepted(self) -> None:
        doc = {
            "article_id": "demo",
            "article_summary": "demo summary",
            "nodes": [
                {
                    "id": "figure_ref_1",
                    "type": "figure_ref",
                    "caption_text": "Figure 7. Training curves for the compared methods.",
                    "attributes": {"citation": "Figure 7"},
                    "introduction": "Training curves for the compared methods.",
                },
            ],
        }
        gold = {
            "focal_claim_id": "claim_main",
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {
                        "step": 1,
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation A",
                        "source_node_ids": ["figure_ref_1"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                    }
                ],
            },
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation A",
                        "source_node_ids": ["figure_ref_1"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [],
                        "requires_all_inputs": True,
                    }
                ],
            },
            "claims_detail": [
                {"claim_id": "claim_main", "label": "Main claim", "supporters": ["evidence_a"]},
            ],
            "by_reference": [],
        }
        planner_payload = {
            "preferred_claim_id": "claim_main",
            "preferred_claim_label": "Main claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "sample_count": 1,
                    "samples": [
                        {
                            "sample_index": 1,
                            "observation_question": "Which local change is most important to verify first?",
                        }
                    ],
                }
            ],
            "transition_bridges": [],
        }
        question_payload = {
            "question": "Across Figure 1, what explanation is best supported?",
            "involved_reference_ids": ["figure_ref_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rubric_payload = {
            "dimensions": {},
            "overall_score": 10,
            "rewrite_recommended": True,
            "summary": "Needs rewrite.",
            "issues": [
                {
                    "dimension": "stem_naturalness",
                    "severity": "medium",
                    "reason": "The question sounds like an exam prompt.",
                    "fix": "Rewrite as a natural research question.",
                }
            ],
        }

        rewrite_prompt = build_question_rewrite_prompt(
            doc,
            gold,
            ["figure_ref_1"],
            planner_payload,
            question_payload,
            rubric_payload,
            rewrite_attempts=[
                {
                    "accepted": True,
                    "accept_reason": "score_improved",
                    "candidate_question_payload": {"question": "Accepted candidate."},
                    "candidate_question_llm_rubric": {"overall_score": 88},
                }
            ],
            discipline="biology",
        )

        payload = json.loads(rewrite_prompt.split("\n\n", 1)[1])
        self.assertIsNone(payload["recent_failed_candidate"])

    def test_argument_graph_prompts_include_examples(self) -> None:
        self.assertIn("## Mini examples", ARGUMENT_KG_SYSTEM)
        self.assertIn("Bad pattern examples:", ARGUMENT_KG_SYSTEM)

        user_prompt = build_argument_user_prompt(
            article_id="demo",
            body_text="Demo body.",
            reference_inventory_lines="[0] figure | fig2_b.png | Demo caption",
            discipline="biology",
        )
        self.assertIn("Mini JSON example (illustrative only", user_prompt)
        self.assertIn('"source":"evidence_signal","target":"graph_ref_1","type":"proven_by"', user_prompt)
        self.assertIn("Supplementary candidate list", user_prompt)
        self.assertNotIn('"article_summary"', user_prompt)
        self.assertNotIn('"confidence"', user_prompt)

    def test_argument_repair_prompts_include_examples(self) -> None:
        self.assertIn("Repair example:", ARGUMENT_REPAIR_SYSTEM)
        self.assertIn("Bad repair:", ARGUMENT_REPAIR_SYSTEM)

        repair_prompt = build_argument_repair_user_prompt(
            article_id="demo",
            body_text="Demo body.",
            nodes=[{"id": "claim_main", "type": "claim", "label": "Main claim"}],
            edges=[{"source": "claim_main", "target": "fig2b", "type": "supported_by"}],
            invalid_edges=[{"index": 0, "source": "claim_main", "target": "fig2b", "type": "supported_by"}],
            discipline="biology",
        )
        self.assertIn("Illustrative repair output example:", repair_prompt)
        self.assertIn('"invalid_edge_indices_to_remove": [0]', repair_prompt)

    def test_reference_link_prompts_cover_batch_and_visual_review(self) -> None:
        self.assertIn("batch-link graph-side figure/table references", REFERENCE_LINK_BATCH_SYSTEM)
        self.assertIn("visually disambiguate one graph-side figure/table reference", REFERENCE_LINK_VISUAL_REVIEW_SYSTEM)

        batch_prompt = build_reference_link_batch_user_prompt(
            graph_refs=[
                {
                    "graph_ref_id": "graph_ref_1",
                    "graph_ref_type": "figure_ref",
                    "graph_ref_label": "Benchmark comparison figure",
                    "graph_ref_citation": "Fig. 2",
                    "evidence_labels": ["Observation A"],
                    "claim_labels": ["Claim A"],
                }
            ],
            candidate_rows=[
                {
                    "candidate_id": "cand_002",
                    "ref_type": "figure_ref",
                    "doc_order": 2,
                    "citation_hint": "Figure 2",
                    "caption_text": "Figure 2. Benchmark comparison.",
                }
            ],
            discipline="biology",
        )
        self.assertIn('"graph_refs"', batch_prompt)
        self.assertIn('"citation_hint": "Figure 2"', batch_prompt)

        review_prompt = build_reference_link_visual_review_prompt(
            graph_ref={
                "graph_ref_id": "graph_ref_1",
                "graph_ref_type": "figure_ref",
                "graph_ref_label": "Benchmark comparison figure",
                "graph_ref_citation": "Fig. 2",
                "evidence_labels": ["Observation A"],
                "claim_labels": ["Claim A"],
            },
            candidate_rows=[
                {
                    "candidate_id": "cand_002",
                    "ref_type": "figure_ref",
                    "doc_order": 2,
                    "citation_hint": "Figure 2",
                    "caption_text": "Figure 2. Benchmark comparison.",
                }
            ],
            discipline="biology",
        )
        self.assertIn('"review_candidates"', review_prompt)

    def test_multihop_qa_prompts_include_examples(self) -> None:
        self.assertIn("Good example:", _QUESTION_PLANNER_SYSTEM)
        self.assertIn("Bad examples:", _QUESTION_PLANNER_SYSTEM)
        self.assertIn("Good example:", _TRANSITION_BRIDGE_SYSTEM)
        self.assertIn("Bad examples:", _TRANSITION_BRIDGE_SYSTEM)
        self.assertIn("Good example:", _EVIDENCE_DIALOGUE_SYSTEM)
        self.assertIn("Good question examples:", _QUESTION_SYSTEM)
        self.assertIn("Bad question examples:", _QUESTION_SYSTEM)
        self.assertIn("Which feature of the post-vaccination B-cell shift in Figure 1 still has to hold in Figure 2", _QUESTION_SYSTEM)
        self.assertIn("When IFN-α2a is added to Panobinostat, what changes first in the phenotype of the HIV-1-reactivating J1.1 cells in Figure 1?", _QUESTION_SYSTEM)
        self.assertIn("How fully is the claim that vaccination elicits a weaker B-cell response", _QUESTION_SYSTEM)
        self.assertIn("Reason:", _QUESTION_SYSTEM)
        self.assertIn("Reason:", _TRANSITION_BRIDGE_SYSTEM)
        self.assertIn('"response_requirements"', _QUESTION_SYSTEM)
        self.assertIn("material-by-material checklist", _QUESTION_SYSTEM)
        self.assertIn("Do not use proof-task phrasing, exam-essay phrasing, or meta-reasoning protocol language.", _QUESTION_SYSTEM)
        self.assertIn("The stem may be one sentence or multiple sentences", _QUESTION_SYSTEM)
        self.assertIn("do not force everything into one sentence", _QUESTION_SYSTEM)
        self.assertIn("split it into multiple sentences", _QUESTION_REWRITE_SYSTEM)
        self.assertIn("Scoring heuristics inspired by the biology judging guide", _QUESTION_RUBRIC_SYSTEM)
        self.assertIn("broad figure/table anchors or a clear collective reference to the provided materials can still score perfectly", _QUESTION_RUBRIC_SYSTEM)
        self.assertNotIn("involved_figure_ids", _QUESTION_SYSTEM)
        self.assertIn('"trajectory_steps": [', _STANDARD_TRAJECTORY_SYSTEM)
        self.assertIn('"required_intermediate_node_ids"', _STANDARD_TRAJECTORY_SYSTEM)
        self.assertIn("Bad examples:", _STANDARD_TRAJECTORY_SYSTEM)

        doc = {
            "article_id": "demo",
            "article_summary": "demo summary",
            "nodes": [
                {
                    "id": "figure_ref_1",
                    "type": "figure_ref",
                    "caption_text": "Figure 7. Training curves for the compared methods.",
                    "attributes": {"citation": "Figure 7"},
                    "introduction": "Training curves for the compared methods. Methods are evaluated on the same benchmark under the same metric.",
                },
            ],
        }
        gold = {
            "focal_claim_id": "claim_main",
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {
                        "step": 1,
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation A",
                        "source_node_ids": ["figure_ref_1"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                    },
                    {
                        "step": 2,
                        "derived_node_id": "claim_main",
                        "derived_node_type": "claim",
                        "derived_statement": "Main claim",
                        "source_node_ids": ["evidence_a"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                    },
                ],
            },
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation A",
                        "source_node_ids": ["figure_ref_1"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [],
                        "requires_all_inputs": True,
                    },
                    {
                        "step": 2,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_main",
                        "derived_node_type": "claim",
                        "derived_statement": "Main claim",
                        "source_node_ids": ["evidence_a"],
                        "source_reference_ids": ["figure_ref_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [1],
                        "requires_all_inputs": True,
                    },
                ],
            },
            "claims_detail": [
                {"claim_id": "claim_main", "label": "Main claim", "supporters": ["evidence_a"]},
            ],
            "by_reference": [],
        }
        planner_payload = {
            "preferred_claim_id": "claim_main",
            "preferred_claim_label": "Main claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "sample_count": 2,
                    "samples": [
                        {
                            "sample_index": 1,
                            "observation_question": "Which local change is most important to verify first?",
                        },
                        {
                            "sample_index": 2,
                            "observation_question": "What should be compared most carefully in the relevant material?",
                        },
                    ],
                }
            ],
            "transition_bridges": [
                {
                    "step": 2,
                    "derived_node_id": "claim_mid",
                    "bridge_question": "Given those observations, what conclusion is supported?",
                    "support_status": "insufficient",
                    "support_gap_rationale": "The observations still need one extra premise.",
                    "missing_knowledge_units": ["A change in the measured pattern can be interpreted as evidence for the intermediate mechanism."],
                    "covered_basis_ids": [],
                }
            ],
        }
        planner_prompt = build_question_planner_prompt(doc, gold, ["figure_ref_1"], discipline="biology")
        evidence_prompt = build_evidence_dialogue_prompt(
            doc,
            gold,
            gold["preferred_claim_execution_plan"]["steps"][0],
            sample_count=2,
            reference_aliases=[
                {
                    "reference_id": "figure_ref_1",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 7",
                    "question_alias_label": "Figure 1",
                }
            ],
            discipline="biology",
        )
        transition_prompt = build_transition_bridge_prompt(
            doc,
            gold,
            {
                "step": 1,
                "derived_node_id": "claim_mid",
                "derived_statement": "Intermediate claim",
                "source_node_ids": ["evidence_a"],
            },
            reference_aliases=[
                {
                    "reference_id": "figure_ref_1",
                    "reference_type": "figure_ref",
                    "paper_label": "Figure 7",
                    "question_alias_label": "Figure 1",
                }
            ],
            discipline="biology",
        )
        question_prompt = build_question_prompt_from_planner(
            doc,
            gold,
            ["figure_ref_1"],
            planner_payload,
            discipline="biology",
        )
        standard_prompt = build_standard_trajectory_prompt(
            doc,
            gold,
            ["figure_ref_1"],
            {
                "question": "Across the relevant materials, what overall conclusion is best supported?",
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            discipline="biology",
        )
        self.assertIn("Style reference", planner_prompt)
        self.assertIn("batched set of observation questions", evidence_prompt)
        self.assertIn("generate one bridge question", transition_prompt)
        self.assertIn("Style reference", question_prompt)
        self.assertIn("Style reference", standard_prompt)
        self.assertIn("preferred_claim_execution_plan", planner_prompt)
        self.assertIn('"question_alias_label": "Figure 1"', planner_prompt)
        self.assertNotIn("reference_contexts_for_this_task", planner_prompt)
        self.assertIn("sampling_instruction", evidence_prompt)
        self.assertIn("task_family", evidence_prompt)
        self.assertIn('"current_reference_aliases"', evidence_prompt)
        self.assertNotIn("current_reference_contexts", evidence_prompt)
        self.assertNotIn("Training curves for the compared methods.", evidence_prompt)
        self.assertNotIn("same benchmark under the same metric", evidence_prompt)
        self.assertIn('"question_alias_label": "Figure 1"', evidence_prompt)
        self.assertNotIn("preferred_claim_label", evidence_prompt)
        self.assertIn("supporting_inputs", transition_prompt)
        self.assertIn("supporting_observation_dialogues", transition_prompt)
        self.assertIn("available_basis_contexts", transition_prompt)
        self.assertIn('"question_reference_aliases"', transition_prompt)
        self.assertIn("Output only one bridge question.", transition_prompt)
        self.assertIn("missing bridge knowledge", transition_prompt)
        self.assertIn("output_contract", question_prompt)
        self.assertIn('"question_alias_label": "Figure 1"', question_prompt)
        self.assertNotIn("reference_contexts_for_this_task", question_prompt)
        self.assertIn("selected_anchors", question_prompt)
        self.assertIn("observation_focuses", question_prompt)
        self.assertIn("bridge_questions", question_prompt)
        self.assertIn("final_claim_text", question_prompt)
        self.assertIn('"final_claim_text": "Main claim"', question_prompt)
        self.assertIn('"bridge_mode": "bridge_required"', question_prompt)
        self.assertNotIn("hidden_answer_target", question_prompt)
        self.assertNotIn("target_type", question_prompt)
        self.assertNotIn("final_synthesis_target", question_prompt)
        self.assertNotIn("evidence_statement_summary", question_prompt)
        self.assertNotIn("bridge_claim_summary", question_prompt)
        self.assertNotIn("support_status", question_prompt)
        self.assertNotIn("observation_questions", question_prompt)
        self.assertIn("observation_focus", question_prompt)
        self.assertIn("bridge_question", question_prompt)
        self.assertNotIn("question_family", question_prompt)
        self.assertNotIn("observation_families", question_prompt)
        self.assertNotIn("reasoning_chains", question_prompt)
        self.assertNotIn("protected_claim_statements", question_prompt)
        self.assertNotIn("observation_focus_summary", question_prompt)
        self.assertNotIn("Figure 7", planner_prompt)
        self.assertNotIn("Figure 7", evidence_prompt)
        self.assertNotIn("Figure 7", transition_prompt)
        self.assertNotIn("Figure 7", question_prompt)
        self.assertNotIn("Figure 7", standard_prompt)
        self.assertIn('"paper_label": "Figure 1"', planner_prompt)
        self.assertIn('"paper_label": "Figure 1"', standard_prompt)
        self.assertNotIn("Observation A", question_prompt)
        self.assertIn("Which local change is most important to verify first?", question_prompt)
        self.assertIn("What should be compared most carefully in the relevant material?", question_prompt)
        self.assertIn("expected_rubric", standard_prompt)
        self.assertIn('"question_alias_label": "Figure 1"', standard_prompt)
        self.assertNotIn("forbidden_terms", question_prompt)
        self.assertIn("Do not use proof-task phrasing, exam-essay phrasing, or meta-reasoning protocol language.", _QUESTION_SYSTEM)
        self.assertIn("Use final_claim_text as the guarded target conclusion", _QUESTION_SYSTEM)
        self.assertIn("relevant figures/tables", _QUESTION_SYSTEM)
        self.assertIn("provided materials", _QUESTION_SYSTEM)
        self.assertIn("collective reference to the provided materials is acceptable", _QUESTION_SYSTEM)
        self.assertIn("do not default to fixed anchor-led openers", _QUESTION_SYSTEM)
        self.assertIn("anchor_coverage", _QUESTION_RUBRIC_SYSTEM)
        self.assertIn("overall_score` must be a 0-100", _QUESTION_RUBRIC_SYSTEM)
        self.assertIn("Mild orienting phrases are acceptable", _QUESTION_RUBRIC_SYSTEM)
        self.assertIn("peer discussion question", question_prompt)
        self.assertIn("not an exam or QA instruction", question_prompt)
        self.assertIn("How fully is the claim that", _QUESTION_SYSTEM)
        self.assertIn("it narrows the answer space too early", _QUESTION_SYSTEM)
        self.assertIn("hidden answer target", _QUESTION_RUBRIC_SYSTEM)
        self.assertIn("peer's real research question", _QUESTION_RUBRIC_SYSTEM)
        computer_question_system = get_qa_prompt_bundle("computer")["_QUESTION_SYSTEM"]
        self.assertIn("Before a token-level interpretation of the visible benchmark pattern is justified", computer_question_system)
        self.assertIn("stronger reinforcement-learning variant actually changes mathematical reasoning behavior", computer_question_system)
        self.assertIn("sequence-level objective shaping", computer_question_system)
        self.assertIn("benchmark performance and throughput", computer_question_system)
        self.assertIn("staged OCR training ablation", computer_question_system)
        self.assertIn("same capability tradeoff", computer_question_system)
        self.assertIn("Do not use proof-task phrasing, exam-essay phrasing, or meta-reasoning protocol language.", computer_question_system)
        self.assertNotIn("do not merge multiple selected references into one broader anchor phrase", _QUESTION_SYSTEM)
        self.assertNotIn("least specific wording that still lets the respondent find the right material", _QUESTION_SYSTEM)
        self.assertNotIn("minimal sufficient localization", _QUESTION_RUBRIC_SYSTEM)
        self.assertIn("natural biology research question", question_prompt)
        self.assertIn("requested_sample_count", evidence_prompt)
        self.assertIn("diversity_contract", evidence_prompt)

        rewrite_prompt = build_question_rewrite_prompt(
            doc,
            gold,
            ["figure_ref_1"],
            planner_payload,
            {
                "question": "Across Figure 1, what answer is best supported?",
                "involved_reference_ids": ["figure_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            {
                "dimensions": {},
                "overall_score": 10,
                "rewrite_recommended": True,
                "summary": "Needs rewrite.",
            },
            discipline="biology",
        )
        rubric_prompt = build_question_rubric_prompt(
            doc,
            gold,
            ["figure_ref_1"],
            planner_payload,
            {
                "question": "Across Figure 1, what answer is best supported?",
                "involved_reference_ids": ["figure_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            discipline="biology",
        )
        for prompt in (rewrite_prompt, rubric_prompt):
            self.assertIn('"bridge_mode": "bridge_required"', prompt)
            self.assertNotIn("final_synthesis_target", prompt)
            self.assertNotIn("evidence_statement_summary", prompt)
            self.assertNotIn("bridge_claim_summary", prompt)
            self.assertNotIn("support_status", prompt)
        self.assertIn("current_question", rewrite_prompt)
        self.assertIn("failure_feedback", rewrite_prompt)
        self.assertIn("hard_check_findings", rewrite_prompt)
        self.assertNotIn("question_llm_rubric", rewrite_prompt)
        self.assertNotIn("rewrite_attempt_history", rewrite_prompt)
        self.assertNotIn("hidden_answer_target", rewrite_prompt)
        self.assertIn("hidden_answer_target", rubric_prompt)
        self.assertIn("hard_check_failed_ids", rubric_prompt)
        self.assertIn("hard_check_has_high_risk", rubric_prompt)
        self.assertIn("observation_focuses", rubric_prompt)
        self.assertIn("bridge_questions", rubric_prompt)
        self.assertNotIn("question_payload", rubric_prompt)
        self.assertNotIn("question_reference_aliases", rubric_prompt)
        self.assertNotIn("reference_ids_for_this_task", rubric_prompt)
        self.assertNotIn("target_type", rubric_prompt)
        self.assertNotIn("evidence_units", rubric_prompt)
        self.assertNotIn("bridge_units", rubric_prompt)

    def test_computer_prompt_profile_uses_computer_specific_examples_and_guidance(self) -> None:
        doc = {
            "article_id": "demo",
            "article_summary": "demo summary",
            "nodes": [
                {
                    "id": "figure_ref_1",
                    "type": "figure_ref",
                    "caption_text": "Figure 7. Training curves for the compared methods.",
                    "attributes": {"citation": "Figure 7"},
                    "introduction": "Figure 7 compares stale-context behavior for the proposed model and the baseline.",
                },
                {
                    "id": "table_ref_1",
                    "type": "table_ref",
                    "caption_text": "Table 11. Benchmark summary table for the evaluated variants.",
                    "attributes": {"citation": "Table 11"},
                    "introduction": "Table 11 summarizes retrieval-side diagnostics and benchmark outcomes.",
                },
            ],
        }
        gold = {
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {"step": 1, "derived_node_id": "evidence_a", "derived_node_type": "evidence", "derived_statement": "Observation A", "source_node_ids": ["figure_ref_1"], "source_reference_ids": ["figure_ref_1"], "source_basis_ids": []},
                    {"step": 2, "derived_node_id": "claim_main", "derived_node_type": "claim", "derived_statement": "Main claim", "source_node_ids": ["evidence_a"], "source_reference_ids": ["table_ref_1"], "source_basis_ids": []},
                ],
            },
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [
                    {"step": 1, "step_kind": "observation", "derived_node_id": "evidence_a", "derived_node_type": "evidence", "derived_statement": "Observation A", "source_node_ids": ["figure_ref_1"], "source_reference_ids": ["figure_ref_1"], "source_basis_ids": [], "dependency_step_ids": [], "requires_all_inputs": True},
                    {"step": 2, "step_kind": "final_claim", "derived_node_id": "claim_main", "derived_node_type": "claim", "derived_statement": "Main claim", "source_node_ids": ["evidence_a"], "source_reference_ids": ["table_ref_1"], "source_basis_ids": [], "dependency_step_ids": [1], "requires_all_inputs": True},
                ],
            },
        }
        planner_payload = {
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "samples": [{"observation_question": "Which local comparison should be checked first?"}],
                }
            ],
            "transition_bridges": [],
        }
        question_prompt = build_question_prompt_from_planner(
            doc,
            gold,
            ["figure_ref_1", "table_ref_1"],
            planner_payload,
            discipline="computer",
        )
        rewrite_prompt = build_question_rewrite_prompt(
            doc,
            gold,
            ["figure_ref_1", "table_ref_1"],
            planner_payload,
            {
                "question": "Across Figure 1 and Table 1, what answer is best supported?",
                "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            {
                "dimensions": {},
                "overall_score": 10,
                "rewrite_recommended": True,
                "summary": "Needs rewrite.",
            },
            discipline="computer",
        )
        rubric_prompt = build_question_rubric_prompt(
            doc,
            gold,
            ["figure_ref_1", "table_ref_1"],
            planner_payload,
            {
                "question": "Across Figure 1 and Table 1, what answer is best supported?",
                "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                "response_requirements": {
                    "min_intermediate_conclusions": 1,
                    "require_evidence_attribution": True,
                    "require_dependency_explanation": True,
                    "forbid_direct_final_only": True,
                },
            },
            discipline="computer",
        )

        self.assertIn("natural computer research question", question_prompt)
        self.assertIn("avoid sounding like an exam or benchmark prompt", question_prompt)
        self.assertIn("metrics, datasets, or ablations", question_prompt)
        self.assertIn("computer research question", rewrite_prompt)
        self.assertIn("current_question", rewrite_prompt)
        self.assertIn("hard_check_failed_ids", rubric_prompt)
        self.assertIn("hard_check_has_high_risk", rubric_prompt)
        self.assertIn("bridge_mode", rubric_prompt)
        self.assertIn("hidden_answer_target", rubric_prompt)
        self.assertIn("observation_focuses", rubric_prompt)
        self.assertIn("bridge_questions", rubric_prompt)
        self.assertNotIn("question_payload", rubric_prompt)
        self.assertNotIn("evidence_units", rubric_prompt)
        self.assertNotIn("bridge_units", rubric_prompt)
        computer_bundle = get_qa_prompt_bundle("computer")
        self.assertIn("directly readable technical evidence", computer_bundle["_QUESTION_PLANNER_SYSTEM"])
        self.assertIn("training-curve gap", computer_bundle["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertIn("benchmark-row shift", computer_bundle["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertIn("stale-context evaluation", computer_bundle["_STANDARD_TRAJECTORY_SYSTEM"])
        self.assertIn("sequence-level objective shaping", computer_bundle["_QUESTION_SYSTEM"])
        self.assertIn("benchmark performance and throughput", computer_bundle["_QUESTION_SYSTEM"])
        self.assertIn("staged OCR training ablation", computer_bundle["_QUESTION_SYSTEM"])
        self.assertNotIn("concentration shift", computer_bundle["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertNotIn("The intervention improves", computer_bundle["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertNotIn("cell survival", computer_bundle["_STANDARD_TRAJECTORY_SYSTEM"])
        self.assertNotIn("Pathway Y", computer_bundle["_STANDARD_TRAJECTORY_SYSTEM"])

    def test_physics_and_chemistry_prompt_profiles_use_discipline_specific_guidance(self) -> None:
        physics_bundle = get_qa_prompt_bundle("physics")
        chemistry_bundle = get_qa_prompt_bundle("chemistry")
        physics_graph_bundle = get_graph_prompt_bundle("physics")
        chemistry_graph_bundle = get_graph_prompt_bundle("chemistry")

        self.assertIn("natural physics research question", physics_bundle["build_question_prompt_from_planner"](
            {"article_id": "demo", "article_summary": "", "nodes": []},
            {"preferred_claim_trajectory": {"preferred_claim_id": "c", "preferred_claim_label": "Main claim", "steps": []}},
            [],
            {"evidence_dialogues": [], "transition_bridges": []},
        ))
        self.assertIn("natural chemistry research question", chemistry_bundle["build_question_prompt_from_planner"](
            {"article_id": "demo", "article_summary": "", "nodes": []},
            {"preferred_claim_trajectory": {"preferred_claim_id": "c", "preferred_claim_label": "Main claim", "steps": []}},
            [],
            {"evidence_dialogues": [], "transition_bridges": []},
        ))
        self.assertIn("field-dependent spectral shift", physics_bundle["_QUESTION_SYSTEM"])
        self.assertIn("yield or selectivity", chemistry_bundle["_QUESTION_SYSTEM"])
        self.assertNotIn("staged OCR training ablation", physics_bundle["_QUESTION_SYSTEM"])
        self.assertNotIn("stale-policy mathematical-reasoning", chemistry_bundle["_QUESTION_SYSTEM"])
        self.assertIn("physical interpretations", physics_graph_bundle["REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM"])
        self.assertIn("chemical interpretations", chemistry_graph_bundle["REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM"])

    def test_bridge_free_question_prompt_marks_contract_without_bridge_requirement(self) -> None:
        doc = {
            "article_id": "demo",
            "article_summary": "demo summary",
            "nodes": [
                {"id": "figure_ref_1", "type": "figure_ref", "caption_text": "Figure 7. Training curves for the compared methods.",
                    "attributes": {"citation": "Figure 7"}, "introduction": "Figure 7 shows assay pattern A."},
                {"id": "table_ref_1", "type": "table_ref", "caption_text": "Table 11. Benchmark summary table for the evaluated variants.",
                    "attributes": {"citation": "Table 11"}, "introduction": "Table 11 shows assay pattern B."},
            ],
        }
        gold = {
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_pref",
                "preferred_claim_label": "Preferred claim",
                "steps": [
                    {"step": 1, "derived_node_id": "evidence_a", "derived_node_type": "evidence", "derived_statement": "Observation A", "source_node_ids": ["figure_ref_1"], "source_reference_ids": ["figure_ref_1"], "source_basis_ids": []},
                    {"step": 2, "derived_node_id": "evidence_b", "derived_node_type": "evidence", "derived_statement": "Observation B", "source_node_ids": ["table_ref_1"], "source_reference_ids": ["table_ref_1"], "source_basis_ids": []},
                    {"step": 3, "derived_node_id": "claim_pref", "derived_node_type": "claim", "derived_statement": "Preferred claim", "source_node_ids": ["evidence_a", "evidence_b"], "source_reference_ids": [], "source_basis_ids": []},
                ],
            }
        }
        planner_payload = {
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "samples": [{"observation_question": "What should be checked in Figure 1?"}],
                },
                {
                    "step": 2,
                    "derived_node_id": "evidence_b",
                    "derived_statement": "Observation B",
                    "source_reference_ids": ["table_ref_1"],
                    "source_basis_ids": [],
                    "samples": [{"observation_question": "What should be checked in Table 1?"}],
                },
            ],
            "transition_bridges": [],
        }

        question_prompt = build_question_prompt_from_planner(
            doc,
            gold,
            ["figure_ref_1", "table_ref_1"],
            planner_payload,
            discipline="biology",
        )
        self.assertIn('"bridge_mode": "bridge_free"', question_prompt)
        self.assertIn('"bridge_questions": []', question_prompt)
        self.assertIn('"output_contract"', question_prompt)

    def test_question_prompt_preserves_multiple_evidence_families(self) -> None:
        doc = {
            "article_id": "demo",
            "article_summary": "demo summary",
            "nodes": [
                {"id": "f3", "type": "figure_ref", "caption_text": "Figure 3. Reference figure.", "attributes": {"citation": "Figure 3"}},
                {"id": "f7", "type": "figure_ref", "caption_text": "Figure 7. Reference figure.", "attributes": {"citation": "Figure 7"}},
                {"id": "t11", "type": "table_ref", "caption_text": "Table 11. Reference table.", "attributes": {"citation": "Table 11"}},
                {"id": "t3", "type": "table_ref", "caption_text": "Table 3. Reference table.", "attributes": {"citation": "Table 3"}},
            ],
        }
        gold = {
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [{"step": 1}, {"step": 2}, {"step": 3}, {"step": 4}, {"step": 5}],
            }
        }
        planner_payload = {
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "e2",
                    "derived_statement": "Relative learning behavior differs across training curves.",
                    "source_reference_ids": ["f3"],
                    "source_basis_ids": ["b2"],
                    "samples": [{"observation_question": "Which method reaches the target level earlier and by about how much?"}],
                },
                {
                    "step": 2,
                    "derived_node_id": "e7",
                    "derived_statement": "Reward usability differs in score and zero-reward behavior.",
                    "source_reference_ids": ["f7"],
                    "source_basis_ids": ["b7"],
                    "samples": [{"observation_question": "Which method has the higher score and lower zero-reward ratio?"}],
                },
                {
                    "step": 3,
                    "derived_node_id": "e8",
                    "derived_statement": "Assay response differs between intermittent and continuous dosing.",
                    "source_reference_ids": ["t11"],
                    "source_basis_ids": ["b8"],
                    "samples": [{"observation_question": "Which dosing condition shows the larger assay response gap?"}],
                },
                {
                    "step": 4,
                    "derived_node_id": "e9",
                    "derived_statement": "Cross-condition assay outcomes favor the delayed treatment schedule.",
                    "source_reference_ids": ["t3"],
                    "source_basis_ids": ["b9"],
                    "samples": [{"observation_question": "Which condition has the stronger average response and fewer condition-level drops?"}],
                },
            ],
            "transition_bridges": [
                {
                    "step": 5,
                    "derived_node_id": "c_mid",
                    "bridge_question": "Given those observations, what conclusion about method behavior is supported?",
                    "support_status": "insufficient",
                    "support_gap_rationale": "The observations show behavior differences but still require a bridge premise.",
                    "missing_knowledge_units": ["Behavior differences across settings can support a claim about method behavior only if they are interpreted under the same task frame."],
                    "covered_basis_ids": ["b7"],
                }
            ],
        }

        question_prompt = build_question_prompt_from_planner(
            doc,
            gold,
            ["f3", "f7", "t11", "t3"],
            planner_payload,
            discipline="biology",
        )

        self.assertIn("Given those observations, what conclusion about method behavior is supported?", question_prompt)
        self.assertIn("Which method reaches the target level earlier", question_prompt)
        self.assertIn("Which method has the higher score and lower zero-reward ratio", question_prompt)
        self.assertIn("Which dosing condition shows the larger assay response gap", question_prompt)
        self.assertIn("Which condition has the stronger average response and fewer condition-level drops", question_prompt)
        self.assertIn('"question_alias_label": "Figure 1"', question_prompt)
        self.assertIn('"question_alias_label": "Figure 2"', question_prompt)
        self.assertIn('"question_alias_label": "Table 1"', question_prompt)
        self.assertIn('"question_alias_label": "Table 2"', question_prompt)

    def test_prompt_hides_original_numbers_after_local_renumbering(self) -> None:
        doc = {
            "article_id": "demo",
            "article_summary": "",
            "nodes": [
                {
                    "id": "f3",
                    "type": "figure_ref",
                    "caption_text": "Figure 3. Reference figure.",
                    "attributes": {"citation": "Figure 3"},
                    "introduction": "Figure 3 shows policy staleness behavior.",
                },
                {
                    "id": "f5",
                    "type": "figure_ref",
                    "caption_text": "Figure 5. Reference figure.",
                    "attributes": {"citation": "Figure 5"},
                    "introduction": "Figure 5 shows asynchronous behavior.",
                },
                {
                    "id": "f6",
                    "type": "figure_ref",
                    "caption_text": "Figure 6. Reference figure.",
                    "attributes": {"citation": "Figure 6"},
                    "introduction": "Figure 6 shows mismatch behavior.",
                },
            ],
        }
        gold = {
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [{"step": 1}, {"step": 2}, {"step": 3}, {"step": 4}],
            },
            "preferred_claim_execution_plan": {
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "e3",
                        "derived_statement": "Figure 3 supports the first local observation.",
                        "source_reference_ids": ["f3"],
                    },
                    {
                        "step": 2,
                        "step_kind": "observation",
                        "derived_node_id": "e5",
                        "derived_statement": "Figure 5 supports the second local observation.",
                        "source_reference_ids": ["f5"],
                    },
                    {
                        "step": 3,
                        "step_kind": "observation",
                        "derived_node_id": "e6",
                        "derived_statement": "Figure 6 supports the third local observation.",
                        "source_reference_ids": ["f6"],
                    },
                    {
                        "step": 4,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_main",
                        "derived_statement": "Main claim",
                        "source_node_ids": ["e3", "e5", "e6"],
                    },
                ],
            },
        }
        planner_payload = {
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "e3",
                    "derived_statement": "Figure 3 supports the first local observation.",
                    "source_reference_ids": ["f3"],
                    "samples": [{"observation_question": "What does Figure 1 show?"}],
                },
                {
                    "step": 2,
                    "derived_node_id": "e5",
                    "derived_statement": "Figure 5 supports the second local observation.",
                    "source_reference_ids": ["f5"],
                    "samples": [{"observation_question": "What does Figure 2 show?"}],
                },
                {
                    "step": 3,
                    "derived_node_id": "e6",
                    "derived_statement": "Figure 6 supports the third local observation.",
                    "source_reference_ids": ["f6"],
                    "samples": [{"observation_question": "What does Figure 3 show?"}],
                },
            ],
            "transition_bridges": [],
        }

        planner_prompt = build_question_planner_prompt(doc, gold, ["f3", "f5", "f6"], discipline="biology")
        question_prompt = build_question_prompt_from_planner(
            doc,
            gold,
            ["f3", "f5", "f6"],
            planner_payload,
            discipline="biology",
        )

        self.assertIn('"paper_label": "Figure 1"', planner_prompt)
        self.assertIn('"paper_label": "Figure 2"', planner_prompt)
        self.assertIn('"paper_label": "Figure 3"', planner_prompt)
        self.assertNotIn("reference_contexts_for_this_task", planner_prompt)
        self.assertNotIn("Figure 1 shows policy staleness behavior.", planner_prompt)
        self.assertNotIn("Figure 2 shows asynchronous behavior.", planner_prompt)
        self.assertNotIn("Figure 3 shows mismatch behavior.", planner_prompt)
        self.assertNotIn("Figure 5", planner_prompt)
        self.assertNotIn("Figure 6", planner_prompt)
        self.assertNotIn("paper Figure", question_prompt)
        self.assertNotIn("Figure 5", question_prompt)
        self.assertNotIn("Figure 6", question_prompt)

    def test_minimality_audit_prompt_includes_examples(self) -> None:
        self.assertIn("好例子 1（necessary）", MINIMALITY_AUDIT_SYSTEM)
        self.assertIn("好例子 2（redundant_in_context）", MINIMALITY_AUDIT_SYSTEM)
        self.assertIn("坏例子：", MINIMALITY_AUDIT_SYSTEM)


if __name__ == "__main__":
    unittest.main()
