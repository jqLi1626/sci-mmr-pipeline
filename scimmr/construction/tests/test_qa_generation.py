from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scimmr.construction.core.qa.constants import (
    QUESTION_RUBRIC_DIMENSION_WEIGHTS,
    QUESTION_RUBRIC_PASSING_SCORE,
)
from scimmr.construction.core.qa.generation import (
    _generate_structured_json_with_retry,
    _reference_image_paths,
    evaluate_question_rubric_with_llm,
    generate_question_with_llm,
    generate_question_planner_with_llm,
    generate_standard_answer_with_llm,
)
from scimmr.construction.core.qa.reference_aliases import normalize_reference_mentions
from scimmr.construction.tests.qa_fixtures import sample_doc, sample_gold_derivation


def rubric_payload(score: float = 0.8) -> dict:
    dimensions = {
        key: {
            "raw_score": score,
            "max_score": 1,
            "normalized_score": score,
            "weight": weight,
        }
        for key, weight in QUESTION_RUBRIC_DIMENSION_WEIGHTS.items()
    }
    return {
        "dimensions": dimensions,
        "overall_score": QUESTION_RUBRIC_PASSING_SCORE,
        "rewrite_recommended": False,
        "summary": "Strong multihop question.",
        "issues": [],
    }


class QAGenerationTests(unittest.TestCase):
    def test_rubric_payload_uses_current_threshold(self) -> None:
        payload = rubric_payload(score=0.9)
        self.assertEqual(payload["overall_score"], QUESTION_RUBRIC_PASSING_SCORE)

    def test_reference_image_paths_resolves_graph_relative_reference_media(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            graph_dir = Path(tmpdir)
            media_path = graph_dir / "reference_media" / "cand_001.png"
            media_path.parent.mkdir(parents=True)
            media_path.write_bytes(b"fake image")

            paths = _reference_image_paths(
                {
                    "_graph_base_dir": str(graph_dir),
                    "content_list_path": "",
                    "nodes": [
                        {
                            "id": "image_1",
                            "type": "figure_ref",
                            "media_path": "reference_media/cand_001.png",
                        }
                    ],
                },
                ["image_1"],
            )

        self.assertEqual(paths, [media_path.resolve()])

    def test_normalize_reference_mentions_keeps_existing_local_aliases_stable(self) -> None:
        aliases = [
            {
                "reference_id": "figure_ref_9",
                "reference_type": "figure_ref",
                "paper_label": "Figure 9",
                "question_alias_label": "Figure 1",
            },
            {
                "reference_id": "table_ref_2",
                "reference_type": "table_ref",
                "paper_label": "Table 2",
                "question_alias_label": "Table 1",
            },
            {
                "reference_id": "table_ref_4",
                "reference_type": "table_ref",
                "paper_label": "Table 4",
                "question_alias_label": "Table 2",
            },
        ]

        rewritten = normalize_reference_mentions(
            "When Figure 9 is read together with Table 2 and Table 4, what follows?",
            aliases,
        )
        already_aliased = normalize_reference_mentions(
            "When Figure 1 is read together with Table 1 and Table 2, what follows?",
            aliases,
        )

        self.assertEqual(
            rewritten,
            "When Figure 1 is read together with Table 1 and Table 2, what follows?",
        )
        self.assertEqual(
            already_aliased,
            "When Figure 1 is read together with Table 1 and Table 2, what follows?",
        )

    def test_generate_structured_json_falls_back_to_local_payload_after_validation_failures(self) -> None:
        with (
            patch(
                "scimmr.construction.core.qa.generation.invoke_structured_llm",
                return_value={"parsed": {"question": "bad"}},
            ),
            patch("scimmr.construction.core.qa.generation.invoke_llm"),
        ):
            out = _generate_structured_json_with_retry(
                llm=object(),
                schema={},
                base_messages=[],
                validator=lambda data: (False, "bad payload"),
                structured_agent="scimmr.construction.test_structured",
                text_agent="scimmr.construction.test_text",
                required_fields_hint="question",
                fallback={"question": "fallback question", "response_requirements": {}},
            )

        self.assertEqual(out["question"], "fallback question")
        self.assertEqual(out["_validation_error"], "bad payload")
        self.assertEqual(out["_last_invalid_payload"], {"question": "bad"})

    def test_generate_question_planner_runs_one_batched_dialogue_per_evidence(self) -> None:
        doc = sample_doc()
        gold = sample_gold_derivation()
        evidence_side_effect = [
            {
                "step": 1,
                "derived_node_id": "evidence_a",
                "key_region": [0.1, 0.2, 0.85, 0.7],
                "sample_count": 2,
                "samples": [
                    {
                        "sample_index": 1,
                        "observation_question": "What should be checked in Figure 7?",
                    },
                    {
                        "sample_index": 2,
                        "observation_question": "Which pattern in Fig. 7 matters most?",
                    },
                ],
            },
            {
                "step": 2,
                "derived_node_id": "evidence_b",
                "key_region": [0.1, 0.1, 0.9, 0.7],
                "sample_count": 2,
                "samples": [
                    {
                        "sample_index": 1,
                        "observation_question": "What should be checked in Table 11?",
                    },
                    {
                        "sample_index": 2,
                        "observation_question": "Which row in Table 11 matters most?",
                    },
                ],
            },
        ]
        with (
            patch(
                "scimmr.construction.core.qa.generation._generate_evidence_dialogue_batch_with_vlm",
                side_effect=evidence_side_effect,
            ) as evidence_mock,
            patch(
                "scimmr.construction.core.qa.generation._generate_transition_bridge_with_llm",
                return_value={
                    "step": 3,
                    "derived_node_id": "claim_mid",
                    "bridge_question": "Given Figure 7 and Table 11 together, what conclusion is supported?",
                    "support_status": "insufficient",
                    "support_gap_rationale": "The observations indicate a local pattern but still need one bridge premise.",
                    "missing_knowledge_units": ["A local pattern can support the intermediate claim only if it reflects the targeted mechanism."],
                    "covered_basis_ids": [],
                },
            ) as bridge_mock,
        ):
            planner = generate_question_planner_with_llm(
                doc,
                gold,
                ["figure_ref_1", "table_ref_1"],
                discipline="biology",
                micro_question_samples=2,
            )

        self.assertEqual(evidence_mock.call_count, 2)
        self.assertEqual(bridge_mock.call_count, 1)
        self.assertEqual([item["derived_node_id"] for item in planner["evidence_dialogues"]], ["evidence_a", "evidence_b"])
        self.assertEqual(planner["evidence_dialogues"][0]["sample_count"], 2)
        self.assertEqual(
            planner["evidence_dialogues"][0]["samples"][0]["observation_question"],
            "What should be checked in Figure 1?",
        )
        self.assertEqual(
            planner["evidence_dialogues"][0]["key_region"],
            [0.1, 0.2, 0.85, 0.7],
        )
        self.assertEqual(
            planner["transition_bridges"][0]["derived_node_id"],
            "claim_mid",
        )
        self.assertEqual(
            planner["transition_bridges"][0]["bridge_question"],
            "Given Figure 1 and Table 1 together, what conclusion is supported?",
        )
        self.assertEqual(planner["transition_bridges"][0]["support_status"], "insufficient")
        self.assertEqual(
            planner["transition_bridges"][0]["missing_knowledge_units"],
            ["A local pattern can support the intermediate claim only if it reflects the targeted mechanism."],
        )
        self.assertEqual(
            bridge_mock.call_args.kwargs["supporting_observation_dialogues"][0]["derived_node_id"],
            "evidence_a",
        )
    def test_generate_question_with_llm_uses_text_only_contract(self) -> None:
        doc = sample_doc()
        gold = sample_gold_derivation()
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "key_region": [0.15, 0.2, 0.55, 0.6],
                    "sample_count": 1,
                    "samples": [
                        {
                            "sample_index": 1,
                            "observation_question": "What should be checked in Figure 7?",
                        }
                    ],
                },
                {
                    "step": 2,
                    "derived_node_id": "evidence_b",
                    "derived_statement": "Observation B",
                    "source_reference_ids": ["table_ref_1"],
                    "source_basis_ids": ["basis_common"],
                    "key_region": [0.1, 0.15, 0.9, 0.55],
                    "sample_count": 1,
                    "samples": [
                        {
                            "sample_index": 1,
                            "observation_question": "What should be checked in Table 11?",
                        }
                    ],
                },
            ],
            "transition_bridges": [
                {
                    "step": 3,
                    "derived_node_id": "claim_mid",
                    "bridge_question": "Given those observations, what conclusion is supported?",
                    "support_status": "sufficient",
                    "support_gap_rationale": "The observations and basis are treated as sufficient for the local bridge.",
                    "missing_knowledge_units": [],
                    "covered_basis_ids": ["basis_common"],
                }
            ],
        }
        with (
            patch("scimmr.construction.core.qa.generation.build_llm", return_value=object()),
            patch(
                "scimmr.construction.core.qa.generation._generate_structured_json_with_retry",
                return_value={
                    "question": "Across Figure 7 and Table 11, what pattern should be determined?",
                    "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                    "response_requirements": {
                        "min_intermediate_conclusions": 1,
                        "require_evidence_attribution": True,
                        "require_dependency_explanation": True,
                        "forbid_direct_final_only": True,
                    },
                },
            ) as retry_mock,
        ):
            out = generate_question_with_llm(
                doc,
                gold,
                ["figure_ref_1", "table_ref_1"],
                planner_payload,
                discipline="biology",
            )

        prompt = retry_mock.call_args.args[2][1].content
        self.assertIn('"question_alias_label": "Figure 1"', prompt)
        self.assertIn('"question_alias_label": "Table 1"', prompt)
        self.assertNotIn("reference_contexts_for_this_task", prompt)
        self.assertNotIn("Training-curve comparison for the main methods.", prompt)
        self.assertNotIn("Benchmark summary table for the evaluated variants.", prompt)
        self.assertIn("observation_focuses", prompt)
        self.assertIn("bridge_questions", prompt)
        self.assertIn("output_contract", prompt)
        self.assertIn("final_claim_text", prompt)
        self.assertIn('"final_claim_text": "Preferred claim"', prompt)
        self.assertNotIn("hidden_answer_target", prompt)
        self.assertIn('"bridge_mode": "bridge_required"', prompt)
        self.assertNotIn("observation_families", prompt)
        self.assertNotIn("reasoning_chains", prompt)
        self.assertEqual(retry_mock.call_args.kwargs["fallback"]["involved_reference_ids"], ["figure_ref_1", "table_ref_1"])
        self.assertIn("target conclusion", retry_mock.call_args.kwargs["fallback"]["question"])
        self.assertEqual(out["involved_reference_ids"], ["figure_ref_1", "table_ref_1"])
        self.assertEqual(out["question"], "Across Figure 1 and Table 1, what pattern should be determined?")

    def test_generate_question_with_llm_marks_bridge_free_contract_when_no_bridge_units_exist(self) -> None:
        doc = sample_doc()
        gold = {
            **sample_gold_derivation(),
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_pref",
                "preferred_claim_label": "Preferred claim",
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
                        "derived_node_id": "evidence_b",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation B",
                        "source_node_ids": ["table_ref_1"],
                        "source_reference_ids": ["table_ref_1"],
                        "source_basis_ids": [],
                    },
                    {
                        "step": 3,
                        "derived_node_id": "claim_pref",
                        "derived_node_type": "claim",
                        "derived_statement": "Preferred claim",
                        "source_node_ids": ["evidence_a", "evidence_b"],
                        "source_reference_ids": [],
                        "source_basis_ids": [],
                    },
                ],
            },
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_pref",
                "preferred_claim_label": "Preferred claim",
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
                        "step_kind": "observation",
                        "derived_node_id": "evidence_b",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation B",
                        "source_node_ids": ["table_ref_1"],
                        "source_reference_ids": ["table_ref_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [],
                        "requires_all_inputs": True,
                    },
                    {
                        "step": 3,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_pref",
                        "derived_node_type": "claim",
                        "derived_statement": "Preferred claim",
                        "source_node_ids": ["evidence_a", "evidence_b"],
                        "source_reference_ids": [],
                        "source_basis_ids": [],
                        "dependency_step_ids": [1, 2],
                        "requires_all_inputs": True,
                    },
                ],
            },
        }
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "key_region": [0.1, 0.2, 0.8, 0.6],
                    "sample_count": 1,
                    "samples": [{"sample_index": 1, "observation_question": "What should be checked in Figure 1?"}],
                },
                {
                    "step": 2,
                    "derived_node_id": "evidence_b",
                    "derived_statement": "Observation B",
                    "source_reference_ids": ["table_ref_1"],
                    "source_basis_ids": [],
                    "key_region": [0.1, 0.2, 0.8, 0.6],
                    "sample_count": 1,
                    "samples": [{"sample_index": 1, "observation_question": "What should be checked in Table 1?"}],
                },
            ],
            "transition_bridges": [],
        }
        with (
            patch("scimmr.construction.core.qa.generation.build_llm", return_value=object()),
            patch(
                "scimmr.construction.core.qa.generation._generate_structured_json_with_retry",
                return_value={
                    "question": "Across Figure 1 and Table 1, what pattern should be determined?",
                    "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                    "response_requirements": {
                        "min_intermediate_conclusions": 1,
                        "require_evidence_attribution": True,
                        "require_dependency_explanation": True,
                        "forbid_direct_final_only": True,
                    },
                },
            ) as retry_mock,
        ):
            generate_question_with_llm(
                doc,
                gold,
                ["figure_ref_1", "table_ref_1"],
                planner_payload,
                discipline="biology",
            )

        prompt = retry_mock.call_args.args[2][1].content
        self.assertIn('"bridge_mode": "bridge_free"', prompt)
        self.assertIn('"bridge_questions": []', prompt)
        self.assertIn("final_claim_text", prompt)
        self.assertIn('"output_contract"', prompt)

    def test_generate_standard_answer_with_llm_normalizes_prompt_and_output_reference_labels(self) -> None:
        doc = sample_doc()
        for node in doc["nodes"]:
            if node.get("id") == "figure_ref_1":
                node["introduction"] = "Figure 7 compares the main training curves."
            if node.get("id") == "table_ref_1":
                node["introduction"] = "Table 11 reports the benchmark summary."
        gold = sample_gold_derivation()
        gold["preferred_claim_trajectory"]["steps"][0]["derived_statement"] = "Figure 7 shows Observation A."
        gold["preferred_claim_execution_plan"]["steps"][0]["derived_statement"] = "Figure 7 shows Observation A."
        gold["preferred_claim_execution_plan"]["steps"][2]["derived_statement"] = (
            "Intermediate claim derived from Figure 7."
        )
        gold["claims_detail"] = [
            {"claim_id": "claim_mid", "label": "Intermediate claim derived from Figure 7.", "supporters": ["evidence_a"]}
        ]
        gold["by_reference"] = [
            {
                "reference_id": "figure_ref_1",
                "caption_text": "Figure 7. Training curves for the compared methods.",
                    "attributes": {"citation": "Figure 7"},
                "supports": ["Figure 7 shows Observation A."],
            }
        ]
        with (
            patch("scimmr.construction.core.qa.generation.build_llm", return_value=object()),
            patch(
                "scimmr.construction.core.qa.generation._generate_structured_json_with_retry",
                return_value={
                    "preferred_claim_id": "claim_pref",
                    "answer": "Figure 7 together with Table 11 supports the preferred claim.",
                    "reasoning_outline": "Read Figure 7 first and then combine it with Table 11.",
                    "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
                    "required_intermediate_node_ids": ["claim_mid"],
                    "dependency_pairs": [{"from_node_id": "evidence_a", "to_node_id": "claim_mid"}],
                    "trajectory_steps": [
                        {
                            "step": 1,
                            "step_kind": "observation",
                            "derived_node_id": "evidence_a",
                            "derived_node_type": "evidence",
                            "derived_statement": "Figure 7 shows Observation A.",
                            "source_node_ids": ["figure_ref_1"],
                            "source_reference_ids": ["figure_ref_1"],
                            "source_basis_ids": [],
                            "dependency_step_ids": [],
                            "requires_all_inputs": True,
                            "summary": "From Figure 7, establish Observation A.",
                        }
                    ],
                },
            ) as retry_mock,
        ):
            out = generate_standard_answer_with_llm(
                doc,
                gold,
                ["figure_ref_1", "table_ref_1"],
                {
                    "question": "Across Figure 1 and Table 1, what pattern should be determined?",
                    "response_requirements": {
                        "min_intermediate_conclusions": 1,
                        "require_evidence_attribution": True,
                        "require_dependency_explanation": True,
                        "forbid_direct_final_only": True,
                    },
                },
                discipline="biology",
            )

        prompt = retry_mock.call_args.args[2][1].content
        self.assertIn("Figure 1", prompt)
        self.assertIn("Table 1", prompt)
        self.assertNotIn("Figure 7", prompt)

    def test_evaluate_question_rubric_with_llm_uses_llm_schema_and_rule_fallback(self) -> None:
        doc = sample_doc()
        gold = sample_gold_derivation()
        planner_payload = {
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "samples": [{"observation_question": "What is observed in Figure 1?"}],
                },
                {
                    "step": 2,
                    "derived_node_id": "evidence_b",
                    "derived_statement": "Observation B",
                    "source_reference_ids": ["table_ref_1"],
                    "source_basis_ids": [],
                    "samples": [{"observation_question": "What is observed in Table 1?"}],
                },
            ],
            "transition_bridges": [
                {
                    "step": 3,
                    "derived_node_id": "claim_mid",
                    "bridge_question": "What conclusion is supported?",
                    "support_status": "insufficient",
                    "support_gap_rationale": "The bridge still needs an explicit background premise.",
                    "missing_knowledge_units": ["The observed table pattern must be connected to the targeted explanation."],
                    "covered_basis_ids": [],
                }
            ]
        }
        question_payload = {
            "question": "Taking Figure 1 and Table 1 together, what interpretation connects the training evidence to the broader explanation?",
            "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
        }
        with (
            patch("scimmr.construction.core.qa.generation.build_llm", return_value=object()),
            patch(
                "scimmr.construction.core.qa.generation._generate_structured_json_with_retry",
                return_value=rubric_payload(),
            ) as retry_mock,
        ):
            out = evaluate_question_rubric_with_llm(
                doc,
                gold,
                ["figure_ref_1", "table_ref_1"],
                planner_payload,
                question_payload,
                discipline="biology",
            )

        self.assertEqual(out["overall_score"], QUESTION_RUBRIC_PASSING_SCORE)
        prompt = retry_mock.call_args.args[2][1].content
        self.assertIn("observation_focuses", prompt)
        self.assertIn("bridge_questions", prompt)
        self.assertIn("hard_check_failed_ids", prompt)
        self.assertIn("hard_check_has_high_risk", prompt)
        self.assertNotIn("question_payload", prompt)
        self.assertNotIn("evidence_units", prompt)
        self.assertNotIn("bridge_units", prompt)
        self.assertNotIn("observation_families", prompt)
        self.assertNotIn("subgraph", prompt)
        self.assertEqual(retry_mock.call_args.kwargs["fallback"]["dimensions"]["anchor_coverage"]["normalized_score"], 0.0)
        self.assertIn("issues", retry_mock.call_args.kwargs["fallback"])
        self.assertNotIn("computer_scoring_notes", retry_mock.call_args.kwargs["fallback"]["dimensions"]["anchor_coverage"])

    def test_generate_question_planner_reuses_cached_observation_and_bridge_steps(self) -> None:
        doc = sample_doc()
        gold = sample_gold_derivation()
        evidence_cache: dict[tuple[object, ...], dict[str, object]] = {}
        bridge_cache: dict[tuple[object, ...], dict[str, object]] = {}
        evidence_payload = {
            "step": 1,
            "derived_node_id": "evidence_a",
            "key_region": [0.1, 0.2, 0.8, 0.9],
            "sample_count": 1,
            "samples": [{"sample_index": 1, "observation_question": "What should be checked in Figure 7?"}],
        }
        bridge_payload = {
            "step": 3,
            "derived_node_id": "claim_mid",
            "bridge_question": "Given those observations, what conclusion is supported?",
            "support_status": "sufficient",
            "support_gap_rationale": "Enough support.",
            "missing_knowledge_units": [],
            "covered_basis_ids": [],
        }
        with (
            patch(
                "scimmr.construction.core.qa.generation._generate_evidence_dialogue_batch_with_vlm",
                return_value=evidence_payload,
            ) as evidence_mock,
            patch(
                "scimmr.construction.core.qa.generation._generate_transition_bridge_with_llm",
                return_value=bridge_payload,
            ) as bridge_mock,
        ):
            first = generate_question_planner_with_llm(
                doc,
                gold,
                ["figure_ref_1", "table_ref_1"],
                discipline="biology",
                micro_question_samples=1,
                evidence_dialogue_cache=evidence_cache,
                transition_bridge_cache=bridge_cache,
            )
            second = generate_question_planner_with_llm(
                doc,
                gold,
                ["figure_ref_1", "table_ref_1"],
                discipline="biology",
                micro_question_samples=1,
                evidence_dialogue_cache=evidence_cache,
                transition_bridge_cache=bridge_cache,
            )

        self.assertEqual(evidence_mock.call_count, 2)
        self.assertEqual(bridge_mock.call_count, 1)
        self.assertEqual(first["transition_bridges"], second["transition_bridges"])


if __name__ == "__main__":
    unittest.main()
