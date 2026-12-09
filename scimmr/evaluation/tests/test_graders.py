"""Tests for deterministic, graph, correctness, axis, tool-use, and capability graders."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from scimmr.evaluation.core.evaluation_schemas import (
    AxisJudgeResult,
    CapabilityScores,
    CorrectnessJudgeResult,
    EvaluationSample,
    GraphJudgeResult,
    QueryProfile,
    RuleDiagnostics,
    ToolUseJudgeResult,
    TrajectoryDiagnostics,
)
from scimmr.evaluation.core.graders import (
    COMMUNICATION_ITEMS,
    CORRECTNESS_ITEMS,
    EXPLORATION_ITEMS,
    EXPLORATION_GATE,
    INSTRUCTION_ITEMS,
    REASONING_ITEMS,
    REQUIREMENT_ITEMS,
    _aggregate_axis_score,
    _aggregate_graph_judge_output,
    _aggregate_tool_use_judge_output,
    _bbox_iou,
    _bounded_mean,
    _compute_final_claim_correct,
    _compute_use_of_references,
    _enrich_item_scores,
    _extract_judgeable_actions,
    _parse_judge_output,
    _raw_label_to_numeric,
    build_communication_judge_input,
    build_correctness_judge_input,
    build_exploration_judge_input,
    build_graph_judge_input,
    build_graph_judge_messages,
    build_instruction_judge_input,
    build_reasoning_judge_input,
    build_requirement_judge_input,
    build_tool_use_judge_input,
    compute_capability_scores,
    detect_failure_modes,
    grade_deterministic,
    grade_graph,
    grade_graph_rule_based,
    grade_graph_with_llm,
    grade_tool_use_with_llm,
    grade_trajectory,
    validate_graph_judge_output,
    validate_graph_judge_result,
)


def _make_sample(**overrides: object) -> EvaluationSample:
    defaults: dict = {
        "sample_id": "paper:root",
        "article_id": "paper",
        "candidate_id": "root",
        "question": "What does the figure show?",
        "selected_reference_ids": ["image_1"],
        "witness_node_ids": ["image_1", "evidence_a", "claim_final"],
        "required_reference_ids": ["image_1"],
        "required_evidence_nodes": ["evidence_a"],
        "required_intermediate_claims": [],
        "required_basis_nodes": [],
        "missing_knowledge_units": [],
        "final_claim": {"node_id": "claim_final", "statement": "Final claim text."},
        "dependency_path": ["evidence_a", "claim_final"],
        "standard_answer": "Final claim text.",
        "subgraph": {
            "nodes": [
                {"id": "image_1", "type": "figure_ref", "label": "Fig 1", "attributes": {"citation": "Figure 1"}},
                {"id": "evidence_a", "type": "evidence", "label": "Evidence statement about the figure."},
                {"id": "claim_final", "type": "claim", "label": "Final claim text."},
            ],
            "edges": [],
        },
        "query_profile": QueryProfile(
            evidence_breadth="low",
            support_openness="closed",
            derivation_depth="shallow_derivation",
        ),
    }
    defaults.update(overrides)
    return EvaluationSample(**defaults)


# ---------------------------------------------------------------------------
# Deterministic → RuleDiagnostics
# ---------------------------------------------------------------------------

class DeterministicGraderTests(unittest.TestCase):
    def test_detects_final_answer(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "The figure shows X.", setting="direct_vision")
        self.assertTrue(rule.has_final_answer)

    def test_detects_missing_answer(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "", setting="direct_vision")
        self.assertFalse(rule.has_final_answer)

    def test_reference_coverage_full(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(
            sample,
            "According to Figure 1 and image_1, the evidence shows...",
            setting="direct_vision",
        )
        self.assertEqual(rule.required_reference_coverage, 1.0)
        self.assertEqual(rule.matched_reference_ids, ["image_1"])

    def test_reference_coverage_missing(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "The data shows a trend.", setting="direct_vision")
        self.assertEqual(rule.required_reference_coverage, 0.0)
        self.assertEqual(rule.missing_reference_ids, ["image_1"])

    def test_has_required_intermediate_claims_true(self) -> None:
        sample = _make_sample(required_intermediate_claims=[
            {"node_id": "claim_mid", "statement": "Mid."}
        ])
        rule = grade_deterministic(sample, "Answer.", setting="direct_vision")
        self.assertTrue(rule.has_required_intermediate_claims)

    def test_has_required_intermediate_claims_false(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "Answer.", setting="direct_vision")
        self.assertFalse(rule.has_required_intermediate_claims)

    def test_has_judgeable_tool_actions_false_direct(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "Answer.", setting="direct_vision")
        self.assertFalse(rule.has_judgeable_tool_actions)

    def test_has_judgeable_tool_actions_with_crop(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(
            sample, "Answer.",
            setting="full_agent",
            trajectory=[{"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}],
        )
        self.assertTrue(rule.has_judgeable_tool_actions)

    def test_has_judgeable_tool_actions_skips_submit(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(
            sample, "Answer.",
            setting="full_agent",
            trajectory=[{"action": {"action_type": "submit_final_answer"}}],
        )
        self.assertFalse(rule.has_judgeable_tool_actions)

    def test_format_valid_matches_has_answer(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "Answer.", setting="direct_vision")
        self.assertTrue(rule.format_valid)
        rule2 = grade_deterministic(sample, "", setting="direct_vision")
        self.assertFalse(rule2.format_valid)


# ---------------------------------------------------------------------------
# Graph Grader → GraphJudgeResult (coverage only)
# ---------------------------------------------------------------------------

class GraphGraderTests(unittest.TestCase):
    def test_evidence_coverage_full(self) -> None:
        sample = _make_sample()
        graph = grade_graph(sample, "Evidence statement about the figure confirms the claim.")
        self.assertEqual(graph.witness_evidence_coverage, 1.0)
        self.assertEqual(graph.matched_evidence_node_ids, ["evidence_a"])

    def test_evidence_coverage_prefers_visual_evidence_text(self) -> None:
        sample = _make_sample(
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1", "attributes": {"citation": "Figure 1"}},
                    {
                        "id": "evidence_a",
                        "type": "evidence",
                        "label": "Paper-text interpretation not directly visible.",
                        "visual_evidence_text": "The plotted curve for the proposed method stays above the baseline.",
                    },
                    {"id": "claim_final", "type": "claim", "label": "Final claim text."},
                ],
                "edges": [],
            },
        )
        graph = grade_graph(sample, "The plotted curve for the proposed method stays above the baseline.")
        self.assertEqual(graph.witness_evidence_coverage, 1.0)
        self.assertEqual(graph.matched_evidence_node_ids, ["evidence_a"])

    def test_evidence_coverage_missing(self) -> None:
        sample = _make_sample()
        graph = grade_graph(sample, "The claim is true.")
        self.assertEqual(graph.witness_evidence_coverage, 0.0)

    def test_evidence_coverage_null_when_none_required(self) -> None:
        sample = _make_sample(required_evidence_nodes=[])
        graph = grade_graph(sample, "Answer.")
        self.assertIsNone(graph.witness_evidence_coverage)

    def test_intermediate_claim_coverage_with_ic(self) -> None:
        sample = _make_sample(
            required_intermediate_claims=[
                {"node_id": "claim_mid", "statement": "Intermediate reasoning."}
            ],
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1"},
                    {"id": "evidence_a", "type": "evidence", "label": "Evidence statement."},
                    {"id": "claim_mid", "type": "claim", "label": "Intermediate reasoning."},
                    {"id": "claim_final", "type": "claim", "label": "Final claim text."},
                ],
                "edges": [],
            },
        )
        graph = grade_graph(sample, "Intermediate reasoning leads to the final claim.")
        self.assertEqual(graph.intermediate_claim_coverage, 1.0)

    def test_intermediate_claim_coverage_null_when_none_required(self) -> None:
        sample = _make_sample()
        graph = grade_graph(sample, "Answer.")
        self.assertIsNone(graph.intermediate_claim_coverage)

    def test_no_final_claim_fields(self) -> None:
        """Graph result must NOT have final_claim_stated or final_claim_supported."""
        sample = _make_sample()
        graph = grade_graph(sample, "Evidence statement about the figure.")
        self.assertFalse(hasattr(graph, "final_claim_stated"))
        self.assertFalse(hasattr(graph, "final_claim_supported"))

    def test_graph_result_has_judgments_fields(self) -> None:
        sample = _make_sample()
        graph = grade_graph(sample, "Answer.")
        self.assertIsInstance(graph.evidence_node_judgments, list)
        self.assertIsInstance(graph.intermediate_claim_judgments, list)


class JudgeOutputParseTests(unittest.TestCase):
    def test_parse_judge_output_accepts_plain_json(self) -> None:
        parsed = _parse_judge_output('{"item_scores": {}, "judge_rationale": ""}')
        self.assertEqual(parsed, {"item_scores": {}, "judge_rationale": ""})

    def test_parse_judge_output_recovers_json_wrapped_in_text(self) -> None:
        parsed = _parse_judge_output(
            'Here is the result:\n{"item_scores": {}, "judge_rationale": ""}\nDone.'
        )
        self.assertEqual(parsed, {"item_scores": {}, "judge_rationale": ""})


class AxisAggregationRobustnessTests(unittest.TestCase):
    def test_aggregate_axis_score_accepts_numeric_entries(self) -> None:
        score = _aggregate_axis_score(
            [("a", "binary"), ("b", "binary")],
            {"a": {"raw_label": "yes"}, "b": 0.5},
        )
        self.assertEqual(score, 0.75)

    def test_aggregate_axis_score_gate_accepts_numeric_entry(self) -> None:
        score = _aggregate_axis_score(
            [("gate", "binary"), ("a", "binary")],
            {"gate": 0.0, "a": {"raw_label": "yes"}},
            gate_item=("gate", "binary"),
        )
        self.assertEqual(score, 0.0)

    def test_aggregate_axis_score_ignores_non_numeric_nondict_entries(self) -> None:
        score = _aggregate_axis_score(
            [("a", "binary"), ("b", "binary")],
            {"a": {"raw_label": "yes"}, "b": "bad"},
        )
        self.assertEqual(score, 1.0)

    def test_enrich_item_scores_accepts_numeric_entries(self) -> None:
        enriched = _enrich_item_scores(
            {"a": 0.5, "b": {"raw_label": "yes"}},
            [("a", "ternary"), ("b", "binary")],
        )
        self.assertEqual(enriched["a"]["raw_label"], "")
        self.assertEqual(enriched["a"]["numeric_score"], 0.5)
        self.assertEqual(enriched["b"]["raw_label"], "yes")
        self.assertEqual(enriched["b"]["numeric_score"], 1.0)


# ---------------------------------------------------------------------------
# Graph judge input and aggregation
# ---------------------------------------------------------------------------

class GraphJudgeInputTests(unittest.TestCase):
    def test_build_input_structure_complete(self) -> None:
        sample = _make_sample(
            required_evidence_nodes=["evidence_a"],
            required_intermediate_claims=[{"node_id": "claim_mid", "statement": "Mid claim."}],
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1", "attributes": {"citation": "Figure 1"}},
                    {"id": "evidence_a", "type": "evidence", "label": "Evidence about the figure.", "attributes": {"citation": "Figure 1"}},
                    {"id": "claim_mid", "type": "claim", "label": "Mid claim."},
                    {"id": "claim_final", "type": "claim", "label": "Final claim text."},
                ],
                "edges": [],
            },
        )
        result = build_graph_judge_input(sample, "Answer text.", matched_reference_ids=["image_1"])
        self.assertEqual(result.question, "What does the figure show?")
        self.assertEqual(result.answer_text, "Answer text.")
        self.assertEqual(len(result.required_evidence_nodes), 1)
        self.assertEqual(result.required_evidence_nodes[0]["node_id"], "evidence_a")
        # No more final_claim in graph input
        self.assertFalse(hasattr(result, "final_claim"))
        self.assertFalse(hasattr(result, "dependency_path"))

    def test_build_input_prefers_visual_evidence_text(self) -> None:
        sample = _make_sample(
            required_evidence_nodes=["evidence_a"],
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1", "attributes": {"citation": "Figure 1"}},
                    {
                        "id": "evidence_a",
                        "type": "evidence",
                        "label": "Paper-text interpretation not directly visible.",
                        "visual_evidence_text": "The plotted curve for the proposed method stays above the baseline.",
                        "attributes": {"citation": "Figure 1"},
                    },
                    {"id": "claim_final", "type": "claim", "label": "Final claim text."},
                ],
                "edges": [],
            },
        )
        result = build_graph_judge_input(sample, "Answer text.")
        self.assertEqual(
            result.required_evidence_nodes[0]["label"],
            "The plotted curve for the proposed method stays above the baseline.",
        )
        self.assertEqual(
            result.required_evidence_nodes[0]["original_label"],
            "Paper-text interpretation not directly visible.",
        )

    def test_build_input_empty_answer(self) -> None:
        sample = _make_sample()
        result = build_graph_judge_input(sample, "")
        self.assertEqual(result.answer_text, "")

    def test_graph_judge_messages_format(self) -> None:
        sample = _make_sample(
            required_evidence_nodes=["evidence_a"],
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1"},
                    {"id": "evidence_a", "type": "evidence", "label": "Evidence."},
                    {"id": "claim_final", "type": "claim", "label": "Final."},
                ],
                "edges": [],
            },
        )
        judge_input = build_graph_judge_input(sample, "Answer.", matched_reference_ids=["image_1"])
        messages = build_graph_judge_messages(judge_input.to_dict())
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("coverage", messages[0]["content"])
        # No more final_claim_stated/supported in prompt
        self.assertNotIn("final_claim_stated", messages[0]["content"])
        self.assertNotIn("final_claim_supported", messages[0]["content"])


class GraphJudgeAggregationTests(unittest.TestCase):
    def test_evidence_coverage_from_judge_output(self) -> None:
        sample = _make_sample(
            required_reference_ids=["image_1"],
            required_evidence_nodes=["evidence_a"],
            required_intermediate_claims=[{"node_id": "claim_mid", "statement": "Mid claim."}],
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1", "attributes": {"citation": "Figure 1"}},
                    {"id": "evidence_a", "type": "evidence", "label": "Evidence about the figure."},
                    {"id": "claim_mid", "type": "claim", "label": "Mid claim."},
                    {"id": "claim_final", "type": "claim", "label": "Final claim text."},
                ],
                "edges": [],
            },
        )
        judge_output = {
            "evidence_node_judgments": [
                {"node_id": "evidence_a", "raw_label": "yes"},
            ],
            "intermediate_claim_judgments": [
                {"node_id": "claim_mid", "raw_label": "yes"},
            ],
        }
        graph = _aggregate_graph_judge_output(sample, judge_output)
        self.assertEqual(graph.witness_evidence_coverage, 1.0)
        self.assertEqual(graph.intermediate_claim_coverage, 1.0)
        self.assertFalse(hasattr(graph, "final_claim_stated"))
        self.assertFalse(hasattr(graph, "final_claim_supported"))

    def test_partial_evidence_coverage(self) -> None:
        sample = _make_sample(
            required_evidence_nodes=["evidence_a", "evidence_b"],
            required_reference_ids=["image_1"],
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1"},
                    {"id": "evidence_a", "type": "evidence", "label": "Evidence A."},
                    {"id": "evidence_b", "type": "evidence", "label": "Evidence B."},
                    {"id": "claim_final", "type": "claim", "label": "Final claim."},
                ],
                "edges": [],
            },
        )
        judge_output = {
            "evidence_node_judgments": [
                {"node_id": "evidence_a", "raw_label": "yes"},
                {"node_id": "evidence_b", "raw_label": "no"},
            ],
            "intermediate_claim_judgments": [],
        }
        graph = _aggregate_graph_judge_output(sample, judge_output)
        self.assertEqual(graph.witness_evidence_coverage, 0.5)

    def test_intermediate_claim_coverage_null_when_none_required(self) -> None:
        sample = _make_sample()
        judge_output = {
            "evidence_node_judgments": [
                {"node_id": "evidence_a", "raw_label": "yes"},
            ],
            "intermediate_claim_judgments": [],
        }
        graph = _aggregate_graph_judge_output(sample, judge_output)
        self.assertIsNone(graph.intermediate_claim_coverage)

    def test_evidence_coverage_null_when_none_required(self) -> None:
        sample = _make_sample(required_evidence_nodes=[])
        judge_output = {
            "evidence_node_judgments": [],
            "intermediate_claim_judgments": [],
        }
        graph = _aggregate_graph_judge_output(sample, judge_output)
        self.assertIsNone(graph.witness_evidence_coverage)


class GraphJudgeContractValidationTests(unittest.TestCase):
    def _sample(self) -> EvaluationSample:
        return _make_sample(
            required_evidence_nodes=["evidence_a", "evidence_b"],
            required_intermediate_claims=[{"node_id": "claim_mid", "statement": "Mid claim."}],
            subgraph={
                "nodes": [
                    {"id": "image_1", "type": "figure_ref", "label": "Fig 1"},
                    {"id": "evidence_a", "type": "evidence", "label": "Evidence A."},
                    {"id": "evidence_b", "type": "evidence", "label": "Evidence B."},
                    {"id": "claim_mid", "type": "claim", "label": "Mid claim."},
                    {"id": "claim_final", "type": "claim", "label": "Final claim."},
                ],
                "edges": [],
            },
        )

    def _raw_output(self) -> dict:
        return {
            "evidence_node_judgments": [
                {"node_id": "evidence_a", "raw_label": "yes"},
                {"node_id": "evidence_b", "raw_label": "no"},
            ],
            "intermediate_claim_judgments": [
                {"node_id": "claim_mid", "raw_label": "yes"},
            ],
            "judge_rationale": "Complete node-level judgment.",
        }

    def test_accepts_complete_gold_node_contract(self) -> None:
        sample = self._sample()
        raw = self._raw_output()
        self.assertEqual(validate_graph_judge_output(sample, raw), [])
        graph = _aggregate_graph_judge_output(sample, raw)
        self.assertEqual(validate_graph_judge_result(sample, graph), [])

    def test_rejects_unknown_and_missing_node_id(self) -> None:
        sample = self._sample()
        raw = self._raw_output()
        raw["evidence_node_judgments"][1]["node_id"] = "evidence_typo"
        issues = validate_graph_judge_output(sample, raw)
        self.assertIn(
            "node_not_in_gold:evidence_node_judgments:evidence_typo",
            issues,
        )
        self.assertIn(
            "missing_node_id:evidence_node_judgments:evidence_b",
            issues,
        )

    def test_rejects_duplicate_node_and_out_of_range_coverage(self) -> None:
        sample = self._sample()
        raw = self._raw_output()
        graph = _aggregate_graph_judge_output(sample, raw).to_dict()
        graph["evidence_node_judgments"].append(
            {"node_id": "evidence_a", "raw_label": "yes"}
        )
        graph["witness_evidence_coverage"] = 1.2
        issues = validate_graph_judge_result(sample, graph)
        self.assertIn(
            "duplicate_node_id:evidence_node_judgments:evidence_a",
            issues,
        )
        self.assertIn("invalid_coverage:witness_evidence_coverage", issues)


class GraphJudgeWithLLMTests(unittest.TestCase):
    def test_fallback_when_no_model(self) -> None:
        sample = _make_sample()
        graph, flags = grade_graph_with_llm(sample, "Evidence statement about the figure.", model="", base_url="")
        self.assertEqual(flags, [])
        self.assertEqual(graph.witness_evidence_coverage, 1.0)

    def test_fallback_when_llm_fails(self) -> None:
        sample = _make_sample()
        graph, flags = grade_graph_with_llm(
            sample, "Evidence statement about the figure.",
            model="test-model",
            base_url="http://localhost:1",
            timeout=0.5,
        )
        self.assertIn("graph_judge_call_failed", flags)
        self.assertIn("graph_rule_fallback_used", flags)

    @patch("scimmr.evaluation.core.graders.run_llm_graph_judge")
    def test_invalid_raw_node_id_uses_fallback(self, mock_judge) -> None:
        sample = _make_sample()
        mock_judge.return_value = {
            "evidence_node_judgments": [
                {"node_id": "evidence_typo", "raw_label": "no"},
            ],
            "intermediate_claim_judgments": [],
            "judge_rationale": "Invalid node ID.",
        }
        graph, flags = grade_graph_with_llm(
            sample,
            "Evidence statement about the figure.",
            model="test-model",
            base_url="http://judge.invalid",
        )
        self.assertIn("graph_judge_output_invalid", flags)
        self.assertIn("graph_rule_fallback_used", flags)
        self.assertNotIn("graph_judge_call_failed", flags)
        self.assertEqual(graph.matched_evidence_node_ids, ["evidence_a"])
        self.assertEqual(graph.evidence_node_judgments, [])


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------

class TrajectoryGraderTests(unittest.TestCase):
    def test_empty_trajectory(self) -> None:
        diag = grade_trajectory(None)
        self.assertEqual(diag.trajectory_event_count, 0)
        self.assertEqual(diag.search_count, 0)
        self.assertEqual(diag.fetch_count, 0)
        self.assertEqual(diag.image_observation_count, 0)
        self.assertEqual(diag.redundant_action_ratio, 0.0)

    def test_counts_actions(self) -> None:
        traj = [
            {"action": {"action_type": "search", "query": "test query"}},
            {"action": {"action_type": "search", "query": "another query"}},
            {"action": {"action_type": "fetch_page", "url": "http://x.com"}},
            {"action": {"action_type": "crop_image", "bbox": [0, 0, 0.5, 0.5]}},
        ]
        diag = grade_trajectory(traj)
        self.assertEqual(diag.trajectory_event_count, 4)
        self.assertEqual(diag.search_count, 2)
        self.assertEqual(diag.fetch_count, 1)
        self.assertEqual(diag.image_observation_count, 1)

    def test_detects_redundant_searches(self) -> None:
        traj = [
            {"action": {"action_type": "search", "query": "same query"}},
            {"action": {"action_type": "search", "query": "same query"}},
        ]
        diag = grade_trajectory(traj)
        self.assertEqual(diag.redundant_action_ratio, 0.5)

    def test_detects_redundant_fetches(self) -> None:
        traj = [
            {"action": {"action_type": "fetch_page", "url": "http://same.url"}},
            {"action": {"action_type": "fetch_page", "url": "http://same.url"}},
        ]
        diag = grade_trajectory(traj)
        self.assertEqual(diag.redundant_action_ratio, 0.5)

    def test_ignores_malformed_crop_bbox_for_redundancy(self) -> None:
        traj = [
            {"action": {"action_type": "crop_image", "bbox": "[0.0, 0.0, 1.0, 0.5"}},
            {"action": {"action_type": "crop_image", "bbox": [0.0, 0.0, 1.0, 0.5]}},
            {"action": {"action_type": "crop_image", "bbox": [0.0, 0.0, 1.0, 0.5]}},
        ]
        diag = grade_trajectory(traj)
        self.assertEqual(diag.image_observation_count, 3)
        self.assertAlmostEqual(diag.redundant_action_ratio, 1 / 3, places=4)


class BboxIoUTests(unittest.TestCase):
    def test_identical_bboxes(self) -> None:
        self.assertAlmostEqual(_bbox_iou([0, 0, 0.5, 0.5], [0, 0, 0.5, 0.5]), 1.0)

    def test_non_overlapping(self) -> None:
        self.assertEqual(_bbox_iou([0, 0, 0.5, 0.5], [0.6, 0.6, 1.0, 1.0]), 0.0)

    def test_partial_overlap(self) -> None:
        iou = _bbox_iou([0, 0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75])
        self.assertGreater(iou, 0.1)
        self.assertLess(iou, 1.0)


# ---------------------------------------------------------------------------
# Raw label conversion
# ---------------------------------------------------------------------------

class RawLabelTests(unittest.TestCase):
    def test_binary_yes(self) -> None:
        self.assertEqual(_raw_label_to_numeric("yes", "binary"), 1.0)

    def test_binary_no(self) -> None:
        self.assertEqual(_raw_label_to_numeric("no", "binary"), 0.0)

    def test_binary_null(self) -> None:
        self.assertIsNone(_raw_label_to_numeric("null", "binary"))

    def test_binary_partial_is_none(self) -> None:
        self.assertIsNone(_raw_label_to_numeric("partial", "binary"))

    def test_ternary_yes(self) -> None:
        self.assertEqual(_raw_label_to_numeric("yes", "ternary"), 1.0)

    def test_ternary_partial(self) -> None:
        self.assertEqual(_raw_label_to_numeric("partial", "ternary"), 0.5)

    def test_ternary_no(self) -> None:
        self.assertEqual(_raw_label_to_numeric("no", "ternary"), 0.0)

    def test_ternary_null(self) -> None:
        self.assertIsNone(_raw_label_to_numeric("null", "ternary"))


# ---------------------------------------------------------------------------
# Axis score aggregation (generic)
# ---------------------------------------------------------------------------

class AxisAggregationTests(unittest.TestCase):
    def test_explicit_requirements_all_yes(self) -> None:
        items = {
            "answers_main_question": {"raw_label": "yes"},
            "covers_requested_joint_reading_or_comparison": {"raw_label": "yes"},
            "states_requested_overall_takeaway": {"raw_label": "yes"},
            "addresses_key_requested_dimension": {"raw_label": "yes"},
            "includes_question_required_condition_or_scope": {"raw_label": "yes"},
        }
        score = _aggregate_axis_score(REQUIREMENT_ITEMS, items)
        self.assertEqual(score, 1.0)

    def test_explicit_requirements_mixed(self) -> None:
        items = {
            "answers_main_question": {"raw_label": "yes"},
            "covers_requested_joint_reading_or_comparison": {"raw_label": "no"},
            "states_requested_overall_takeaway": {"raw_label": "yes"},
            "addresses_key_requested_dimension": {"raw_label": "partial"},
            "includes_question_required_condition_or_scope": {"raw_label": "yes"},
        }
        score = _aggregate_axis_score(REQUIREMENT_ITEMS, items)
        # (1.0 + 0.0 + 1.0 + 0.5 + 1.0) / 5 = 0.7
        self.assertAlmostEqual(score, 0.7, places=4)

    def test_null_items_excluded(self) -> None:
        items = {
            "answers_main_question": {"raw_label": "yes"},
            "covers_requested_joint_reading_or_comparison": {"raw_label": "null"},
            "states_requested_overall_takeaway": {"raw_label": "yes"},
            "addresses_key_requested_dimension": {"raw_label": "null"},
            "includes_question_required_condition_or_scope": {"raw_label": "null"},
        }
        score = _aggregate_axis_score(REQUIREMENT_ITEMS, items)
        # (1.0 + 1.0) / 2 = 1.0
        self.assertEqual(score, 1.0)

    def test_all_null_returns_none(self) -> None:
        items = {k: {"raw_label": "null"} for k, _ in REQUIREMENT_ITEMS}
        score = _aggregate_axis_score(REQUIREMENT_ITEMS, items)
        self.assertIsNone(score)

    def test_synthesis_of_information_aggregation(self) -> None:
        items = {
            "combines_multiple_required_evidence_points": {"raw_label": "yes"},
            "explains_relation_between_evidence_points": {"raw_label": "partial"},
            "integrates_evidence_into_one_coherent_conclusion": {"raw_label": "yes"},
            "handles_required_tradeoff_or_qualification": {"raw_label": "no"},
            "uses_intermediate_reasoning_when_needed": {"raw_label": "yes"},
            "avoids_non_sequitur_or_disconnected_inference": {"raw_label": "yes"},
        }
        score = _aggregate_axis_score(REASONING_ITEMS, items)
        # (1.0 + 0.5 + 1.0 + 0.0 + 1.0 + 1.0) / 6 = 0.75
        self.assertAlmostEqual(score, 0.75, places=4)

    def test_exploration_zero_when_no_extension(self) -> None:
        items = {
            "adds_nontrivial_extension_beyond_direct_answer": {"raw_label": "no"},
            "extension_targets_relevant_scientific_question": {"raw_label": "yes"},
            "extension_is_supported_or_explicitly_qualified": {"raw_label": "yes"},
            "extension_adds_interpretive_value": {"raw_label": "yes"},
            "extension_identifies_limitation_or_alternative_or_open_question": {"raw_label": "yes"},
            "extension_suggests_useful_followup_action_or_experiment": {"raw_label": "yes"},
        }
        score = _aggregate_axis_score(EXPLORATION_ITEMS, items, gate_item=EXPLORATION_GATE)
        self.assertEqual(score, 0.0)

    def test_exploration_with_extension(self) -> None:
        items = {
            "adds_nontrivial_extension_beyond_direct_answer": {"raw_label": "yes"},
            "extension_targets_relevant_scientific_question": {"raw_label": "yes"},
            "extension_is_supported_or_explicitly_qualified": {"raw_label": "partial"},
            "extension_adds_interpretive_value": {"raw_label": "yes"},
            "extension_identifies_limitation_or_alternative_or_open_question": {"raw_label": "no"},
            "extension_suggests_useful_followup_action_or_experiment": {"raw_label": "partial"},
        }
        score = _aggregate_axis_score(EXPLORATION_ITEMS, items, gate_item=EXPLORATION_GATE)
        # (1.0 + 1.0 + 0.5 + 1.0 + 0.0 + 0.5) / 6 = ~0.6667
        self.assertAlmostEqual(score, 4.0 / 6, places=4)

    def test_communication_aggregation(self) -> None:
        items = {
            "has_clear_structure_and_progression": {"raw_label": "yes"},
            "uses_scientifically_precise_language": {"raw_label": "partial"},
            "is_internally_consistent": {"raw_label": "yes"},
            "is_concise_without_losing_core_content": {"raw_label": "no"},
            "distinguishes_observation_vs_interpretation_clearly": {"raw_label": "partial"},
        }
        score = _aggregate_axis_score(COMMUNICATION_ITEMS, items)
        # (1.0 + 0.5 + 1.0 + 0.0 + 0.5) / 5 = 0.6
        self.assertAlmostEqual(score, 0.6, places=4)

    def test_instruction_aggregation(self) -> None:
        items = {
            "stays_on_scope": {"raw_label": "yes"},
            "does_not_present_speculation_as_fact": {"raw_label": "yes"},
            "follows_requested_answer_style_or_constraint": {"raw_label": "partial"},
            "does_not_ignore_explicit_task_constraints": {"raw_label": "yes"},
        }
        score = _aggregate_axis_score(INSTRUCTION_ITEMS, items)
        # (1.0 + 1.0 + 0.5 + 1.0) / 4 = 0.875
        self.assertAlmostEqual(score, 0.875, places=4)


# ---------------------------------------------------------------------------
# Enrich item scores
# ---------------------------------------------------------------------------

class EnrichItemScoresTests(unittest.TestCase):
    def test_enrich_adds_numeric(self) -> None:
        raw = {
            "answers_main_question": {"raw_label": "yes"},
            "covers_requested_joint_reading_or_comparison": {"raw_label": "null"},
        }
        enriched = _enrich_item_scores(raw, REQUIREMENT_ITEMS[:2])
        self.assertEqual(enriched["answers_main_question"]["numeric_score"], 1.0)
        self.assertIsNone(enriched["covers_requested_joint_reading_or_comparison"]["numeric_score"])

    def test_enrich_handles_missing_items(self) -> None:
        raw = {"answers_main_question": {"raw_label": "yes"}}
        enriched = _enrich_item_scores(raw, REQUIREMENT_ITEMS)
        self.assertEqual(len(enriched), len(REQUIREMENT_ITEMS))
        self.assertEqual(enriched["answers_main_question"]["raw_label"], "yes")
        self.assertEqual(enriched["includes_question_required_condition_or_scope"]["raw_label"], "")
        self.assertIsNone(enriched["includes_question_required_condition_or_scope"]["numeric_score"])


# ---------------------------------------------------------------------------
# Correctness Judge
# ---------------------------------------------------------------------------

class CorrectnessJudgeTests(unittest.TestCase):
    def test_build_input_ready(self) -> None:
        sample = _make_sample(standard_answer="Full canonical answer.")
        status, payload = build_correctness_judge_input(sample, "Final claim text is correct.")
        self.assertEqual(status, "ready")
        self.assertIn("question", payload)
        self.assertIn("gold_standard_answer", payload)
        self.assertEqual(payload["gold_standard_answer"], "Full canonical answer.")
        self.assertIn("answer_text", payload)
        # Should NOT include evidence or intermediate claims
        self.assertNotIn("required_evidence_nodes", payload)
        self.assertNotIn("required_intermediate_claims", payload)

    def test_build_input_not_run_no_answer(self) -> None:
        sample = _make_sample()
        status, payload = build_correctness_judge_input(sample, "")
        self.assertEqual(status, "not_run")
        self.assertEqual(payload, {})

    def test_final_claim_correct_all_yes(self) -> None:
        items = {
            "gives_final_conclusion_to_question": {"raw_label": "yes"},
            "matches_gold_final_claim": {"raw_label": "yes"},
            "preserves_direction_polarity_comparison": {"raw_label": "yes"},
            "does_not_make_materially_conflicting_conclusion": {"raw_label": "yes"},
        }
        self.assertTrue(_compute_final_claim_correct(items))

    def test_final_claim_correct_with_null(self) -> None:
        """When some items are null, only yes/no matters."""
        items = {
            "gives_final_conclusion_to_question": {"raw_label": "yes"},
            "matches_gold_final_claim": {"raw_label": "yes"},
            "preserves_direction_polarity_comparison": {"raw_label": "null"},
            "does_not_make_materially_conflicting_conclusion": {"raw_label": "yes"},
        }
        self.assertTrue(_compute_final_claim_correct(items))

    def test_final_claim_correct_any_no(self) -> None:
        items = {
            "gives_final_conclusion_to_question": {"raw_label": "yes"},
            "matches_gold_final_claim": {"raw_label": "no"},
            "preserves_direction_polarity_comparison": {"raw_label": "yes"},
            "does_not_make_materially_conflicting_conclusion": {"raw_label": "yes"},
        }
        self.assertFalse(_compute_final_claim_correct(items))

    def test_final_claim_correct_all_null(self) -> None:
        items = {k: {"raw_label": "null"} for k, _ in CORRECTNESS_ITEMS}
        self.assertIsNone(_compute_final_claim_correct(items))


# ---------------------------------------------------------------------------
# Correctness is_correct binding
# ---------------------------------------------------------------------------

class CorrectnessBindingTests(unittest.TestCase):
    def test_is_correct_true_when_correctness_judge_says_correct(self) -> None:
        """is_correct should be True when correctness judge returns correct."""
        items = {
            "gives_final_conclusion_to_question": {"raw_label": "yes"},
            "matches_gold_final_claim": {"raw_label": "yes"},
            "preserves_direction_polarity_comparison": {"raw_label": "yes"},
            "does_not_make_materially_conflicting_conclusion": {"raw_label": "yes"},
        }
        self.assertTrue(_compute_final_claim_correct(items))

    def test_is_correct_false_when_wrong(self) -> None:
        """is_correct should be False when correctness judge returns false."""
        items = {
            "gives_final_conclusion_to_question": {"raw_label": "yes"},
            "matches_gold_final_claim": {"raw_label": "no"},
            "preserves_direction_polarity_comparison": {"raw_label": "yes"},
            "does_not_make_materially_conflicting_conclusion": {"raw_label": "yes"},
        }
        self.assertFalse(_compute_final_claim_correct(items))

    def test_is_correct_false_when_no_answer(self) -> None:
        """Without final answer, is_correct should be False (enforced in runner)."""
        rule = RuleDiagnostics(
            has_final_answer=False,
            format_valid=False,
            required_reference_coverage=1.0,
            matched_reference_ids=[],
            missing_reference_ids=[],
            has_required_intermediate_claims=False,
            has_judgeable_tool_actions=False,
        )
        # Runner logic: no answer → is_correct = False
        self.assertFalse(rule.has_final_answer)


# ---------------------------------------------------------------------------
# Axis judge input tests
# ---------------------------------------------------------------------------

class AxisJudgeInputTests(unittest.TestCase):
    def test_requirement_judge_input_ready(self) -> None:
        sample = _make_sample()
        status, payload = build_requirement_judge_input(sample, "Answer.")
        self.assertEqual(status, "ready")
        self.assertIn("hints", payload)
        self.assertIn("requires_joint_reading_or_comparison", payload["hints"])

    def test_requirement_judge_input_not_run(self) -> None:
        sample = _make_sample()
        status, payload = build_requirement_judge_input(sample, "")
        self.assertEqual(status, "not_run")

    def test_reasoning_judge_input_ready(self) -> None:
        sample = _make_sample()
        status, payload = build_reasoning_judge_input(sample, "Answer.")
        self.assertEqual(status, "ready")
        self.assertIn("hints", payload)
        self.assertEqual(payload["hints"]["required_evidence_count"], 1)

    def test_communication_judge_input_ready(self) -> None:
        sample = _make_sample()
        status, payload = build_communication_judge_input(sample, "Answer.")
        self.assertEqual(status, "ready")

    def test_instruction_judge_input_ready(self) -> None:
        sample = _make_sample()
        status, payload = build_instruction_judge_input(sample, "Answer.")
        self.assertEqual(status, "ready")
        self.assertIn("hints", payload)
        self.assertIn("explicit_constraints", payload["hints"])

    def test_exploration_judge_input_ready(self) -> None:
        sample = _make_sample()
        status, payload = build_exploration_judge_input(sample, "Answer.")
        self.assertEqual(status, "ready")


# ---------------------------------------------------------------------------
# use_of_references derivation
# ---------------------------------------------------------------------------

class UseOfReferencesTests(unittest.TestCase):
    def test_from_evidence_when_evidence_present(self) -> None:
        score = _compute_use_of_references(
            required_evidence_nodes=["evidence_a"],
            required_reference_ids=["image_1"],
            witness_evidence_coverage=0.75,
            required_reference_coverage=1.0,
        )
        self.assertEqual(score, 0.75)

    def test_from_reference_when_no_evidence(self) -> None:
        score = _compute_use_of_references(
            required_evidence_nodes=[],
            required_reference_ids=["image_1"],
            witness_evidence_coverage=None,
            required_reference_coverage=0.5,
        )
        self.assertEqual(score, 0.5)

    def test_null_when_neither(self) -> None:
        score = _compute_use_of_references(
            required_evidence_nodes=[],
            required_reference_ids=[],
            witness_evidence_coverage=None,
            required_reference_coverage=1.0,
        )
        self.assertIsNone(score)


# ---------------------------------------------------------------------------
# Tool-use judge
# ---------------------------------------------------------------------------

class ToolUseJudgeTests(unittest.TestCase):
    def test_extract_judgeable_actions(self) -> None:
        traj = [
            {"action": {"action_type": "search", "query": "q1"}},
            {"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}},
            {"action": {"action_type": "submit_final_answer"}},
            {"action": {"action_type": "fetch_page", "url": "http://x.com"}},
        ]
        judgeable = _extract_judgeable_actions(traj)
        self.assertEqual(len(judgeable), 3)
        action_types = [a["action_type"] for a in judgeable]
        self.assertNotIn("submit_final_answer", action_types)

    def test_extract_empty(self) -> None:
        self.assertEqual(len(_extract_judgeable_actions([])), 0)

    def test_build_input_no_judgeable(self) -> None:
        sample = _make_sample()
        result = build_tool_use_judge_input(
            sample, "Answer.",
            trajectory=[{"action": {"action_type": "submit_final_answer"}}],
        )
        self.assertIsNone(result)

    def test_build_input_with_judgeable(self) -> None:
        sample = _make_sample()
        result = build_tool_use_judge_input(
            sample, "Answer.",
            trajectory=[
                {"action": {"action_type": "search", "query": "q"}},
            ],
        )
        self.assertIsNotNone(result)
        self.assertEqual(len(result.judgeable_actions), 1)

    def test_aggregate_tool_use_output(self) -> None:
        judge_output = {
            "judged_steps": [
                {
                    "step_index": 0,
                    "closes_real_evidence_gap": {"raw_label": "yes"},
                    "action_type_is_appropriate_for_gap": {"raw_label": "yes"},
                    "non_redundant": {"raw_label": "yes"},
                    "later_used_in_reasoning_or_answer": {"raw_label": "partial"},
                },
                {
                    "step_index": 1,
                    "closes_real_evidence_gap": {"raw_label": "no"},
                    "action_type_is_appropriate_for_gap": {"raw_label": "yes"},
                    "non_redundant": {"raw_label": "no"},
                    "later_used_in_reasoning_or_answer": {"raw_label": "no"},
                },
            ],
        }
        result = _aggregate_tool_use_judge_output(judge_output, 2)
        self.assertEqual(result.judged_tool_action_count, 2)
        # Step 0: (1.0 + 1.0 + 1.0 + 0.5) / 4 = 0.875
        # Step 1: (0.0 + 1.0 + 0.0 + 0.0) / 4 = 0.25
        # useful_score_sum = 1.125
        self.assertAlmostEqual(result.useful_score_sum, 1.125, places=4)
        # tool_use_quality = 1.125 / 2 = 0.5625
        self.assertAlmostEqual(result.tool_use_quality, 0.5625, places=4)

    def test_aggregate_empty_steps(self) -> None:
        result = _aggregate_tool_use_judge_output({"judged_steps": []}, 0)
        self.assertEqual(result.judged_tool_action_count, 0)
        self.assertEqual(result.useful_score_sum, 0.0)
        self.assertIsNone(result.tool_use_quality)

    def test_aggregate_with_null_items(self) -> None:
        judge_output = {
            "judged_steps": [
                {
                    "step_index": 0,
                    "closes_real_evidence_gap": {"raw_label": "yes"},
                    "action_type_is_appropriate_for_gap": {"raw_label": "null"},
                    "non_redundant": {"raw_label": "yes"},
                    "later_used_in_reasoning_or_answer": {"raw_label": "null"},
                },
            ],
        }
        result = _aggregate_tool_use_judge_output(judge_output, 1)
        # Only non-null items: yes(1.0) + yes(1.0) / 2 = 1.0
        self.assertAlmostEqual(result.tool_use_quality, 1.0, places=4)


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------

class FailureModeTests(unittest.TestCase):
    def test_no_failures_clean_run(self) -> None:
        sample = _make_sample()
        answer = "Figure 1 shows Evidence statement about the figure which leads to Final claim text."
        rule = grade_deterministic(sample, answer, setting="full_agent",
                                   trajectory=[{"action": {"action_type": "search", "query": "q"}}])
        graph = grade_graph(sample, answer)
        modes = detect_failure_modes(rule, graph, is_correct=True, setting="full_agent")
        self.assertEqual(modes, [])

    def test_detects_missing_answer(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "", setting="direct_vision")
        graph = grade_graph(sample, "")
        modes = detect_failure_modes(rule, graph, is_correct=False, setting="direct_vision")
        self.assertIn("no_final_answer", modes)

    def test_detects_incorrect_final_claim(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "Some answer.", setting="direct_vision")
        graph = grade_graph(sample, "Some answer.")
        modes = detect_failure_modes(rule, graph, is_correct=False, setting="direct_vision")
        self.assertIn("incorrect_final_claim", modes)

    def test_detects_correctness_judge_not_available(self) -> None:
        sample = _make_sample()
        rule = grade_deterministic(sample, "Some answer.", setting="direct_vision")
        graph = grade_graph(sample, "Some answer.")
        modes = detect_failure_modes(rule, graph, is_correct=None, setting="direct_vision")
        self.assertIn("correctness_judge_not_available", modes)

    def test_no_final_claim_not_stated_in_modes(self) -> None:
        """final_claim_not_stated should no longer appear in failure modes."""
        sample = _make_sample()
        rule = grade_deterministic(sample, "Generic answer.", setting="direct_vision")
        graph = grade_graph(sample, "Generic answer.")
        modes = detect_failure_modes(rule, graph, is_correct=False, setting="direct_vision")
        self.assertNotIn("final_claim_not_stated", modes)

    def test_no_unsupported_final_claim_in_modes(self) -> None:
        """unsupported_final_claim should no longer appear in failure modes."""
        sample = _make_sample()
        rule = grade_deterministic(sample, "Final claim text but no evidence.", setting="direct_vision")
        graph = grade_graph(sample, "Final claim text but no evidence.")
        modes = detect_failure_modes(rule, graph, is_correct=False, setting="direct_vision")
        self.assertNotIn("unsupported_final_claim", modes)


# ---------------------------------------------------------------------------
# Capability Heads
# ---------------------------------------------------------------------------

class CapabilityHeadsTests(unittest.TestCase):
    def _make_rule(self, **overrides: object) -> RuleDiagnostics:
        defaults = {
            "has_final_answer": True,
            "format_valid": True,
            "required_reference_coverage": 1.0,
            "matched_reference_ids": ["image_1"],
            "missing_reference_ids": [],
            "has_required_intermediate_claims": True,
            "has_judgeable_tool_actions": True,
        }
        defaults.update(overrides)
        return RuleDiagnostics(**defaults)

    def _make_graph(self, **overrides: object) -> GraphJudgeResult:
        defaults = {
            "witness_evidence_coverage": 1.0,
            "intermediate_claim_coverage": 1.0,
            "matched_evidence_node_ids": ["evidence_a"],
            "missing_evidence_node_ids": [],
            "matched_intermediate_claim_node_ids": ["claim_mid"],
            "missing_intermediate_claim_node_ids": [],
        }
        defaults.update(overrides)
        return GraphJudgeResult(**defaults)

    def _make_axis_scores(self, **overrides: float | None) -> dict[str, float | None]:
        axes: dict[str, float | None] = {
            "use_of_references": 0.8,
            "explicit_requirements": 0.8,
            "synthesis_of_information": 0.6,
            "communication_quality": 0.85,
            "instruction_following": 0.9,
            "extra_exploration_quality": 0.25,
        }
        axes.update(overrides)
        return axes

    def _make_tool_use(self, tool_use_quality: float = 0.7) -> ToolUseJudgeResult:
        return ToolUseJudgeResult(
            judged_steps=[],
            judged_tool_action_count=2,
            useful_score_sum=1.4,
            tool_use_quality=tool_use_quality,
        )

    def test_five_heads_no_answer_correctness(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        axis_scores = self._make_axis_scores()
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=tool,
        )
        self.assertIsInstance(cap, CapabilityScores)
        self.assertIsNotNone(cap.figure_grounding)
        self.assertIsNotNone(cap.scientific_reasoning)
        self.assertIsNotNone(cap.report_quality)
        self.assertIsNotNone(cap.tool_use_quality)
        self.assertIsNotNone(cap.extra_exploration)
        # answer_correctness should not exist
        self.assertFalse(hasattr(cap, "answer_correctness"))

    def test_figure_grounding_equals_use_of_references(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        axis_scores = self._make_axis_scores(use_of_references=0.6)
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=tool,
        )
        self.assertEqual(cap.figure_grounding, 0.6)

    def test_scientific_reasoning_null_when_no_intermediate_claims(self) -> None:
        rule = self._make_rule(has_required_intermediate_claims=False)
        graph = self._make_graph()
        axis_scores = self._make_axis_scores()
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=tool,
        )
        self.assertIsNone(cap.scientific_reasoning)

    def test_scientific_reasoning_with_intermediate_claims(self) -> None:
        rule = self._make_rule(has_required_intermediate_claims=True)
        graph = self._make_graph(intermediate_claim_coverage=0.5)
        axis_scores = self._make_axis_scores(synthesis_of_information=0.8)
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=tool,
        )
        # 0.7 * 0.5 + 0.3 * 0.8 = 0.35 + 0.24 = 0.59
        self.assertAlmostEqual(cap.scientific_reasoning, 0.59, places=4)

    def test_report_quality_three_axis_mean(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        axis_scores = self._make_axis_scores(
            explicit_requirements=0.8,
            communication_quality=0.6,
            instruction_following=0.7,
        )
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=tool,
        )
        # mean(0.8, 0.6, 0.7) = 0.7
        self.assertAlmostEqual(cap.report_quality, 0.7, places=4)

    def test_report_quality_none_when_no_axis_scores(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores={},
            tool_use_result=tool,
        )
        self.assertIsNone(cap.report_quality)

    def test_tool_use_quality_from_judge(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        axis_scores = self._make_axis_scores()
        tool = self._make_tool_use(tool_use_quality=0.625)

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=tool,
        )
        self.assertEqual(cap.tool_use_quality, 0.625)

    def test_tool_use_quality_none_when_no_result(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        axis_scores = self._make_axis_scores()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=None,
        )
        self.assertIsNone(cap.tool_use_quality)

    def test_extra_exploration_equals_axis_score(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        axis_scores = self._make_axis_scores(extra_exploration_quality=0.25)
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores=axis_scores,
            tool_use_result=tool,
        )
        self.assertEqual(cap.extra_exploration, 0.25)

    def test_extra_exploration_none_when_not_in_axes(self) -> None:
        rule = self._make_rule()
        graph = self._make_graph()
        tool = self._make_tool_use()

        cap = compute_capability_scores(
            rule=rule,
            graph=graph,
            axis_scores={},
            tool_use_result=tool,
        )
        self.assertIsNone(cap.extra_exploration)


class CapabilityHelpersTests(unittest.TestCase):
    def test_bounded_mean_all_present(self) -> None:
        self.assertAlmostEqual(_bounded_mean([0.5, 0.7, 0.9]), 0.7, places=4)

    def test_bounded_mean_with_none(self) -> None:
        self.assertAlmostEqual(_bounded_mean([0.5, None, 0.9]), 0.7, places=4)

    def test_bounded_mean_all_none(self) -> None:
        self.assertIsNone(_bounded_mean([None, None]))

    def test_bounded_mean_empty(self) -> None:
        self.assertIsNone(_bounded_mean([]))

    def test_bounded_mean_clamped(self) -> None:
        self.assertAlmostEqual(_bounded_mean([1.5, 0.5]), 1.0, places=4)
        self.assertAlmostEqual(_bounded_mean([-0.5, 0.5]), 0.0, places=4)
