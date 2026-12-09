from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scimmr.evaluation.core.evaluation_runner import run_evaluation, run_evaluation_from_run_dir
from scimmr.evaluation.core.evaluation_schemas import CorrectnessJudgeResult, GraphJudgeResult


def _minimal_qa_payload(candidate_id: str = "root") -> dict:
    return {
        "article_id": "paper-1",
        "selected_reference_ids": ["image_1"],
        "subgraph": {
            "nodes": [
                {"id": "image_1", "type": "figure_ref", "label": "Fig 1", "attributes": {"citation": "Figure 1"}},
                {"id": "evidence_a", "type": "evidence", "label": "The figure shows a clear upward trend."},
                {"id": "claim_final", "type": "claim", "label": "The trend is significant."},
            ],
            "edges": [],
        },
        "gold_derivation": {
            "witness_node_ids": ["image_1", "evidence_a", "claim_final"],
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_final",
                "preferred_claim_label": "The trend is significant.",
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_statement": "The figure shows a clear upward trend.",
                        "source_reference_ids": ["image_1"],
                        "dependency_step_ids": [],
                    },
                    {
                        "step": 2,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_final",
                        "derived_statement": "The trend is significant.",
                        "source_node_ids": ["evidence_a"],
                        "dependency_step_ids": [1],
                    },
                ],
            },
        },
        "llm_question_planner": {
            "transition_bridges": [],
        },
        "llm_question": {"question": "What trend does the figure show?"},
        "candidate_id": candidate_id,
    }


class EvaluationRunnerTests(unittest.TestCase):
    def test_accuracy_coverage_profile_skips_axis_and_tool_judges(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_dir = tmp / "qa" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_path = qa_dir / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload(candidate_id="candidate_01")), encoding="utf-8")
            run_dir = tmp / "run"
            record_dir = run_dir / "candidate_01"
            record_dir.mkdir(parents=True)
            (record_dir / "run_record.json").write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "qa_json": str(qa_path),
                        "direct_answer": "The trend is upward and significant.",
                        "agentic": {
                            "final_answer": {"text": "The trend is upward and significant."},
                            "trajectory": [{"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            graph_result = GraphJudgeResult(
                witness_evidence_coverage=1.0,
                intermediate_claim_coverage=None,
                matched_evidence_node_ids=["evidence_a"],
            )
            correctness_result = CorrectnessJudgeResult(
                final_claim_correct=True,
                item_scores={},
                judge_rationale="correct",
                judge_metadata={},
            )
            with (
                patch(
                    "scimmr.evaluation.core.evaluation_runner.grade_graph_with_llm",
                    return_value=(graph_result, []),
                ) as graph_mock,
                patch(
                    "scimmr.evaluation.core.evaluation_runner.run_correctness_judge",
                    return_value=correctness_result,
                ) as correctness_mock,
                patch("scimmr.evaluation.core.evaluation_runner._run_axis_judge") as axis_mock,
                patch("scimmr.evaluation.core.evaluation_runner.grade_tool_use_with_llm") as tool_mock,
            ):
                aggregate = run_evaluation_from_run_dir(
                    run_dir=run_dir,
                    out_dir=tmp / "eval",
                    judge_model="judge-model",
                    judge_base_url="http://example.test/v1",
                    judge_profile="accuracy-coverage",
                )

        self.assertEqual(aggregate.overall_sample_count, 1)
        self.assertEqual(graph_mock.call_count, 2)
        self.assertEqual(correctness_mock.call_count, 2)
        axis_mock.assert_not_called()
        tool_mock.assert_not_called()

    def test_e2e_with_minimal_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # QA file
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")

            # Manifest
            manifest = [{
                "qa_json_path": str(qa_path),
                "candidate_id": "root",
                "sample_id": "paper-1:root",
                "include_reason": "test",
                "expected_depth_bucket": "shallow_derivation",
                "expected_support_openness": "closed",
                "manual_review_status": "pending_review",
            }]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            # Batch output
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            summary = {
                "outputs": [{
                    "candidate_id": "root",
                    "output": str(batch_dir / "root_answers.json"),
                }]
            }
            (batch_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            answer_record = {
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows an upward trend, which is significant.",
                "direct_token_usage": {
                    "total": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                    "call_count": 1,
                    "usage_available_call_count": 1,
                    "usage_missing_call_count": 0,
                    "by_agent": {},
                    "by_model": {},
                    "calls": [],
                },
                "agentic": {
                    "run_dir": str(batch_dir / "root" / "agentic_run"),
                    "final_answer": {"text": "Based on Figure 1, the trend is clearly upward and significant."},
                    "trajectory": [
                        {"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}},
                        {"action": {"action_type": "search", "query": "trend analysis"}},
                    ],
                    "token_usage": {
                        "total": {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28},
                        "call_count": 3,
                        "usage_available_call_count": 3,
                        "usage_missing_call_count": 0,
                        "by_agent": {},
                        "by_model": {},
                        "calls": [],
                    },
                },
            }
            (batch_dir / "root_answers.json").write_text(json.dumps(answer_record), encoding="utf-8")

            # Agentic run directory
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "run_summary.json").write_text(json.dumps({
                "task_id": "paper-1:root",
                "status": "completed",
                "turn_index": 2,
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({
                    "turn_index": 1,
                    "timestamp": "2026-05-12T00:00:00+00:00",
                    "action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]},
                    "observation": {"ok": True, "message": "image cropped successfully"},
                    "state_summary": {"turn_index": 1, "status": "in_progress", "has_final_answer": False},
                }) + "\n" +
                json.dumps({
                    "turn_index": 2,
                    "timestamp": "2026-05-12T00:00:01+00:00",
                    "action": {"action_type": "search", "query": "trend analysis"},
                    "observation": {"ok": True, "message": "search returned 1 result"},
                    "state_summary": {"turn_index": 2, "status": "in_progress", "has_final_answer": False},
                }) + "\n",
                encoding="utf-8",
            )

            # Out dir for evaluation
            out_dir = tmp / "eval_out"

            # Run evaluation
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
                max_agent_turns=12,
            )

            # Verify aggregate
            self.assertEqual(aggregate.overall_sample_count, 1)
            self.assertEqual(aggregate.setting_summaries["direct_vision"]["total_samples"], 1)
            self.assertEqual(aggregate.setting_summaries["full_agent"]["total_samples"], 1)

            # Verify output files exist
            eval_dir = out_dir / "evaluation"
            self.assertTrue((eval_dir / "samples.jsonl").is_file())
            self.assertTrue((eval_dir / "results.jsonl").is_file())
            self.assertTrue((eval_dir / "results.json").is_file())
            self.assertTrue((eval_dir / "aggregate_summary.json").is_file())
            self.assertTrue((eval_dir / "review_queue.json").is_file())
            self.assertTrue((eval_dir / "case_study_candidates.json").is_file())

            # Verify results content
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            settings = {r["setting"] for r in results}
            self.assertIn("direct_vision", settings)
            self.assertIn("full_agent", settings)
            full_result = next(r for r in results if r["setting"] == "full_agent")
            # New structure: llm_judge contains split judges + axis_scores
            self.assertIn("llm_judge", full_result)
            self.assertIn("graph", full_result["llm_judge"])
            self.assertIn("correctness", full_result["llm_judge"])
            self.assertIn("axis_scores", full_result["llm_judge"])
            # No more llm_judge.answer
            self.assertNotIn("answer", full_result["llm_judge"])
            # axis_scores has 6 axes
            axis_scores = full_result["llm_judge"]["axis_scores"]
            for ax in ["use_of_references", "explicit_requirements", "synthesis_of_information",
                        "communication_quality", "instruction_following", "extra_exploration_quality"]:
                self.assertIn(ax, axis_scores, f"Missing axis: {ax}")
            self.assertNotIn("answer_correctness", axis_scores)
            self.assertNotIn("tool_use_quality", axis_scores)
            self.assertIn("is_correct", full_result)
            self.assertIn("rule", full_result)
            self.assertIn("capability_scores", full_result)
            self.assertIn("token_usage", full_result)
            self.assertEqual(full_result["token_usage"]["run"]["total"]["total_tokens"], 28)
            direct_result = next(r for r in results if r["setting"] == "direct_vision")
            self.assertEqual(direct_result["token_usage"]["run"]["total"]["total_tokens"], 15)
            self.assertIn("token_usage_summary", aggregate.to_dict())
            self.assertEqual(
                aggregate.token_usage_summary["by_setting"]["full_agent"]["total"]["total_tokens"],
                28,
            )

    def test_run_evaluation_from_run_dir_supports_structured_run_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_dir = tmp / "qa" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_path = qa_dir / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload(candidate_id="candidate_01")), encoding="utf-8")

            run_dir = tmp / "run"
            run_candidate_dir = run_dir / "candidate_01"
            run_candidate_dir.mkdir(parents=True)
            (run_candidate_dir / "run_record.json").write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "qa_json": str(qa_path),
                        "direct_answer": "Figure 1 shows an upward trend.",
                        "direct_token_usage": {
                            "total": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                            "call_count": 1,
                            "usage_available_call_count": 1,
                            "usage_missing_call_count": 0,
                            "by_agent": {},
                            "by_model": {},
                            "calls": [],
                        },
                        "agentic": {
                            "run_dir": str(run_candidate_dir / "agentic_run"),
                            "final_answer": {"text": "The trend is upward."},
                            "trajectory": [],
                            "token_usage": {
                                "total": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                                "call_count": 1,
                                "usage_available_call_count": 1,
                                "usage_missing_call_count": 0,
                                "by_agent": {},
                                "by_model": {},
                                "calls": [],
                            },
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            agentic_run_dir = run_candidate_dir / "agentic_run"
            agentic_run_dir.mkdir(parents=True, exist_ok=True)
            (agentic_run_dir / "run_summary.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            (agentic_run_dir / "trajectory.jsonl").write_text("", encoding="utf-8")

            out_dir = tmp / "eval"
            aggregate = run_evaluation_from_run_dir(
                run_dir=str(run_dir),
                out_dir=str(out_dir),
                judge_model="",
                judge_base_url="",
            )

            self.assertEqual(aggregate.overall_sample_count, 1)
            self.assertTrue((out_dir / "aggregate_summary.json").is_file())
            self.assertTrue((out_dir / "candidate_01" / "direct_vision.json").is_file())
            self.assertTrue((out_dir / "candidate_01" / "full_agent.json").is_file())

    def test_run_evaluation_from_run_dir_includes_records_missing_from_article_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            run_dir = tmp / "run"
            summary_outputs = []

            for candidate_id in ["candidate_01", "candidate_02"]:
                qa_dir = tmp / "qa" / candidate_id
                qa_dir.mkdir(parents=True)
                qa_path = qa_dir / "multihop_qa_output.json"
                qa_path.write_text(json.dumps(_minimal_qa_payload(candidate_id=candidate_id)), encoding="utf-8")

                run_candidate_dir = run_dir / candidate_id
                run_candidate_dir.mkdir(parents=True)
                record_path = run_candidate_dir / "run_record.json"
                record_path.write_text(
                    json.dumps(
                        {
                            "candidate_id": candidate_id,
                            "qa_json": str(qa_path),
                            "direct_answer": f"{candidate_id} says Figure 1 shows an upward trend.",
                            "direct_token_usage": {
                                "total": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                                "call_count": 1,
                                "usage_available_call_count": 1,
                                "usage_missing_call_count": 0,
                                "by_agent": {},
                                "by_model": {},
                                "calls": [],
                            },
                            "direct_only": True,
                            "agentic_skipped": True,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                if candidate_id == "candidate_02":
                    summary_outputs.append(
                        {
                            "candidate_id": candidate_id,
                            "qa_json": str(qa_path),
                            "output": str(record_path),
                        }
                    )

            (run_dir / "summary.json").write_text(json.dumps({"outputs": summary_outputs}), encoding="utf-8")

            out_dir = tmp / "eval"
            aggregate = run_evaluation_from_run_dir(
                run_dir=str(run_dir),
                out_dir=str(out_dir),
                include_full=False,
                judge_model="",
                judge_base_url="",
            )

            self.assertEqual(aggregate.overall_sample_count, 2)
            self.assertEqual(aggregate.setting_summaries["direct_vision"]["total_samples"], 2)

    def test_handles_missing_batch_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")

            manifest = [{
                "qa_json_path": str(qa_path),
                "candidate_id": "root",
                "sample_id": "paper-1:root",
                "include_reason": "test",
                "expected_depth_bucket": "shallow_derivation",
                "expected_support_openness": "closed",
                "manual_review_status": "pending_review",
            }]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            (batch_dir / "summary.json").write_text(json.dumps({"outputs": []}), encoding="utf-8")

            out_dir = tmp / "eval_out"
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )

            self.assertEqual(aggregate.overall_sample_count, 0)
            self.assertGreater(len(aggregate.review_sample_ids), 0)

    def test_evaluation_results_include_run_and_evaluation_token_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "direct_token_usage": {
                    "total": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
                    "call_count": 1,
                    "usage_available_call_count": 1,
                    "usage_missing_call_count": 0,
                    "by_agent": {},
                    "by_model": {},
                    "calls": [],
                },
                "agentic": {
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                    "token_usage": {
                        "total": {"input_tokens": 9, "output_tokens": 3, "total_tokens": 12},
                        "call_count": 2,
                        "usage_available_call_count": 2,
                        "usage_missing_call_count": 0,
                        "by_agent": {},
                        "by_model": {},
                        "calls": [],
                    },
                },
            }), encoding="utf-8")

            out_dir = tmp / "eval_out"
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )

            results = json.loads((out_dir / "evaluation" / "results.json").read_text(encoding="utf-8"))
            direct_result = next(r for r in results if r["setting"] == "direct_vision")
            full_result = next(r for r in results if r["setting"] == "full_agent")

            self.assertEqual(direct_result["token_usage"]["run"]["total"]["total_tokens"], 6)
            self.assertIn("evaluation", direct_result["token_usage"])
            self.assertIn("overall", direct_result["token_usage"])
            self.assertEqual(full_result["token_usage"]["run"]["total"]["total_tokens"], 12)
            self.assertIn("evaluation", full_result["token_usage"])
            self.assertIn("overall", full_result["token_usage"])
            self.assertIn("token_usage_summary", aggregate.to_dict())
            self.assertEqual(
                aggregate.token_usage_summary["by_setting"]["direct_vision"]["total"]["total_tokens"],
                6,
            )
            self.assertEqual(
                aggregate.token_usage_summary["by_setting"]["full_agent"]["total"]["total_tokens"],
                12,
            )

    def test_evaluation_result_llm_judge_answer_not_present(self) -> None:
        """llm_judge should NOT have 'answer' key — replaced by split judges."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(batch_dir / "root_answers.json")}]
            }), encoding="utf-8")
            # Empty answer
            (batch_dir / "root_answers.json").write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "",
                "agentic": {},
            }), encoding="utf-8")
            out_dir = tmp / "eval_out"
            run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            eval_dir = out_dir / "evaluation"
            results = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            for r in results:
                self.assertNotIn("answer", r["llm_judge"],
                    f"llm_judge should not have 'answer' key, got keys: {list(r['llm_judge'].keys())}")
                # should have axis_scores even without judge
                self.assertIn("axis_scores", r["llm_judge"])

    def test_old_ref_ids_are_rejected_in_evaluation(self) -> None:
        """Old ref_* QA samples should be queued for review, not silently evaluated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            payload = _minimal_qa_payload()
            payload["selected_reference_ids"] = ["ref_001"]
            payload["subgraph"]["nodes"][0]["id"] = "ref_001"
            payload["gold_derivation"]["witness_node_ids"] = ["ref_001", "evidence_a", "claim_final"]
            payload["gold_derivation"]["preferred_claim_execution_plan"]["steps"][0]["source_reference_ids"] = ["ref_001"]
            qa_path.write_text(json.dumps(payload), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            (batch_dir / "summary.json").write_text(json.dumps({"outputs": []}), encoding="utf-8")
            out_dir = tmp / "eval_out"
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            review_lines = (out_dir / "evaluation" / "review_queue.json").read_text(encoding="utf-8").splitlines()
            review_entries = [json.loads(line) for line in review_lines if line.strip()]
            review_reasons = [r.get("reason") for r in review_entries]
            self.assertIn("invalid_qa_reference_contract", review_reasons)
            self.assertEqual(aggregate.overall_sample_count, 0)

    def test_aggregate_summary_includes_correct_rate_and_axes(self) -> None:
        """Aggregate summary must include correct_rate and mean_axis_scores."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {"final_answer": {"text": "Based on Figure 1, the trend is significant."}},
            }), encoding="utf-8")
            out_dir = tmp / "eval_out"
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            self.assertIn("correct_rate", aggregate.to_dict())
            self.assertIn("mean_axis_scores", aggregate.to_dict())
            self.assertIn("direct_vision", aggregate.correct_rate)
            self.assertIn("full_agent", aggregate.correct_rate)
            self.assertIn("shallow_derivation", aggregate.derivation_depth_summary)

    def test_capability_scores_in_results(self) -> None:
        """results.jsonl entries must include capability_scores."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {
                    "run_dir": str(run_dir),
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp / "eval_out"
            run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            eval_dir = out_dir / "evaluation"
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for r in results:
                self.assertIn("capability_scores", r, f"Missing capability_scores in {r['setting']}")
                cap = r["capability_scores"]
                self.assertIn("figure_grounding", cap)
                self.assertIn("scientific_reasoning", cap)
                self.assertIn("report_quality", cap)
                self.assertIn("tool_use_quality", cap)
                self.assertIn("extra_exploration", cap)
                self.assertNotIn("answer_correctness", cap)

    def test_aggregate_has_capability_fields(self) -> None:
        """aggregate_summary.json must include capability summary fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {
                    "run_dir": str(run_dir),
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp / "eval_out"
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            agg_dict = aggregate.to_dict()
            self.assertIn("capability_summary", agg_dict)
            self.assertIn("capability_depth_summary", agg_dict)
            self.assertIn("capability_delta_summary", agg_dict)
            self.assertIn("direct_vision", aggregate.capability_summary)
            self.assertIn("full_agent", aggregate.capability_summary)
            self.assertIn("shallow_derivation", aggregate.capability_depth_summary)

    def test_depth_bucket_has_capability_heads(self) -> None:
        """Capability depth summary must contain all 5 heads per setting per depth."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {
                    "run_dir": str(run_dir),
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp / "eval_out"
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            for depth, depth_data in aggregate.capability_depth_summary.items():
                for setting in ["direct_vision", "full_agent"]:
                    self.assertIn(setting, depth_data)
                    means = depth_data[setting]["mean_capability_scores"]
                    for head in ["figure_grounding", "scientific_reasoning",
                                  "report_quality", "tool_use_quality",
                                  "extra_exploration"]:
                        self.assertIn(head, means, f"Missing {head} in {depth}/{setting}")

    def test_capability_partial_without_judge(self) -> None:
        """figure_grounding exists even when judge not run; scientific_reasoning is None
        when no intermediate claims."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {
                    "run_dir": str(run_dir),
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp / "eval_out"
            run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            eval_dir = out_dir / "evaluation"
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for r in results:
                cap = r["capability_scores"]
                self.assertIsNotNone(cap["figure_grounding"],
                    f"figure_grounding should not be None for {r['setting']}")
                self.assertIsNone(cap["scientific_reasoning"],
                    f"scientific_reasoning should be None (no intermediate claims) for {r['setting']}")

    def test_report_quality_none_without_judge(self) -> None:
        """report_quality must be None when judge did not run."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {
                    "run_dir": str(run_dir),
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp / "eval_out"
            run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            eval_dir = out_dir / "evaluation"
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for r in results:
                self.assertIsNone(r["capability_scores"]["report_quality"],
                    f"report_quality should be None without judge for {r['setting']}")

    def test_agent_only_evaluation_skips_direct(self) -> None:
        """When include_direct is False, only full_agent results should be written."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {
                    "run_dir": str(run_dir),
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp / "eval_out"
            run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
                include_direct=False,
                include_full=True,
            )
            eval_dir = out_dir / "evaluation"
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual({r["setting"] for r in results}, {"full_agent"})
            results_json = json.loads((eval_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(results_json), 1)
            self.assertEqual(results_json[0]["setting"], "full_agent")

    def test_is_correct_false_when_no_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "",
                "agentic": {
                    "final_answer": {"text": ""},
                },
            }), encoding="utf-8")

            out_dir = tmp / "eval_out"
            aggregate = run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )

            eval_dir = out_dir / "evaluation"
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for r in results:
                self.assertIs(r["is_correct"], False)

            depth_entry = aggregate.derivation_depth_summary["shallow_derivation"]
            self.assertIsNone(depth_entry["direct_vision"]["graph_means"]["intermediate_claim_coverage"])
            self.assertIsNone(depth_entry["full_agent"]["graph_means"]["intermediate_claim_coverage"])

    def test_axis_scores_has_six_axes(self) -> None:
        """axis_scores should have exactly 6 axes, no correctness, no tool_use."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            qa_path = tmp / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_minimal_qa_payload()), encoding="utf-8")
            manifest = [{"qa_json_path": str(qa_path), "candidate_id": "root", "sample_id": "paper-1:root"}]
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            batch_dir = tmp / "batch_out"
            batch_dir.mkdir()
            answers_path = batch_dir / "root_answers.json"
            (batch_dir / "summary.json").write_text(json.dumps({
                "outputs": [{"candidate_id": "root", "output": str(answers_path)}]
            }), encoding="utf-8")
            run_dir = batch_dir / "root" / "agentic_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            answers_path.write_text(json.dumps({
                "candidate_id": "root",
                "direct_answer": "Figure 1 shows the trend.",
                "agentic": {
                    "run_dir": str(run_dir),
                    "final_answer": {"text": "Based on Figure 1, the trend is significant."},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"action": {"action_type": "crop_image", "bbox": [0, 0, 1, 1]}}) + "\n",
                encoding="utf-8",
            )
            out_dir = tmp / "eval_out"
            run_evaluation(
                manifest_path=str(manifest_path),
                batch_dir=str(batch_dir),
                out_dir=str(out_dir),
            )
            eval_dir = out_dir / "evaluation"
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            expected_axes = {
                "use_of_references", "explicit_requirements",
                "synthesis_of_information", "communication_quality",
                "instruction_following", "extra_exploration_quality",
            }
            for r in results:
                axes = set(r["llm_judge"]["axis_scores"].keys())
                self.assertEqual(axes, expected_axes,
                    f"axis_scores keys mismatch: got {axes}, expected {expected_axes}")
