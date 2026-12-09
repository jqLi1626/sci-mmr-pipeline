from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scimmr.evaluation.cli import main


class CliTests(unittest.TestCase):
    def test_evaluate_uses_new_evaluation_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            qa_dir = output_root / "qa" / "20260519_101500" / "computer" / "paper-a" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_json = qa_dir / "multihop_qa_output.json"
            qa_json.write_text(
                json.dumps({"candidate_id": "candidate_01", "article_id": "paper-a", "discipline": "computer"}),
                encoding="utf-8",
            )

            run_candidate_dir = output_root / "run" / "20260519_103000" / "computer" / "paper-a" / "candidate_01"
            run_candidate_dir.mkdir(parents=True)
            (run_candidate_dir / "run_record.json").write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "qa_json": str(qa_json),
                        "model": "run-model",
                        "agent_only": False,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                patch("scimmr.evaluation.cli.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.evaluation.cli.batch_layout.timestamp_dir_name", return_value="20260519_104500"),
                patch(
                    "scimmr.evaluation.cli.run_evaluation_from_run_dir",
                    return_value=SimpleNamespace(overall_sample_count=1),
                ) as eval_mock,
            ):
                rc = main(
                    [
                        "evaluate",
                        "--input-dir",
                        str(output_root / "run"),
                        "--judge-model",
                        "judge-model",
                        "--judge-base-url",
                        "http://example.test/v1",
                    ]
                )

        self.assertEqual(rc, 0)
        self.assertEqual(
            Path(eval_mock.call_args.kwargs["out_dir"]),
            output_root / "evaluation" / "run-model_direct_agentic_judge-model_20260519_104500" / "computer" / "paper-a",
        )

    def test_evaluate_skips_full_agent_for_direct_only_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            qa_dir = output_root / "qa" / "20260519_101500" / "computer" / "paper-a" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_json = qa_dir / "multihop_qa_output.json"
            qa_json.write_text(
                json.dumps({"candidate_id": "candidate_01", "article_id": "paper-a", "discipline": "computer"}),
                encoding="utf-8",
            )

            run_candidate_dir = output_root / "run" / "20260519_103000" / "computer" / "paper-a" / "candidate_01"
            run_candidate_dir.mkdir(parents=True)
            (run_candidate_dir / "run_record.json").write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "qa_json": str(qa_json),
                        "model": "run-model",
                        "agent_only": False,
                        "direct_only": True,
                        "agentic_skipped": True,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                patch("scimmr.evaluation.cli.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.evaluation.cli.batch_layout.timestamp_dir_name", return_value="20260519_104500"),
                patch(
                    "scimmr.evaluation.cli.run_evaluation_from_run_dir",
                    return_value=SimpleNamespace(overall_sample_count=1),
                ) as eval_mock,
            ):
                rc = main(
                    [
                        "evaluate",
                        "--input-dir",
                        str(output_root / "run"),
                        "--judge-model",
                        "judge-model",
                        "--judge-base-url",
                        "http://example.test/v1",
                    ]
                )

        self.assertEqual(rc, 0)
        self.assertFalse(eval_mock.call_args.kwargs["include_full"])
        self.assertEqual(
            Path(eval_mock.call_args.kwargs["out_dir"]),
            output_root / "evaluation" / "run-model_direct_judge-model_20260519_104500" / "computer" / "paper-a",
        )

    def test_evaluate_skips_full_agent_for_direct_evidence_hint_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            qa_dir = output_root / "qa" / "20260519_101500" / "computer" / "paper-a" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_json = qa_dir / "multihop_qa_output.json"
            qa_json.write_text(
                json.dumps({"candidate_id": "candidate_01", "article_id": "paper-a", "discipline": "computer"}),
                encoding="utf-8",
            )

            run_candidate_dir = output_root / "run" / "20260519_103000" / "computer" / "paper-a" / "candidate_01"
            run_candidate_dir.mkdir(parents=True)
            (run_candidate_dir / "run_record.json").write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "qa_json": str(qa_json),
                        "model": "run-model",
                        "agent_only": False,
                        "direct_only": True,
                        "agentic_skipped": True,
                        "direct_evidence_mode": "hint",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                patch("scimmr.evaluation.cli.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.evaluation.cli.batch_layout.timestamp_dir_name", return_value="20260519_104500"),
                patch(
                    "scimmr.evaluation.cli.run_evaluation_from_run_dir",
                    return_value=SimpleNamespace(overall_sample_count=1),
                ) as eval_mock,
            ):
                rc = main(
                    [
                        "evaluate",
                        "--input-dir",
                        str(output_root / "run"),
                        "--judge-model",
                        "judge-model",
                        "--judge-base-url",
                        "http://example.test/v1",
                    ]
                )

        self.assertEqual(rc, 0)
        self.assertFalse(eval_mock.call_args.kwargs["include_full"])
        self.assertEqual(
            Path(eval_mock.call_args.kwargs["out_dir"]),
            output_root
            / "evaluation"
            / "run-model_direct_evidence_hint_judge-model_20260519_104500"
            / "computer"
            / "paper-a",
        )

    def test_evaluate_direct_caption_uses_accuracy_coverage_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            qa_dir = output_root / "qa" / "20260519_101500" / "computer" / "paper-a" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_json = qa_dir / "multihop_qa_output.json"
            qa_json.write_text(
                json.dumps({"candidate_id": "candidate_01", "article_id": "paper-a", "discipline": "computer"}),
                encoding="utf-8",
            )
            run_candidate_dir = output_root / "run" / "20260519_103000" / "computer" / "paper-a" / "candidate_01"
            run_candidate_dir.mkdir(parents=True)
            (run_candidate_dir / "run_record.json").write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "qa_json": str(qa_json),
                        "model": "run-model",
                        "direct_only": True,
                        "direct_input_mode": "caption",
                        "agentic_skipped": True,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                patch("scimmr.evaluation.cli.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.evaluation.cli.batch_layout.timestamp_dir_name", return_value="20260519_104500"),
                patch(
                    "scimmr.evaluation.cli.run_evaluation_from_run_dir",
                    return_value=SimpleNamespace(overall_sample_count=1),
                ) as eval_mock,
            ):
                rc = main(
                    [
                        "evaluate",
                        "--input-dir",
                        str(output_root / "run"),
                        "--judge-model",
                        "judge-model",
                        "--judge-base-url",
                        "http://example.test/v1",
                        "--judge-profile",
                        "accuracy-coverage",
                    ]
                )

        self.assertEqual(rc, 0)
        self.assertFalse(eval_mock.call_args.kwargs["include_full"])
        self.assertEqual(eval_mock.call_args.kwargs["judge_profile"], "accuracy-coverage")
        self.assertEqual(
            Path(eval_mock.call_args.kwargs["out_dir"]),
            output_root
            / "evaluation"
            / "run-model_direct_caption_judge-model_20260519_104500"
            / "computer"
            / "paper-a",
        )
