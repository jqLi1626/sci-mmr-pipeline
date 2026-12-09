from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scimmr.inference.cli import main
from scimmr.inference.core import batch_layout


def _payload(image_path: str) -> dict:
    return {
        "article_id": "paper-1",
        "discipline": "biology",
        "prompt_profile": "biology",
        "selected_reference_ids": ["image_1"],
        "subgraph": {
            "nodes": [
                {"id": "image_1", "type": "figure_ref", "media_path": image_path, "caption_text": "Figure 1"},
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
                    }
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
            "transition_bridges": [],
        },
        "llm_question": {"question": "Question text"},
    }


class CliTests(unittest.TestCase):
    def test_default_output_root_points_to_repo_level_data_output(self) -> None:
        module_path = Path(batch_layout.__file__).resolve()
        self.assertEqual(
            batch_layout.default_output_root(),
            module_path.parents[3] / "data" / "output",
        )

    def test_run_uses_new_run_layout(self) -> None:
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

            with (
                patch("scimmr.inference.cli.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.inference.cli.batch_layout.timestamp_dir_name", return_value="20260519_103000"),
                patch("scimmr.inference.cli.run_batch", return_value={"outputs": [{"candidate_id": "candidate_01"}]}) as run_batch_mock,
            ):
                rc = main(
                    [
                        "run",
                        "--input-dir",
                        str(output_root / "qa"),
                        "--model",
                        "fake-model",
                        "--base-url",
                        "http://example.test/v1",
                        "--api-key",
                        "EMPTY",
                        "--agent-image-mode",
                        "inline",
                        "--enable-caption-tool",
                        "--quiet-progress",
                    ]
                )

        self.assertEqual(rc, 0)
        batch_ns = run_batch_mock.call_args.args[0]
        self.assertEqual(Path(batch_ns.candidates_dir), qa_dir.parent)
        self.assertEqual(
            Path(batch_ns.out_dir),
            output_root / "run" / "fake-model_direct_agentic_inline_images_20260519_103000" / "computer" / "paper-a",
        )
        self.assertEqual(batch_ns.agent_mode, "tool-only")
        self.assertEqual(batch_ns.agent_image_mode, "inline")
        self.assertTrue(batch_ns.enable_caption_tool)
        self.assertTrue(batch_ns.structured_output)

    def test_run_direct_caption_uses_caption_layout_and_namespace(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            qa_dir = output_root / "qa" / "20260519_101500" / "computer" / "paper-a" / "candidate_01"
            qa_dir.mkdir(parents=True)
            (qa_dir / "multihop_qa_output.json").write_text(
                json.dumps({"candidate_id": "candidate_01", "article_id": "paper-a", "discipline": "computer"}),
                encoding="utf-8",
            )

            with (
                patch("scimmr.inference.cli.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.inference.cli.batch_layout.timestamp_dir_name", return_value="20260519_103000"),
                patch("scimmr.inference.cli.run_batch", return_value={"outputs": [{"candidate_id": "candidate_01"}]}) as run_batch_mock,
            ):
                rc = main(
                    [
                        "run",
                        "--input-dir",
                        str(output_root / "qa"),
                        "--model",
                        "fake-model",
                        "--base-url",
                        "http://example.test/v1",
                        "--api-key",
                        "EMPTY",
                        "--direct-only",
                        "--direct-input-mode",
                        "caption",
                        "--quiet-progress",
                    ]
                )

        self.assertEqual(rc, 0)
        batch_ns = run_batch_mock.call_args.args[0]
        self.assertEqual(batch_ns.direct_input_mode, "caption")
        self.assertTrue(batch_ns.direct_only)
        self.assertEqual(
            Path(batch_ns.out_dir),
            output_root / "run" / "fake-model_direct_caption_20260519_103000" / "computer" / "paper-a",
        )

    def test_direct_caption_requires_direct_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stderr = io.StringIO()
            with (
                patch("scimmr.inference.cli.run_batch") as run_batch_mock,
                contextlib.redirect_stderr(stderr),
            ):
                rc = main(
                    [
                        "run-batch-test",
                        "--candidates-dir",
                        str(root / "candidates"),
                        "--out-dir",
                        str(root / "out"),
                        "--model",
                        "fake-model",
                        "--base-url",
                        "http://example.test/v1",
                        "--direct-input-mode",
                        "caption",
                    ]
                )

        self.assertEqual(rc, 1)
        run_batch_mock.assert_not_called()
        self.assertIn("requires --direct-only", stderr.getvalue())

    def test_run_passes_crop_only_tool_profile_into_run_batch(self) -> None:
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

            with (
                patch("scimmr.inference.cli.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.inference.cli.batch_layout.timestamp_dir_name", return_value="20260519_103000"),
                patch("scimmr.inference.cli.run_batch", return_value={"outputs": [{"candidate_id": "candidate_01"}]}) as run_batch_mock,
            ):
                rc = main(
                    [
                        "run",
                        "--input-dir",
                        str(output_root / "qa"),
                        "--model",
                        "fake-model",
                        "--base-url",
                        "http://example.test/v1",
                        "--api-key",
                        "EMPTY",
                        "--agent-image-mode",
                        "inline",
                        "--agent-tool-profile",
                        "crop-only",
                        "--quiet-progress",
                    ]
                )

        self.assertEqual(rc, 0)
        batch_ns = run_batch_mock.call_args.args[0]
        self.assertEqual(
            Path(batch_ns.out_dir),
            output_root / "run" / "fake-model_direct_agentic_crop_only_inline_images_20260519_103000" / "computer" / "paper-a",
        )
        self.assertEqual(batch_ns.agent_tool_profile, "crop-only")

    def test_init_and_run_action_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (80, 60), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_payload(str(image_path))), encoding="utf-8")
            run_dir = root / "run"

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc_init = main(["init-task", "--qa-json", str(qa_path), "--run-dir", str(run_dir)])
            with contextlib.redirect_stdout(stdout):
                rc_action = main(
                    [
                        "run-action",
                        "--run-dir",
                        str(run_dir),
                        "--action-json",
                        '{"action_type":"crop_image","ref_id":"image_1","bbox":[0.0,0.0,1.0,1.0]}',
                    ]
                )
            self.assertEqual(rc_init, 0)
            self.assertEqual(rc_action, 0)
            self.assertTrue((run_dir / "agent_state.json").exists())
            self.assertTrue((run_dir / "trajectory.jsonl").exists())
            self.assertTrue(any((run_dir / "crops").iterdir()))

    def test_run_model_pipelines_dispatches_parallel_orchestrator(self) -> None:
        with patch(
            "scimmr.inference.cli.run_parallel_model_pipelines",
            return_value={"worker_failures": [], "models": []},
        ) as run_parallel_mock:
            rc = main(
                [
                    "run-model-pipelines",
                    "--input-dir",
                    "data/output/qa/benchmark",
                    "--judge-model",
                    "gemini-3.5-flash",
                    "--judge-base-url",
                    "http://judge.example/v1",
                    "--judge-api-key",
                    "EMPTY",
                    "--model-spec",
                    "MiniMax-M3::MiniMax-M3::http://run.example/v1::EMPTY",
                    "--agent-image-mode",
                    "inline",
                    "--agent-tool-profile",
                    "crop-only",
                    "--enable-caption-tool",
                    "--max-workers",
                    "5",
                ]
            )

        self.assertEqual(rc, 0)
        self.assertEqual(run_parallel_mock.call_args.kwargs["max_workers"], 5)
        self.assertEqual(run_parallel_mock.call_args.kwargs["judge_model"], "gemini-3.5-flash")
        self.assertEqual(run_parallel_mock.call_args.kwargs["agent_image_mode"], "inline")
        self.assertEqual(run_parallel_mock.call_args.kwargs["agent_tool_profile"], "crop-only")
        self.assertTrue(run_parallel_mock.call_args.kwargs["enable_caption_tool"])
