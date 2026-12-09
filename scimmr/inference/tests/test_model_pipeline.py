from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scimmr.inference.model_pipeline import ModelPipelineSpec, run_model_pipeline


def _write_minimal_qa(path: Path, *, article_id: str, discipline: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "candidate_id": "candidate_01",
                "article_id": article_id,
                "discipline": discipline,
            }
        ),
        encoding="utf-8",
    )


class ModelPipelineTests(unittest.TestCase):
    def test_run_model_pipeline_evaluates_successful_articles_after_run_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_dir = root / "qa"
            _write_minimal_qa(
                input_dir / "biology" / "paper-a" / "candidate_01" / "multihop_qa_output.json",
                article_id="paper-a",
                discipline="biology",
            )
            _write_minimal_qa(
                input_dir / "chemistry" / "paper-b" / "candidate_01" / "multihop_qa_output.json",
                article_id="paper-b",
                discipline="chemistry",
            )
            output_root = root / "output"

            def fake_run_batch(ns):
                candidates_dir = Path(ns.candidates_dir)
                if candidates_dir.name == "paper-a":
                    raise RuntimeError("run failed")
                out_dir = Path(ns.out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "summary.json").write_text(json.dumps({"outputs": [{"candidate_id": "candidate_01"}]}), encoding="utf-8")
                return {"outputs": [{"candidate_id": "candidate_01"}]}

            with (
                patch("scimmr.inference.model_pipeline.batch_layout.default_output_root", return_value=output_root),
                patch("scimmr.inference.model_pipeline.run_batch", side_effect=fake_run_batch) as run_batch_mock,
                patch(
                    "scimmr.inference.model_pipeline.run_evaluation_from_run_dir",
                    return_value=SimpleNamespace(overall_sample_count=1),
                ) as eval_mock,
            ):
                result = run_model_pipeline(
                    ModelPipelineSpec(
                        label="model-a",
                        model="model-a",
                        base_url="http://example.test/v1",
                        api_key="EMPTY",
                    ),
                    input_dir=input_dir,
                    judge_model="judge-a",
                    judge_base_url="http://judge.example/v1",
                    judge_api_key="EMPTY",
                    agent_image_mode="inline",
                    agent_tool_profile="crop-only",
                )

            self.assertEqual(run_batch_mock.call_count, 2)
            self.assertEqual(run_batch_mock.call_args.kwargs, {})
            self.assertEqual(run_batch_mock.call_args.args[0].agent_image_mode, "inline")
            self.assertEqual(run_batch_mock.call_args.args[0].agent_tool_profile, "crop-only")
            self.assertEqual(eval_mock.call_count, 1)
            self.assertEqual(len(result["run"]["failures"]), 1)
            self.assertEqual(result["evaluation"]["items"][0]["discipline"], "chemistry")


if __name__ == "__main__":
    unittest.main()
