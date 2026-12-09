from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scimmr.inference.core import batch_layout


class BatchLayoutTests(unittest.TestCase):
    def test_default_stage_output_dir_uses_override_title_dirname(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            eval_dir = repo_root / "data" / "output" / "evaluation"
            eval_dir.mkdir(parents=True)
            (eval_dir / "article_title_manual_overrides.csv").write_text(
                (
                    "discipline,article_id,current_title,override_title,reason,source_markdown_path\n"
                    "computer,paper-a,Abstract,Resolved Run Title,generic_or_empty_title,\n"
                ),
                encoding="utf-8",
            )
            (eval_dir / "full_corpus_article_taxonomy_online.csv").write_text(
                "discipline,article_id,title\ncomputer,paper-a,Taxonomy Title\n",
                encoding="utf-8",
            )

            with patch("scimmr.inference.core.batch_layout._repo_root", return_value=repo_root):
                out_dir = batch_layout.default_stage_output_dir(
                    "run",
                    "computer",
                    "paper-a",
                    now=datetime(2026, 5, 19, 10, 30, 0),
                    batch_name="fake-model_agentic_20260519_103000",
                )

        self.assertEqual(
            out_dir,
            repo_root
            / "data"
            / "output"
            / "run"
            / "fake-model_agentic_20260519_103000"
            / "computer"
            / "Resolved_Run_Title__article_id__paper-a",
        )

    def test_build_run_batch_name_includes_model_mode_and_timestamp(self) -> None:
        name = batch_layout.build_run_batch_name(
            "gpt/4.1 mini",
            agent_only=False,
            now=datetime(2026, 5, 19, 10, 30, 0),
        )

        self.assertEqual(name, "gpt_4.1_mini_direct_agentic_20260519_103000")

    def test_build_run_batch_name_includes_crop_only_tool_profile(self) -> None:
        name = batch_layout.build_run_batch_name(
            "gpt/4.1 mini",
            agent_only=True,
            agent_image_mode="inline",
            agent_tool_profile="crop-only",
            now=datetime(2026, 5, 19, 10, 30, 0),
        )

        self.assertEqual(name, "gpt_4.1_mini_agentic_crop_only_inline_images_20260519_103000")

    def test_build_run_batch_name_canonicalizes_kimi_code_alias(self) -> None:
        name = batch_layout.build_run_batch_name(
            "kimi-k2.7-code",
            agent_only=False,
            direct_only=True,
            now=datetime(2026, 5, 19, 10, 30, 0),
        )

        self.assertEqual(name, "kimi-k2.7_direct_20260519_103000")

    def test_build_run_batch_name_marks_direct_evidence_hint_mode(self) -> None:
        name = batch_layout.build_run_batch_name(
            "gpt/4.1 mini",
            agent_only=False,
            direct_only=True,
            direct_evidence_mode="hint",
            now=datetime(2026, 5, 19, 10, 30, 0),
        )

        self.assertEqual(name, "gpt_4.1_mini_direct_evidence_hint_20260519_103000")

    def test_build_run_batch_name_marks_direct_caption_mode(self) -> None:
        name = batch_layout.build_run_batch_name(
            "gpt/4.1 mini",
            agent_only=False,
            direct_only=True,
            direct_input_mode="caption",
            now=datetime(2026, 5, 19, 10, 30, 0),
        )

        self.assertEqual(name, "gpt_4.1_mini_direct_caption_20260519_103000")

    def test_build_run_batch_name_marks_direct_agentic_evidence_hint_mode(self) -> None:
        name = batch_layout.build_run_batch_name(
            "gpt/4.1 mini",
            agent_only=False,
            direct_evidence_mode="hint",
            now=datetime(2026, 5, 19, 10, 30, 0),
        )

        self.assertEqual(name, "gpt_4.1_mini_direct_agentic_evidence_hint_20260519_103000")

    def test_build_evaluation_batch_name_uses_no_judge_fallback(self) -> None:
        name = batch_layout.build_evaluation_batch_name(
            "run/model",
            "agentic",
            "",
            now=datetime(2026, 5, 19, 10, 45, 0),
        )

        self.assertEqual(name, "run_model_agentic_no_judge_20260519_104500")

    def test_infer_run_batch_identity_reads_record_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "chemistry" / "paper-a"
            record_path = article_dir / "candidate_01" / "run_record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "model": "qwen/qwq-32b",
                        "agent_only": True,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            identity = batch_layout.infer_run_batch_identity(article_dir)

        self.assertEqual(identity.model, "qwen/qwq-32b")
        self.assertEqual(identity.mode, "agentic")

    def test_infer_run_batch_identity_detects_direct_only_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "physics" / "paper-b"
            record_path = article_dir / "candidate_01" / "run_record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "model": "glm-5v-turbo",
                        "agent_only": False,
                        "direct_only": True,
                        "agentic_skipped": True,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            identity = batch_layout.infer_run_batch_identity(article_dir)

        self.assertEqual(identity.model, "glm-5v-turbo")
        self.assertEqual(identity.mode, "direct")

    def test_infer_run_batch_identity_detects_direct_evidence_hint_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "physics" / "paper-b"
            record_path = article_dir / "candidate_01" / "run_record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "model": "glm-5v-turbo",
                        "agent_only": False,
                        "direct_only": True,
                        "direct_evidence_mode": "hint",
                        "agentic_skipped": True,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            identity = batch_layout.infer_run_batch_identity(article_dir)

        self.assertEqual(identity.model, "glm-5v-turbo")
        self.assertEqual(identity.mode, "direct_evidence_hint")

    def test_infer_run_batch_identity_detects_direct_caption_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "physics" / "paper-b"
            record_path = article_dir / "candidate_01" / "run_record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "model": "glm-5v-turbo",
                        "direct_only": True,
                        "direct_input_mode": "caption",
                        "agentic_skipped": True,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            identity = batch_layout.infer_run_batch_identity(article_dir)

        self.assertEqual(identity.model, "glm-5v-turbo")
        self.assertEqual(identity.mode, "direct_caption")

    def test_infer_run_batch_identity_detects_direct_agentic_evidence_hint_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "physics" / "paper-b"
            record_path = article_dir / "candidate_01" / "run_record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "model": "glm-5v-turbo",
                        "agent_only": False,
                        "direct_only": False,
                        "direct_evidence_mode": "hint",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            identity = batch_layout.infer_run_batch_identity(article_dir)

        self.assertEqual(identity.model, "glm-5v-turbo")
        self.assertEqual(identity.mode, "direct_agentic_evidence_hint")

    def test_infer_run_batch_identity_reads_crop_only_tool_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "chemistry" / "paper-a"
            record_path = article_dir / "candidate_01" / "run_record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "model": "qwen/qwq-32b",
                        "agent_only": True,
                        "agent_image_mode": "inline",
                        "agent_tool_profile": "crop-only",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            identity = batch_layout.infer_run_batch_identity(article_dir)

        self.assertEqual(identity.model, "qwen/qwq-32b")
        self.assertEqual(identity.mode, "agentic_crop_only_inline_images")

    def test_infer_run_batch_identity_canonicalizes_kimi_code_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            article_dir = Path(tmpdir) / "physics" / "paper-b"
            record_path = article_dir / "candidate_01" / "run_record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text(
                json.dumps(
                    {
                        "candidate_id": "candidate_01",
                        "model": "kimi-k2.7-code",
                        "direct_only": True,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            identity = batch_layout.infer_run_batch_identity(article_dir)

        self.assertEqual(identity.model, "kimi-k2.7")
        self.assertEqual(identity.mode, "direct")

    def test_infer_qa_identity_reads_article_id_from_new_dirname_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = (
                Path(tmpdir)
                / "qa"
                / "20260519_101500"
                / "physics"
                / "A_Title__article_id__phase4_oa_20260612__0013"
                / "candidate_01"
                / "multihop_qa_output.json"
            )
            qa_json.parent.mkdir(parents=True)
            qa_json.write_text(json.dumps({"discipline": "physics"}, ensure_ascii=False), encoding="utf-8")

            with patch("scimmr.inference.core.batch_layout.default_output_root", return_value=Path(tmpdir) / "qa"):
                discipline, article = batch_layout.infer_qa_identity(qa_json)

        self.assertEqual(discipline, "physics")
        self.assertEqual(article, "phase4_oa_20260612__0013")
