from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scimmr.construction.cli import main as cli_main
from scimmr.construction.core.qa.audit_mix import audit_mix_main
from scimmr.construction.shared.manual_reference_candidates import manual_reference_json_path


def _mixed_support_graph() -> dict:
    return {
        "nodes": [
            {"id": "claim_main", "type": "claim", "label": "Main claim"},
            {"id": "claim_mid", "type": "claim", "label": "Intermediate claim"},
            {"id": "evidence_a", "type": "evidence", "label": "Observation"},
        ],
        "edges": [
            {"source": "claim_main", "target": "claim_mid", "type": "supported_by"},
            {"source": "claim_main", "target": "evidence_a", "type": "supported_by"},
        ],
    }


class CliDefaultOutputTests(unittest.TestCase):
    def test_default_extract_output_dir_uses_override_title_dirname(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo_root = root / "repo"
            paper_inputs = repo_root / "data" / "paper_inputs"
            output_root = repo_root / "data" / "output"
            eval_dir = output_root / "evaluation"
            content_list = paper_inputs / "biology" / "paper-123" / "vlm" / "content_list_v2.json"
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")
            eval_dir.mkdir(parents=True)
            (eval_dir / "article_title_manual_overrides.csv").write_text(
                (
                    "discipline,article_id,current_title,override_title,reason,source_markdown_path\n"
                    "biology,paper-123,Abstract,Resolved Paper Title,generic_or_empty_title,\n"
                ),
                encoding="utf-8",
            )
            (eval_dir / "full_corpus_article_taxonomy_online.csv").write_text(
                "discipline,article_id,title\nbiology,paper-123,Taxonomy Title\n",
                encoding="utf-8",
            )
            now = datetime(2026, 4, 18, 15, 30, 45)

            with (
                patch("scimmr.construction.cli.main._repo_root", return_value=repo_root),
                patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs),
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
            ):
                out = cli_main._default_extract_output_dir("paper-123", content_list, now=now)

        self.assertEqual(
            out,
            output_root / "graph" / "20260418_153045" / "biology" / "Resolved_Paper_Title__article_id__paper-123",
        )

    def test_build_qa_json_allows_single_reference_when_min_figures_is_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_path = root / "graph" / "physics" / "paper-123" / "argument_graph.json"
            graph_path.parent.mkdir(parents=True)
            graph_path.write_text('{"article_id":"paper-123","discipline":"physics"}', encoding="utf-8")
            ns = argparse.Namespace(
                discipline="physics",
                model="",
                references="ref_001",
                min_figures=1,
                max_figures=1,
                no_llm=False,
                micro_question_samples=1,
                qa_mode="default",
                code_audit_llm_gate=False,
                code_audit_llm_max_candidates=4,
                science_tool_gate=False,
                science_tool_max_candidates=4,
                science_tool_enable_web=False,
                science_tool_max_targets=12,
                embed_assets=False,
            )
            captured: dict[str, object] = {}

            def _fake_run_pipeline(_graph_path: Path, **kwargs: object) -> dict[str, object]:
                captured.update(kwargs)
                return {"question_candidates": []}

            with (
                patch("scimmr.construction.cli.main.run_pipeline", side_effect=_fake_run_pipeline),
                patch("scimmr.construction.cli.main.write_multihop_qa_html"),
            ):
                cli_main._build_qa_json(graph_path, ns, out_dir=root / "qa_out")

        self.assertEqual(captured["figure_ids"], ["ref_001"])
        self.assertEqual(captured["n_figures"], (1, 1))

    def test_cmd_manual_ref_review_rejects_missing_root(self) -> None:
        ns = argparse.Namespace(
            root="/tmp/does-not-exist",
            host="127.0.0.1",
            port=8765,
            shard_index=1,
            shard_count=1,
            exclude_root=[],
            prewarm_pages=False,
        )
        self.assertEqual(cli_main.cmd_manual_ref_review(ns), 1)

    def test_cmd_manual_ref_review_runs_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ns = argparse.Namespace(
                root=tmpdir,
                host="127.0.0.1",
                port=8765,
                shard_index=2,
                shard_count=5,
                exclude_root=[],
                prewarm_pages=False,
            )
            with patch("scimmr.construction.cli.main.run_manual_reference_review_server") as server_mock:
                rc = cli_main.cmd_manual_ref_review(ns)

        self.assertEqual(rc, 0)
        server_mock.assert_called_once_with(
            Path(tmpdir).resolve(),
            host="127.0.0.1",
            port=8765,
            shard_index=2,
            shard_count=5,
            exclude_roots=[],
            prewarm_pages=False,
        )

    def test_cmd_manual_ref_review_passes_exclude_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "candidate"
            exclude_root = Path(tmpdir) / "selected"
            root.mkdir()
            exclude_root.mkdir()
            ns = argparse.Namespace(
                root=str(root),
                host="127.0.0.1",
                port=8765,
                shard_index=1,
                shard_count=1,
                exclude_root=[str(exclude_root)],
                prewarm_pages=True,
            )
            with patch("scimmr.construction.cli.main.run_manual_reference_review_server") as server_mock:
                rc = cli_main.cmd_manual_ref_review(ns)

        self.assertEqual(rc, 0)
        server_mock.assert_called_once_with(
            root.resolve(),
            host="127.0.0.1",
            port=8765,
            shard_index=1,
            shard_count=1,
            exclude_roots=[exclude_root.resolve()],
            prewarm_pages=True,
        )

    def test_cmd_title_override_review_rejects_missing_csv(self) -> None:
        ns = argparse.Namespace(
            csv="/tmp/does-not-exist.csv",
            host="127.0.0.1",
            port=8765,
        )
        self.assertEqual(cli_main.cmd_title_override_review(ns), 1)

    def test_cmd_title_override_review_runs_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "article_title_manual_overrides.csv"
            csv_path.write_text(
                "discipline,article_id,current_title,override_title,reason,source_markdown_path\n",
                encoding="utf-8",
            )
            ns = argparse.Namespace(
                csv=str(csv_path),
                host="127.0.0.1",
                port=8765,
            )
            with patch("scimmr.construction.cli.main.run_title_override_review_server") as server_mock:
                rc = cli_main.cmd_title_override_review(ns)

        self.assertEqual(rc, 0)
        server_mock.assert_called_once_with(
            csv_path.resolve(),
            host="127.0.0.1",
            port=8765,
        )

    def test_cmd_benchmark_subfigure_review_rejects_missing_root(self) -> None:
        ns = argparse.Namespace(
            root="/tmp/does-not-exist",
            annotations="",
            host="127.0.0.1",
            port=8767,
        )
        self.assertEqual(cli_main.cmd_benchmark_subfigure_review(ns), 1)

    def test_cmd_benchmark_subfigure_review_runs_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "benchmark"
            annotations_path = root / "subfigure_annotations.json"
            root.mkdir()
            ns = argparse.Namespace(
                root=str(root),
                annotations=str(annotations_path),
                host="127.0.0.1",
                port=8767,
            )
            with patch("scimmr.construction.cli.main.run_benchmark_subfigure_review_server") as server_mock:
                rc = cli_main.cmd_benchmark_subfigure_review(ns)

        self.assertEqual(rc, 0)
        server_mock.assert_called_once_with(
            root.resolve(),
            annotations_path=annotations_path.resolve(),
            host="127.0.0.1",
            port=8767,
        )

    def test_cmd_manual_ref_export_bundle_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "biology"
            root.mkdir()
            ns = argparse.Namespace(root=str(root), out=str(root / "bundle.zip"), shard_index=1, shard_count=3)
            summary = {"bundle_path": str(root / "bundle.zip"), "paper_count": 2, "shard_index": 1, "shard_count": 3}
            with patch("scimmr.construction.cli.main.export_manual_reference_assignment_bundle", return_value=summary) as export_mock:
                rc = cli_main.cmd_manual_ref_export_bundle(ns)

        self.assertEqual(rc, 0)
        export_mock.assert_called_once_with(root.resolve(), (root / "bundle.zip").resolve(), shard_index=1, shard_count=3)

    def test_cmd_manual_ref_pack_results_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "biology"
            root.mkdir()
            ns = argparse.Namespace(root=str(root), out=str(root / "results.zip"))
            summary = {"bundle_path": str(root / "results.zip"), "paper_count": 2}
            with patch("scimmr.construction.cli.main.pack_manual_reference_review_results", return_value=summary) as pack_mock:
                rc = cli_main.cmd_manual_ref_pack_results(ns)

        self.assertEqual(rc, 0)
        pack_mock.assert_called_once_with(root.resolve(), (root / "results.zip").resolve())

    def test_cmd_manual_ref_import_results_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "biology"
            root.mkdir()
            bundle = root / "results.zip"
            bundle.write_bytes(b"PK")
            ns = argparse.Namespace(root=str(root), bundle=str(bundle), overwrite=True)
            summary = {"bundle_path": str(bundle), "paper_count": 2}
            with patch("scimmr.construction.cli.main.import_manual_reference_review_results", return_value=summary) as import_mock:
                rc = cli_main.cmd_manual_ref_import_results(ns)

        self.assertEqual(rc, 0)
        import_mock.assert_called_once_with(root.resolve(), bundle.resolve(), overwrite=True)

    def test_cmd_manual_ref_import_results_rejects_missing_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ns = argparse.Namespace(root=str(root), bundle=str(root / "missing.zip"), overwrite=False)
            self.assertEqual(cli_main.cmd_manual_ref_import_results(ns), 1)

    def test_manual_ref_result_bundle_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as src_tmpdir, tempfile.TemporaryDirectory() as dst_tmpdir:
            src_root = Path(src_tmpdir) / "biology"
            dst_root = Path(dst_tmpdir) / "biology"
            src_root.mkdir()
            dst_root.mkdir()

            for root in (src_root, dst_root):
                for paper_id in ("paper_a", "paper_b"):
                    paper_dir = root / paper_id
                    paper_dir.mkdir(parents=True)
                    (paper_dir / "content_list_v2.json").write_text("[]", encoding="utf-8")
                    (paper_dir / "origin.pdf").write_bytes(b"%PDF-1.4\n")

            src_review_dir = (src_root / "paper_a" / "manual_reference_candidates")
            (src_review_dir / "media").mkdir(parents=True)
            manual_reference_json_path(src_root / "paper_a" / "content_list_v2.json").write_text(
                json.dumps(
                    [
                        {
                            "candidate_id": "manual_cand_001",
                            "ref_type": "figure_ref",
                            "caption_text": "Figure 1. Example.",
                            "citation_hint": "Figure 1",
                            "page_index": 1,
                            "source_block_index": 0,
                            "source_pages": [1],
                            "source_media_paths": ["manual_reference_candidates/media/manual_cand_001.png"],
                            "source_bboxes": [[0, 0, 10, 10]],
                            "doc_order": 1,
                            "note": None,
                        }
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            (src_review_dir / "review_state.json").write_text('{"completed": true}\n', encoding="utf-8")
            (src_review_dir / "media" / "manual_cand_001.png").write_bytes(b"png")

            bundle = src_root / "results.zip"
            pack_rc = cli_main.cmd_manual_ref_pack_results(
                argparse.Namespace(root=str(src_root), out=str(bundle))
            )
            self.assertEqual(pack_rc, 0)

            import_rc = cli_main.cmd_manual_ref_import_results(
                argparse.Namespace(root=str(dst_root), bundle=str(bundle), overwrite=False)
            )
            self.assertEqual(import_rc, 0)
            self.assertTrue((dst_root / "paper_a" / "manual_reference_candidates" / "manual_reference_candidates.json").is_file())
            self.assertTrue((dst_root / "paper_a" / "manual_reference_candidates" / "review_state.json").is_file())
            self.assertTrue((dst_root / "paper_a" / "manual_reference_candidates" / "media" / "manual_cand_001.png").is_file())
            self.assertFalse((dst_root / "paper_b" / "manual_reference_candidates").exists())

    def test_manual_ref_import_results_rejects_existing_review_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as src_tmpdir, tempfile.TemporaryDirectory() as dst_tmpdir:
            src_root = Path(src_tmpdir) / "biology"
            dst_root = Path(dst_tmpdir) / "biology"
            src_root.mkdir()
            dst_root.mkdir()

            for root in (src_root, dst_root):
                paper_dir = root / "paper_a"
                paper_dir.mkdir(parents=True)
                (paper_dir / "content_list_v2.json").write_text("[]", encoding="utf-8")
                (paper_dir / "origin.pdf").write_bytes(b"%PDF-1.4\n")

            src_review_dir = src_root / "paper_a" / "manual_reference_candidates"
            src_review_dir.mkdir(parents=True)
            (src_review_dir / "manual_reference_candidates.json").write_text("[]", encoding="utf-8")
            bundle = src_root / "results.zip"
            self.assertEqual(
                cli_main.cmd_manual_ref_pack_results(argparse.Namespace(root=str(src_root), out=str(bundle))),
                0,
            )

            dst_review_dir = dst_root / "paper_a" / "manual_reference_candidates"
            dst_review_dir.mkdir(parents=True)
            (dst_review_dir / "manual_reference_candidates.json").write_text("[]", encoding="utf-8")

            self.assertEqual(
                cli_main.cmd_manual_ref_import_results(
                    argparse.Namespace(root=str(dst_root), bundle=str(bundle), overwrite=False)
                ),
                1,
            )

    def test_default_extract_output_dir_supports_normalized_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            content_list = paper_inputs / "biology" / "paper-123" / "vlm" / "content_list_v2.json"
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")
            output_root = root / "output"
            now = datetime(2026, 4, 18, 15, 30, 45)

            with (
                patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs),
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
            ):
                out = cli_main._default_extract_output_dir("paper-123", content_list, now=now)

        self.assertEqual(
            out,
            output_root / "graph" / "20260418_153045" / "biology" / "paper-123",
        )

    def test_default_extract_output_dir_supports_computer_output_results_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            content_list = (
                paper_inputs
                / "computer"
                / "output_results"
                / "2602.10693v2_parsed"
                / "content_list_v2.json"
            )
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")
            output_root = root / "output"
            now = datetime(2026, 4, 18, 15, 30, 45)

            with (
                patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs),
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
            ):
                out = cli_main._default_extract_output_dir("2602.10693v2", content_list, now=now)

        self.assertEqual(
            out,
            output_root / "graph" / "20260418_153045" / "computer" / "2602.10693v2",
        )

    def test_default_extract_output_dir_supports_other_vlm_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            content_list = (
                paper_inputs
                / "other"
                / "10.1101_2020.05.04.075119"
                / "vlm"
                / "10.1101_2020.05.04.075119_content_list_v2.json"
            )
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")
            output_root = root / "output"
            now = datetime(2026, 4, 18, 15, 30, 45)

            with (
                patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs),
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
            ):
                out = cli_main._default_extract_output_dir(
                    "10.1101_2020.05.04.075119",
                    content_list,
                    now=now,
                )

        self.assertEqual(
            out,
            output_root / "graph" / "20260418_153045" / "other" / "10.1101_2020.05.04.075119",
        )

    def test_default_extract_output_dir_rejects_mismatched_article(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            content_list = paper_inputs / "biology" / "paper-123" / "vlm" / "content_list_v2.json"
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")

            with patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs):
                with self.assertRaisesRegex(ValueError, "does not match article inferred"):
                    cli_main._default_extract_output_dir("paper-999", content_list)

    def test_default_extract_output_dir_rejects_non_paper_inputs_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            content_list = root / "misc" / "content_list_v2.json"
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")

            with patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs):
                with self.assertRaisesRegex(ValueError, "must be under"):
                    cli_main._default_extract_output_dir("paper-123", content_list)

    def test_cmd_extract_uses_inferred_timestamp_output_when_out_missing(self) -> None:
        ns = argparse.Namespace(
            article="2602.10693v2",
            input_dir="",
            discipline="computer",
            content_list="/tmp/paper_inputs/computer/output_results/2602.10693v2_parsed/content_list_v2.json",
            out="",
            model="",
            max_chars=120_000,
            minimality_audit=False,
            stage1_plain_json=False,
            debug_artifacts=False,
        )
        inferred_out = Path("/tmp/output/graph/20260418_153045/computer/2602.10693v2")

        with (
            patch("scimmr.construction.cli.main._default_extract_output_dir", return_value=inferred_out) as out_mock,
            patch("scimmr.construction.cli.main.run_argument_extract") as extract_mock,
        ):
            rc = cli_main.cmd_extract(ns)

        self.assertEqual(rc, 0)
        out_mock.assert_called_once()
        self.assertEqual(extract_mock.call_args.kwargs["out_dir"], inferred_out)

    def test_cmd_extract_keeps_explicit_out_unchanged(self) -> None:
        explicit_out = Path("/tmp/custom/output")
        ns = argparse.Namespace(
            article="2602.10693v2",
            input_dir="",
            content_list="/tmp/paper_inputs/computer/output_results/2602.10693v2_parsed/content_list_v2.json",
            discipline="computer",
            out=str(explicit_out),
            model="",
            max_chars=120_000,
            minimality_audit=False,
            stage1_plain_json=False,
            debug_artifacts=False,
        )

        with patch("scimmr.construction.cli.main.run_argument_extract") as extract_mock:
            rc = cli_main.cmd_extract(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(extract_mock.call_args.kwargs["out_dir"], explicit_out)

    def test_resolve_extract_inputs_supports_input_dir_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            content_list = paper_inputs / "other" / "paper-123" / "content_list_v2.json"
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")
            ns = argparse.Namespace(
                article="",
                input_dir=str(content_list.parent),
                content_list="",
                discipline="other",
            )

            with patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs):
                article, resolved = cli_main._resolve_extract_inputs(ns)

        self.assertEqual(article, "paper-123")
        self.assertEqual(resolved, content_list.resolve())

    def test_resolve_extract_inputs_requires_explicit_discipline(self) -> None:
        ns = argparse.Namespace(
            article="paper-123",
            input_dir="",
            content_list="/tmp/paper_inputs/biology/paper-123/content_list_v2.json",
            discipline="",
        )

        with self.assertRaisesRegex(ValueError, "please pass --discipline explicitly"):
            cli_main._resolve_extract_inputs(ns)

    def test_cmd_qa_build_supports_input_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "output" / "graph" / "20260418_153045" / "computer" / "paper-123"
            graph_path = out_dir / "argument_graph.json"
            graph_path.parent.mkdir(parents=True)
            graph_path.write_text('{"article_id": "paper-123"}', encoding="utf-8")
            output_root = root / "output"
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                graph="",
                discipline="computer",
                out="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                model="",
                micro_question_samples=3,
                embed_assets=False,
            )

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value={"ok": True}) as pipeline_mock,
            ):
                rc = cli_main.cmd_qa_build(ns)
                qa_output_dir_exists = (
                    output_root
                    / "qa"
                    / "20260418_160000"
                    / "computer"
                    / "paper-123"
                ).is_dir()

        self.assertEqual(rc, 0)
        self.assertEqual(pipeline_mock.call_args.args[0], graph_path.resolve())
        self.assertEqual(pipeline_mock.call_args.kwargs["discipline"], "computer")
        self.assertTrue(qa_output_dir_exists)

    def test_cmd_qa_build_passes_qa_mode_to_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "output" / "graph" / "20260418_153045" / "computer" / "paper-123"
            graph_path = out_dir / "argument_graph.json"
            graph_path.parent.mkdir(parents=True)
            graph_path.write_text('{"article_id": "paper-123"}', encoding="utf-8")
            output_root = root / "output"
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                graph="",
                discipline="computer",
                out="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                model="",
                micro_question_samples=3,
                qa_mode="code_audit",
                embed_assets=False,
            )
            result = {
                "question_candidates": [
                    {
                        "candidate_id": "candidate_01",
                        "selected_reference_ids": ["image_1", "table_1"],
                        "subgraph": {"nodes": [], "edges": []},
                        "gold_derivation": {},
                        "llm_question": {"question": "Question?", "involved_reference_ids": []},
                        "llm_standard_answer": {"answer": "Answer."},
                    }
                ]
            }

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value=result) as pipeline_mock,
                patch("scimmr.construction.cli.main.write_multihop_qa_html"),
            ):
                rc = cli_main.cmd_qa_build(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(pipeline_mock.call_args.args[0], graph_path.resolve())
        self.assertEqual(pipeline_mock.call_args.kwargs["qa_mode"], "code_audit")

    def test_cmd_qa_build_passes_skip_standard_answer_to_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "output" / "graph" / "20260418_153045" / "computer" / "paper-123"
            graph_path = out_dir / "argument_graph.json"
            graph_path.parent.mkdir(parents=True)
            graph_path.write_text('{"article_id": "paper-123"}', encoding="utf-8")
            output_root = root / "output"
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                graph="",
                discipline="computer",
                out="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                skip_standard_answer=True,
                model="",
                micro_question_samples=3,
                qa_mode="default",
                embed_assets=False,
            )
            result = {
                "question_candidates": [
                    {
                        "candidate_id": "candidate_01",
                        "selected_reference_ids": ["image_1", "table_1"],
                        "subgraph": {"nodes": [], "edges": []},
                        "gold_derivation": {},
                        "llm_question": {"question": "Question?", "involved_reference_ids": []},
                        "llm_standard_answer_skipped": "skip_standard_answer",
                    }
                ]
            }

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value=result) as pipeline_mock,
                patch("scimmr.construction.cli.main.write_multihop_qa_html"),
            ):
                rc = cli_main.cmd_qa_build(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(pipeline_mock.call_args.args[0], graph_path.resolve())
        self.assertTrue(pipeline_mock.call_args.kwargs["skip_standard_answer"])

    def test_cmd_qa_build_writes_gate_report_when_experiment_has_no_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "output" / "graph" / "20260418_153045" / "computer" / "paper-123"
            graph_path = out_dir / "argument_graph.json"
            graph_path.parent.mkdir(parents=True)
            graph_path.write_text('{"article_id": "paper-123"}', encoding="utf-8")
            output_root = root / "output"
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                graph="",
                discipline="computer",
                out="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                model="",
                micro_question_samples=3,
                qa_mode="mixed_code_audit",
                code_audit_llm_gate=True,
                code_audit_llm_max_candidates=10,
                embed_assets=False,
            )
            result = {
                "question_candidates": [],
                "code_audit_llm_gate": {
                    "requested": True,
                    "enabled": True,
                    "accepted_candidate_count": 0,
                },
            }

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value=result),
            ):
                rc = cli_main.cmd_qa_build(ns)

            article_dir = output_root / "qa" / "20260418_160000" / "computer" / "paper-123"
            report_path = article_dir / "code_audit_llm_gate_report.json"
            report_exists = report_path.is_file()
            saved = json.loads(report_path.read_text(encoding="utf-8"))

            self.assertEqual(rc, 0)
            self.assertTrue(report_exists)
            self.assertEqual(saved["code_audit_llm_gate"]["accepted_candidate_count"], 0)

    def test_cmd_qa_build_writes_candidate_json_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "output" / "graph" / "20260418_153045" / "computer" / "paper-123"
            graph_path = out_dir / "argument_graph.json"
            graph_path.parent.mkdir(parents=True)
            graph_path.write_text('{"article_id": "paper-123"}', encoding="utf-8")
            output_root = root / "output"
            candidate_payload = {
                "candidate_id": "candidate_01",
                "source_graph": str(graph_path.resolve()),
                "selected_reference_ids": ["figure_ref_1", "figure_ref_2"],
                "subgraph": {"nodes": [], "edges": []},
                "gold_derivation": {},
                "llm_question": {"question": "Question?", "involved_reference_ids": []},
                "llm_standard_answer": {"answer": "Answer."},
            }
            result = {
                "question_candidates": [candidate_payload],
            }
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                graph="",
                discipline="computer",
                out="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                model="",
                micro_question_samples=3,
                embed_assets=False,
            )

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value=result),
                patch("scimmr.construction.cli.main.write_multihop_qa_html") as html_mock,
            ):
                rc = cli_main.cmd_qa_build(ns)

            article_dir = output_root / "qa" / "20260418_160000" / "computer" / "paper-123"
            candidate_json = article_dir / "candidate_01" / "multihop_qa_output.json"
            candidate_html = candidate_json.with_suffix(".html")
            candidate_exists = candidate_json.is_file()
            saved = json.loads(candidate_json.read_text(encoding="utf-8"))
            html_call_path = html_mock.call_args.args[0]

            self.assertEqual(rc, 0)
            self.assertTrue(candidate_exists)
            self.assertEqual(
                saved["source_graph"],
                os.path.relpath(graph_path.resolve(), start=candidate_json.parent.resolve()).replace("\\", "/"),
            )
            self.assertEqual(saved["output_json_path"], "multihop_qa_output.json")
            self.assertEqual(saved["output_html_path"], "multihop_qa_output.html")
            self.assertEqual(html_call_path, candidate_json)

    def test_cmd_qa_build_localizes_candidate_reference_media_relative_to_candidate_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "output" / "graph" / "20260418_153045" / "computer" / "paper-123"
            graph_path = out_dir / "argument_graph.json"
            media_dir = out_dir / "reference_media"
            media_dir.mkdir(parents=True)
            (media_dir / "cand_001.png").write_bytes(b"png")
            graph_path.write_text('{"article_id": "paper-123"}', encoding="utf-8")
            output_root = root / "output"
            candidate_payload = {
                "candidate_id": "candidate_01",
                "selected_reference_ids": ["image_1"],
                "subgraph": {
                    "nodes": [
                        {
                            "id": "image_1",
                            "type": "figure_ref",
                            "media_path": "reference_media/cand_001.png",
                        }
                    ],
                    "edges": [],
                },
                "gold_derivation": {},
                "llm_question": {"question": "Question?", "involved_reference_ids": []},
                "llm_standard_answer": {"answer": "Answer."},
            }
            result = {
                "question_candidates": [candidate_payload],
            }
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                graph="",
                discipline="computer",
                out="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                model="",
                micro_question_samples=3,
                embed_assets=False,
            )

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value=result),
                patch("scimmr.construction.cli.main.write_multihop_qa_html"),
            ):
                rc = cli_main.cmd_qa_build(ns)

            article_dir = output_root / "qa" / "20260418_160000" / "computer" / "paper-123"
            candidate_json = article_dir / "candidate_01" / "multihop_qa_output.json"
            saved = json.loads(candidate_json.read_text(encoding="utf-8"))

            self.assertEqual(rc, 0)
            self.assertEqual(saved["subgraph"]["nodes"][0]["media_path"], "../reference_media/cand_001.png")
            self.assertTrue((article_dir / "reference_media" / "cand_001.png").is_file())

    def test_cmd_qa_viz_supports_input_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "20260418_153045" / "computer" / "paper-123"
            qa_json = out_dir / "multihop_qa_output.json"
            qa_json.parent.mkdir(parents=True)
            qa_json.write_text("{}", encoding="utf-8")
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                input="",
                out="",
                embed_assets=False,
            )

            with patch("scimmr.construction.cli.main.write_multihop_qa_html") as viz_mock:
                rc = cli_main.cmd_qa_viz(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(viz_mock.call_args.args[0], qa_json.resolve())

    def test_cmd_qa_review_viz_supports_input_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_dir = root / "20260418_153045" / "computer" / "paper-123"
            qa_json = out_dir / "multihop_qa_output.json"
            qa_json.parent.mkdir(parents=True)
            qa_json.write_text("{}", encoding="utf-8")
            ns = argparse.Namespace(
                input_dir=str(out_dir),
                input="",
                out="",
            )

            with patch("scimmr.construction.cli.main.write_trajectory_rubric_review_html") as viz_mock:
                rc = cli_main.cmd_qa_review_viz(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(viz_mock.call_args.args[0], qa_json.resolve())

    def test_resolve_content_list_prefers_standardized_root_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            standardized = paper_inputs / "other" / "paper-123" / "content_list_v2.json"
            legacy = paper_inputs / "other" / "paper-123" / "vlm" / "paper-123_content_list_v2.json"
            standardized.parent.mkdir(parents=True)
            legacy.parent.mkdir(parents=True, exist_ok=True)
            standardized.write_text("{}", encoding="utf-8")
            legacy.write_text("{}", encoding="utf-8")

            with patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs):
                resolved = cli_main._resolve_content_list("paper-123", "", "other")

        self.assertEqual(resolved, standardized.resolve())

    def test_resolve_content_list_supports_standardized_other_layout_without_explicit_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            content_list = paper_inputs / "other" / "paper-123" / "content_list_v2.json"
            content_list.parent.mkdir(parents=True)
            content_list.write_text("{}", encoding="utf-8")

            with patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs):
                resolved = cli_main._resolve_content_list("paper-123", "", "other")

        self.assertEqual(resolved, content_list.resolve())

    def test_resolve_content_list_requires_disambiguation_when_article_exists_in_multiple_disciplines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            a = paper_inputs / "computer" / "paper-123" / "content_list_v2.json"
            b = paper_inputs / "other" / "paper-123" / "content_list_v2.json"
            a.parent.mkdir(parents=True)
            b.parent.mkdir(parents=True)
            a.write_text("{}", encoding="utf-8")
            b.write_text("{}", encoding="utf-8")

            with patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs):
                with self.assertRaisesRegex(ValueError, "matches multiple content-list files"):
                    cli_main._resolve_content_list("paper-123", "", "")

    def test_load_batch_targets_supports_comments_blank_lines_and_article_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            list_path = Path(tmpdir) / "batch_articles.txt"
            list_path.write_text(
                "\n".join(
                    [
                        "# comment",
                        "",
                        "paper-123",
                        "paper-456",
                        "  paper-789  # inline comment",
                    ]
                ),
                encoding="utf-8",
            )

            targets = cli_main._load_batch_targets(list_path)

        self.assertEqual(
            targets,
            [
                cli_main.BatchArticleTarget(article="paper-123"),
                cli_main.BatchArticleTarget(article="paper-456"),
                cli_main.BatchArticleTarget(article="paper-789"),
            ],
        )

    def test_load_batch_targets_rejects_discipline_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            list_path = Path(tmpdir) / "batch_articles.txt"
            list_path.write_text("computer/paper-123\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "expected 'article' only"):
                cli_main._load_batch_targets(list_path)

    def test_cmd_batch_graph_writes_all_articles_under_shared_graph_timestamp_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            output_root = root / "output"
            discipline = "computer"
            for article in ["paper-123", "paper-456"]:
                content_list = paper_inputs / discipline / article / "content_list_v2.json"
                content_list.parent.mkdir(parents=True)
                content_list.write_text("{}", encoding="utf-8")

            list_path = root / "batch_articles.txt"
            list_path.write_text("paper-123\npaper-456\n", encoding="utf-8")
            ns = argparse.Namespace(
                list="",
                discipline="computer",
                model="",
                max_chars=120_000,
                minimality_audit=False,
                stage1_plain_json=False,
                debug_artifacts=False,
                hierarchical=False,
                compact=False,
                physics=False,
                max_label=42,
            )

            with (
                patch("scimmr.construction.cli.main._default_batch_list_path", return_value=list_path),
                patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs),
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_153045"),
                patch("scimmr.construction.cli.main.run_argument_extract") as extract_mock,
                patch("scimmr.construction.cli.main.write_interactive_html") as graph_viz_mock,
            ):
                rc = cli_main.cmd_batch_graph(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(extract_mock.call_count, 2)
        self.assertEqual(
            [call.kwargs["out_dir"] for call in extract_mock.call_args_list],
            [
                output_root / "graph" / "20260418_153045" / "computer" / "paper-123",
                output_root / "graph" / "20260418_153045" / "computer" / "paper-456",
            ],
        )
        self.assertEqual(graph_viz_mock.call_count, 2)

    def test_cmd_batch_qa_scans_graph_batch_and_writes_shared_qa_timestamp_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            discipline = "computer"
            for article in ["paper-123", "paper-456"]:
                graph_path = (
                    output_root
                    / "graph"
                    / "20260418_153045"
                    / discipline
                    / article
                    / "argument_graph.json"
                )
                graph_path.parent.mkdir(parents=True)
                graph_path.write_text(json.dumps({"article_id": article}, ensure_ascii=False), encoding="utf-8")
            ignored_dir = output_root / "graph" / "20260418_153045" / discipline / "paper-no-graph"
            ignored_dir.mkdir(parents=True)

            ns = argparse.Namespace(
                discipline="computer",
                graph_batch="20260418_153045",
                model="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                micro_question_samples=3,
                embed_assets=False,
            )

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value={"ok": True}) as qa_mock,
                patch("scimmr.construction.cli.main.write_multihop_qa_html") as qa_viz_mock,
            ):
                rc = cli_main.cmd_batch_qa(ns)
                qa_output_exists = (
                    output_root
                    / "qa"
                    / "20260418_160000"
                    / "computer"
                    / "paper-123"
                    / "multihop_qa_output.json"
                ).is_file()

        self.assertEqual(rc, 0)
        self.assertEqual(
            [call.args[0] for call in qa_mock.call_args_list],
            [
                output_root / "graph" / "20260418_153045" / "computer" / "paper-123" / "argument_graph.json",
                output_root / "graph" / "20260418_153045" / "computer" / "paper-456" / "argument_graph.json",
            ],
        )
        self.assertTrue(qa_output_exists)
        self.assertEqual(qa_viz_mock.call_count, 2)

    def test_cmd_batch_qa_accepts_graph_batch_directory_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            graph_batch_dir = output_root / "graph" / "20260418_153045" / "computer"
            graph_path = graph_batch_dir / "paper-123" / "argument_graph.json"
            graph_path.parent.mkdir(parents=True)
            graph_path.write_text('{"article_id": "paper-123"}', encoding="utf-8")
            ns = argparse.Namespace(
                discipline="computer",
                graph_batch=str(graph_batch_dir),
                model="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                micro_question_samples=3,
                embed_assets=False,
            )

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", return_value={"ok": True}) as qa_mock,
                patch("scimmr.construction.cli.main.write_multihop_qa_html"),
            ):
                rc = cli_main.cmd_batch_qa(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(qa_mock.call_args.args[0], graph_path)

    def test_cmd_batch_qa_continues_after_failed_article(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            discipline = "computer"
            bad_graph = (
                output_root
                / "graph"
                / "20260418_153045"
                / discipline
                / "paper-bad"
                / "argument_graph.json"
            )
            bad_graph.parent.mkdir(parents=True)
            bad_graph.write_text('{"article_id": "paper-bad"}', encoding="utf-8")
            ok_graph = (
                output_root
                / "graph"
                / "20260418_153045"
                / discipline
                / "paper-ok"
                / "argument_graph.json"
            )
            ok_graph.parent.mkdir(parents=True)
            ok_graph.write_text('{"article_id": "paper-ok"}', encoding="utf-8")
            ns = argparse.Namespace(
                discipline="computer",
                graph_batch="20260418_153045",
                model="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                micro_question_samples=3,
                embed_assets=False,
            )

            def _fake_run_pipeline(graph_path: Path, **_: object) -> dict[str, bool]:
                if graph_path == bad_graph:
                    raise RuntimeError("boom")
                return {"ok": True}

            with (
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260418_160000"),
                patch("scimmr.construction.cli.main.run_pipeline", side_effect=_fake_run_pipeline) as qa_mock,
                patch("scimmr.construction.cli.main.write_multihop_qa_html") as qa_viz_mock,
            ):
                rc = cli_main.cmd_batch_qa(ns)

        self.assertEqual(rc, 1)
        self.assertEqual([call.args[0] for call in qa_mock.call_args_list], [bad_graph, ok_graph])
        self.assertEqual(qa_viz_mock.call_count, 1)

    def test_cmd_batch_qa_requires_non_empty_graph_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_root = root / "output"
            graph_batch_dir = output_root / "graph" / "20260418_153045" / "computer"
            graph_batch_dir.mkdir(parents=True)
            ns = argparse.Namespace(
                discipline="computer",
                graph_batch="20260418_153045",
                model="",
                references="",
                min_figures=2,
                max_figures=5,
                no_llm=False,
                micro_question_samples=3,
                embed_assets=False,
            )

            with patch("scimmr.construction.cli.main._default_output_root", return_value=output_root):
                rc = cli_main.cmd_batch_qa(ns)

        self.assertEqual(rc, 1)

    def test_batch_graph_cli_defaults_minimality_audit_off(self) -> None:
        argv = ["batch-graph", "--discipline", "computer"]

        captured: dict[str, argparse.Namespace] = {}

        def _capture(ns: argparse.Namespace) -> int:
            captured["ns"] = ns
            return 0

        with patch("scimmr.construction.cli.main.cmd_batch_graph", side_effect=_capture):
            rc = cli_main.main(argv)

        self.assertEqual(rc, 0)
        self.assertFalse(captured["ns"].minimality_audit)

    def test_batch_graph_cli_enables_minimality_audit_when_requested(self) -> None:
        argv = ["batch-graph", "--discipline", "computer", "--minimality-audit"]

        captured: dict[str, argparse.Namespace] = {}

        def _capture(ns: argparse.Namespace) -> int:
            captured["ns"] = ns
            return 0

        with patch("scimmr.construction.cli.main.cmd_batch_graph", side_effect=_capture):
            rc = cli_main.main(argv)

        self.assertEqual(rc, 0)
        self.assertTrue(captured["ns"].minimality_audit)


class AuditMixTests(unittest.TestCase):
    def test_audit_mix_scans_recursive_timestamp_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            batch_graph = root / "20260418_153045" / "computer" / "2602.10693v2" / "argument_graph.json"
            batch_graph_2 = root / "20260418_153045" / "biology" / "paper-456" / "argument_graph.json"
            batch_graph.parent.mkdir(parents=True)
            batch_graph_2.parent.mkdir(parents=True)
            payload = json.dumps(_mixed_support_graph(), ensure_ascii=False, indent=2)
            batch_graph.write_text(payload, encoding="utf-8")
            batch_graph_2.write_text(payload, encoding="utf-8")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = audit_mix_main(["--root", str(root)])

        text = stdout.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("files scanned: 2", text)
        self.assertIn("20260418_153045/computer/2602.10693v2 | 1", text)
        self.assertIn("20260418_153045/biology/paper-456 | 1", text)


if __name__ == "__main__":
    unittest.main()
