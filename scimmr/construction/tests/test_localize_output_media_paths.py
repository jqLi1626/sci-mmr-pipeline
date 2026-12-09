from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scimmr.construction.tools.localize_output_media_paths import migrate_roots


class LocalizeOutputMediaPathsTests(unittest.TestCase):
    def test_migrate_roots_localizes_content_and_output_path_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs_root = root / "paper_inputs"
            content_path = paper_inputs_root / "physics" / "paper-123" / "content_list_v2.json"
            content_path.parent.mkdir(parents=True)
            content_path.write_text("[]", encoding="utf-8")

            output_root = root / "output"
            graph_dir = output_root / "graph" / "physics" / "20260519_120000" / "paper-123"
            graph_dir.mkdir(parents=True)
            graph_path = graph_dir / "argument_graph.json"
            graph_path.write_text(
                json.dumps(
                    {
                        "article_id": "paper-123",
                        "discipline": "physics",
                        "content_list_path": str(content_path.resolve()),
                        "nodes": [],
                        "edges": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            qa_dir = output_root / "qa" / "physics" / "20260519_130000" / "paper-123" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_path = qa_dir / "multihop_qa_output.json"
            qa_path.write_text(
                json.dumps(
                    {
                        "article_id": "paper-123",
                        "discipline": "physics",
                        "source_graph": str(graph_path.resolve()),
                        "output_json_path": str(qa_path.resolve()),
                        "output_html_path": str(qa_path.with_suffix(".html").resolve()),
                        "subgraph": {"nodes": [], "edges": []},
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            with patch(
                "scimmr.construction.tools.localize_output_media_paths._paper_inputs_root",
                return_value=paper_inputs_root,
            ):
                stats = migrate_roots([output_root], write=True)

            saved_graph = json.loads(graph_path.read_text(encoding="utf-8"))
            saved_qa = json.loads(qa_path.read_text(encoding="utf-8"))

        self.assertEqual(stats.unresolved_values, 0)
        self.assertEqual(
            saved_graph["content_list_path"],
            os.path.relpath(content_path.resolve(), start=graph_dir.resolve()).replace("\\", "/"),
        )
        self.assertEqual(
            saved_qa["source_graph"],
            os.path.relpath(graph_path.resolve(), start=qa_dir.resolve()).replace("\\", "/"),
        )
        self.assertEqual(saved_qa["output_json_path"], "multihop_qa_output.json")
        self.assertEqual(saved_qa["output_html_path"], "multihop_qa_output.html")

    def test_migrate_roots_localizes_nested_retrieval_and_legacy_markdown_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs_root = root / "paper_inputs"
            markdown_path = paper_inputs_root / "test" / "paper-456" / "full.md"
            markdown_path.parent.mkdir(parents=True)
            markdown_path.write_text("# paper-456\n", encoding="utf-8")

            output_root = root / "output"
            graph_dir = output_root / "graph" / "physics" / "paper-456"
            graph_dir.mkdir(parents=True)
            graph_path = graph_dir / "argument_graph.json"
            graph_path.write_text(
                json.dumps(
                    {
                        "article_id": "paper-456",
                        "discipline": "physics",
                        "meta": {
                            "markdown_path_used": str(
                                (paper_inputs_root / "02_parsed_docs" / "paper-456" / "full.md").resolve()
                            )
                        },
                        "nodes": [],
                        "edges": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            qa_dir = output_root / "qa_science_tool_check" / "physics" / "paper-456" / "candidate_01"
            qa_dir.mkdir(parents=True)
            qa_path = qa_dir / "multihop_qa_output.json"
            qa_path.write_text(
                json.dumps(
                    {
                        "article_id": "paper-456",
                        "discipline": "physics",
                        "source_graph": str(graph_path.resolve()),
                        "science_tool_execution_artifact": {
                            "source_retrieval_artifact": str(
                                (
                                    output_root
                                    / "graph"
                                    / "physics"
                                    / "20260519_120000"
                                    / "paper-456"
                                    / "argument_graph.json"
                                ).resolve()
                            )
                        },
                        "subgraph": {"nodes": [], "edges": []},
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            with patch(
                "scimmr.construction.tools.localize_output_media_paths._paper_inputs_root",
                return_value=paper_inputs_root,
            ):
                stats = migrate_roots([output_root], write=True)

            saved_graph = json.loads(graph_path.read_text(encoding="utf-8"))
            saved_qa = json.loads(qa_path.read_text(encoding="utf-8"))

        self.assertEqual(stats.unresolved_values, 0)
        self.assertEqual(
            saved_graph["meta"]["markdown_path_used"],
            os.path.relpath(markdown_path.resolve(), start=graph_dir.resolve()).replace("\\", "/"),
        )
        self.assertEqual(
            saved_qa["science_tool_execution_artifact"]["source_retrieval_artifact"],
            os.path.relpath(graph_path.resolve(), start=qa_dir.resolve()).replace("\\", "/"),
        )


if __name__ == "__main__":
    unittest.main()
