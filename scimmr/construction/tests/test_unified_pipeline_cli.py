from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scimmr.construction.cli import main as cli_main


class FigureQaCliTests(unittest.TestCase):
    def test_cmd_extract_recursively_scans_input_dir_and_writes_new_graph_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            paper_inputs = root / "paper_inputs"
            output_root = root / "output"
            for article in ("paper-a", "paper-b"):
                content_list = paper_inputs / "computer" / article / "content_list_v2.json"
                content_list.parent.mkdir(parents=True)
                content_list.write_text("{}", encoding="utf-8")
            ns = argparse.Namespace(
                article="",
                input_dir=str(paper_inputs / "computer"),
                discipline="",
                content_list="",
                out="",
                model="",
                max_chars=120_000,
                minimality_audit=False,
                stage1_plain_json=False,
                debug_artifacts=False,
            )

            with (
                patch("scimmr.construction.cli.main._paper_inputs_root", return_value=paper_inputs),
                patch("scimmr.construction.cli.main._default_output_root", return_value=output_root),
                patch("scimmr.construction.cli.main._timestamp_dir_name", return_value="20260519_101500"),
                patch("scimmr.construction.cli.main.run_argument_extract") as extract_mock,
            ):
                rc = cli_main.cmd_extract(ns)

        self.assertEqual(rc, 0)
        self.assertEqual(
            [call.kwargs["out_dir"] for call in extract_mock.call_args_list],
            [
                output_root / "graph" / "20260519_101500" / "computer" / "paper-a",
                output_root / "graph" / "20260519_101500" / "computer" / "paper-b",
            ],
        )

    def test_main_no_longer_exposes_run_or_evaluate_subcommands(self) -> None:
        with self.assertRaises(SystemExit):
            cli_main.main(["run", "--input-dir", "/tmp/qa"])
        with self.assertRaises(SystemExit):
            cli_main.main(["evaluate", "--input-dir", "/tmp/run"])

if __name__ == "__main__":
    unittest.main()
