from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scimmr.evaluation.export_llm_judge_atoms import extract_atom_rows, summarize_atom_rows


class ExportLLMJudgeAtomsTests(unittest.TestCase):
    def test_extracts_bottom_level_llm_judge_atoms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            results_json_path = tmp / "results.json"
            results_json_path.write_text(
                json.dumps(
                    [
                        {
                            "sample_id": "paper:root",
                            "setting": "full_agent",
                            "llm_judge": {
                                "requirement": {
                                    "axis_name": "explicit_requirements",
                                    "axis_score": 0.75,
                                    "item_scores": {
                                        "answers_main_question": {"raw_label": "yes", "numeric_score": 1.0},
                                        "addresses_key_requested_dimension": {"raw_label": "partial", "numeric_score": 0.5},
                                    },
                                },
                                "correctness": {
                                    "final_claim_correct": False,
                                    "item_scores": {
                                        "matches_gold_final_claim": {"raw_label": "no", "numeric_score": 0.0},
                                    },
                                },
                                "graph": {
                                    "evidence_node_judgments": [{"node_id": "evidence_1", "raw_label": "yes"}],
                                    "intermediate_claim_judgments": [{"node_id": "claim_1", "raw_label": "no"}],
                                },
                                "tool_use": {
                                    "judged_steps": [
                                        {
                                            "step_index": 2,
                                            "item_scores": {
                                                "non_redundant": {"raw_label": "yes", "numeric_score": 1.0},
                                            },
                                        }
                                    ]
                                },
                            },
                        }
                    ]
                ),
                encoding="utf-8",
            )

            csv_path = tmp / "detailed.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "eval_batch_name",
                        "run_model",
                        "judge_model",
                        "discipline",
                        "article",
                        "sample_id",
                        "candidate_id",
                        "setting",
                        "results_json_path",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "eval_batch_name": "batch_a",
                        "run_model": "runner-x",
                        "judge_model": "judge-y",
                        "discipline": "computer",
                        "article": "paper",
                        "sample_id": "paper:root",
                        "candidate_id": "root",
                        "setting": "full_agent",
                        "results_json_path": str(results_json_path),
                    }
                )

            atom_rows = extract_atom_rows(csv_path)
            self.assertEqual(len(atom_rows), 6)

            atom_index = {(row["judge_name"], row["atom_type"], row["atom_key"]): row for row in atom_rows}
            self.assertEqual(
                atom_index[("requirement", "axis_item", "answers_main_question")]["numeric_score"],
                1.0,
            )
            self.assertEqual(
                atom_index[("requirement", "axis_item", "addresses_key_requested_dimension")]["numeric_score"],
                0.5,
            )
            self.assertEqual(
                atom_index[("correctness", "correctness_item", "matches_gold_final_claim")]["raw_label"],
                "no",
            )
            self.assertEqual(
                atom_index[("graph", "graph_evidence_node", "evidence_1")]["numeric_score"],
                1.0,
            )
            self.assertEqual(
                atom_index[("graph", "graph_intermediate_claim", "claim_1")]["numeric_score"],
                0.0,
            )
            tool_use_row = atom_index[("tool_use", "tool_use_step_item", "non_redundant")]
            self.assertEqual(tool_use_row["step_index"], 2)
            self.assertEqual(tool_use_row["numeric_score"], 1.0)

    def test_summarizes_atom_rows(self) -> None:
        atom_rows = [
            {
                "run_model": "runner-x",
                "judge_model": "judge-y",
                "judge_name": "requirement",
                "axis_name": "explicit_requirements",
                "atom_type": "axis_item",
                "atom_key": "answers_main_question",
                "sample_id": "s1",
                "raw_label": "yes",
                "numeric_score": 1.0,
            },
            {
                "run_model": "runner-x",
                "judge_model": "judge-y",
                "judge_name": "requirement",
                "axis_name": "explicit_requirements",
                "atom_type": "axis_item",
                "atom_key": "answers_main_question",
                "sample_id": "s2",
                "raw_label": "partial",
                "numeric_score": 0.5,
            },
            {
                "run_model": "runner-x",
                "judge_model": "judge-y",
                "judge_name": "requirement",
                "axis_name": "explicit_requirements",
                "atom_type": "axis_item",
                "atom_key": "answers_main_question",
                "sample_id": "s3",
                "raw_label": "no",
                "numeric_score": 0.0,
            },
        ]

        summary = summarize_atom_rows(
            atom_rows,
            group_fields=["run_model", "judge_model", "judge_name", "axis_name", "atom_type", "atom_key"],
        )
        self.assertEqual(len(summary), 1)
        row = summary[0]
        self.assertEqual(row["row_count"], 3)
        self.assertEqual(row["sample_count"], 3)
        self.assertEqual(row["mean_numeric_score"], 0.5)
        self.assertEqual(row["yes_count"], 1)
        self.assertEqual(row["partial_count"], 1)
        self.assertEqual(row["no_count"], 1)


if __name__ == "__main__":
    unittest.main()
