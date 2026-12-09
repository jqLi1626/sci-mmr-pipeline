from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


_AXIS_JUDGE_SPECS: tuple[tuple[str, str], ...] = (
    ("requirement", "explicit_requirements"),
    ("reasoning", "synthesis_of_information"),
    ("communication", "communication_quality"),
    ("instruction", "instruction_following"),
    ("exploration", "extra_exploration_quality"),
)


def _latest_detailed_csv(eval_dir: Path) -> Path:
    matches = sorted(eval_dir.glob("*_detailed_eval_results*.csv"))
    if not matches:
        raise FileNotFoundError(f"no detailed eval CSV found under {eval_dir}")
    return matches[-1]


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _coerce_numeric_score(raw_label: Any, numeric_score: Any = None) -> float | None:
    if isinstance(numeric_score, (int, float)) and not isinstance(numeric_score, bool):
        value = float(numeric_score)
        if 0.0 <= value <= 1.0:
            return round(value, 4)

    label = _normalize_text(raw_label).lower()
    if label in {"yes", "strong"}:
        return 1.0
    if label in {"partial", "weak"}:
        return 0.5
    if label == "no":
        return 0.0
    return None


def _load_results_index(
    results_json_path: Path,
    cache: dict[Path, dict[tuple[str, str], dict[str, Any]]],
) -> dict[tuple[str, str], dict[str, Any]]:
    cached = cache.get(results_json_path)
    if cached is not None:
        return cached

    data = json.loads(results_json_path.read_text(encoding="utf-8"))
    index: dict[tuple[str, str], dict[str, Any]] = {}
    if isinstance(data, list):
        for entry in data:
            if not isinstance(entry, dict):
                continue
            sample_id = _normalize_text(entry.get("sample_id"))
            setting = _normalize_text(entry.get("setting"))
            if sample_id and setting:
                index[(sample_id, setting)] = entry
    cache[results_json_path] = index
    return index


def _base_atom_record(row: dict[str, str]) -> dict[str, Any]:
    return {
        "eval_batch_name": row.get("eval_batch_name", ""),
        "run_model": row.get("run_model", ""),
        "judge_model": row.get("judge_model", ""),
        "discipline": row.get("discipline", ""),
        "article": row.get("article", ""),
        "sample_id": row.get("sample_id", ""),
        "candidate_id": row.get("candidate_id", ""),
        "setting": row.get("setting", ""),
        "results_json_path": row.get("results_json_path", ""),
        "answer_has_answer": row.get("answer_has_answer", ""),
        "answer_text_length": row.get("answer_text_length", ""),
    }


def _append_item_score_atoms(
    atom_rows: list[dict[str, Any]],
    *,
    base: dict[str, Any],
    judge_name: str,
    axis_name: str,
    atom_type: str,
    item_scores: dict[str, Any],
) -> None:
    for item_key, entry in item_scores.items():
        if not isinstance(entry, dict):
            continue
        raw_label = _normalize_text(entry.get("raw_label")).lower()
        numeric_score = _coerce_numeric_score(raw_label, entry.get("numeric_score"))
        atom_rows.append(
            {
                **base,
                "judge_name": judge_name,
                "axis_name": axis_name,
                "atom_type": atom_type,
                "atom_key": item_key,
                "step_index": "",
                "raw_label": raw_label,
                "numeric_score": numeric_score,
            }
        )


def _append_graph_atoms(
    atom_rows: list[dict[str, Any]],
    *,
    base: dict[str, Any],
    graph_judge: dict[str, Any],
) -> None:
    graph_specs = (
        ("evidence_node_judgments", "graph_evidence_node"),
        ("intermediate_claim_judgments", "graph_intermediate_claim"),
    )
    for field_name, atom_type in graph_specs:
        judgments = graph_judge.get(field_name) or []
        if not isinstance(judgments, list):
            continue
        for judgment in judgments:
            if not isinstance(judgment, dict):
                continue
            raw_label = _normalize_text(judgment.get("raw_label")).lower()
            atom_rows.append(
                {
                    **base,
                    "judge_name": "graph",
                    "axis_name": "",
                    "atom_type": atom_type,
                    "atom_key": _normalize_text(judgment.get("node_id")),
                    "step_index": "",
                    "raw_label": raw_label,
                    "numeric_score": _coerce_numeric_score(raw_label),
                }
            )


def _append_tool_use_atoms(
    atom_rows: list[dict[str, Any]],
    *,
    base: dict[str, Any],
    tool_use_judge: dict[str, Any],
) -> None:
    judged_steps = tool_use_judge.get("judged_steps") or []
    if not isinstance(judged_steps, list):
        return
    for step in judged_steps:
        if not isinstance(step, dict):
            continue
        step_index = step.get("step_index", "")
        item_scores = step.get("item_scores") or {}
        if not isinstance(item_scores, dict):
            continue
        for item_key, entry in item_scores.items():
            if not isinstance(entry, dict):
                continue
            raw_label = _normalize_text(entry.get("raw_label")).lower()
            numeric_score = _coerce_numeric_score(raw_label, entry.get("numeric_score"))
            atom_rows.append(
                {
                    **base,
                    "judge_name": "tool_use",
                    "axis_name": "",
                    "atom_type": "tool_use_step_item",
                    "atom_key": item_key,
                    "step_index": step_index,
                    "raw_label": raw_label,
                    "numeric_score": numeric_score,
                }
            )


def extract_atom_rows(csv_path: Path) -> list[dict[str, Any]]:
    rows = _read_csv_rows(csv_path)
    cache: dict[Path, dict[tuple[str, str], dict[str, Any]]] = {}
    atom_rows: list[dict[str, Any]] = []

    for row in rows:
        results_json_text = _normalize_text(row.get("results_json_path"))
        if not results_json_text:
            continue
        results_json_path = Path(results_json_text)
        if not results_json_path.is_file():
            continue

        result_index = _load_results_index(results_json_path, cache)
        result = result_index.get((_normalize_text(row.get("sample_id")), _normalize_text(row.get("setting"))))
        if not isinstance(result, dict):
            continue

        llm_judge = result.get("llm_judge") or {}
        if not isinstance(llm_judge, dict):
            continue

        base = _base_atom_record(row)

        for judge_name, axis_name in _AXIS_JUDGE_SPECS:
            judge_result = llm_judge.get(judge_name) or {}
            if not isinstance(judge_result, dict):
                continue
            item_scores = judge_result.get("item_scores") or {}
            if not isinstance(item_scores, dict):
                continue
            _append_item_score_atoms(
                atom_rows,
                base=base,
                judge_name=judge_name,
                axis_name=axis_name,
                atom_type="axis_item",
                item_scores=item_scores,
            )

        correctness_judge = llm_judge.get("correctness") or {}
        if isinstance(correctness_judge, dict):
            item_scores = correctness_judge.get("item_scores") or {}
            if isinstance(item_scores, dict):
                _append_item_score_atoms(
                    atom_rows,
                    base=base,
                    judge_name="correctness",
                    axis_name="",
                    atom_type="correctness_item",
                    item_scores=item_scores,
                )

        graph_judge = llm_judge.get("graph") or {}
        if isinstance(graph_judge, dict):
            _append_graph_atoms(atom_rows, base=base, graph_judge=graph_judge)

        tool_use_judge = llm_judge.get("tool_use") or {}
        if isinstance(tool_use_judge, dict):
            _append_tool_use_atoms(atom_rows, base=base, tool_use_judge=tool_use_judge)

    return atom_rows


def summarize_atom_rows(
    atom_rows: list[dict[str, Any]],
    *,
    group_fields: list[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in atom_rows:
        grouped[tuple(row.get(field, "") for field in group_fields)].append(row)

    summaries: list[dict[str, Any]] = []
    for group_key, rows in sorted(grouped.items()):
        labels = Counter(_normalize_text(row.get("raw_label")).lower() for row in rows)
        scored = [
            float(row["numeric_score"])
            for row in rows
            if isinstance(row.get("numeric_score"), (int, float)) and not isinstance(row.get("numeric_score"), bool)
        ]
        summary = {field: value for field, value in zip(group_fields, group_key)}
        summary.update(
            {
                "row_count": len(rows),
                "sample_count": len({row.get("sample_id", "") for row in rows}),
                "scored_row_count": len(scored),
                "mean_numeric_score": round(sum(scored) / len(scored), 4) if scored else "",
                "yes_count": labels.get("yes", 0),
                "partial_count": labels.get("partial", 0),
                "no_count": labels.get("no", 0),
                "null_or_blank_count": labels.get("", 0) + labels.get("null", 0),
            }
        )
        summaries.append(summary)
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_atom_outputs(
    *,
    csv_path: Path,
    out_dir: Path,
    atom_rows: list[dict[str, Any]],
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    atom_fieldnames = [
        "eval_batch_name",
        "run_model",
        "judge_model",
        "discipline",
        "article",
        "sample_id",
        "candidate_id",
        "setting",
        "results_json_path",
        "answer_has_answer",
        "answer_text_length",
        "judge_name",
        "axis_name",
        "atom_type",
        "atom_key",
        "step_index",
        "raw_label",
        "numeric_score",
    ]
    atom_path = out_dir / "01_llm_judge_atom_rows.csv"
    _write_csv(atom_path, atom_rows, atom_fieldnames)

    summary_by_item = summarize_atom_rows(
        atom_rows,
        group_fields=["run_model", "judge_model", "judge_name", "axis_name", "atom_type", "atom_key"],
    )
    summary_by_item_path = out_dir / "02_llm_judge_atom_summary_by_item.csv"
    _write_csv(
        summary_by_item_path,
        summary_by_item,
        [
            "run_model",
            "judge_model",
            "judge_name",
            "axis_name",
            "atom_type",
            "atom_key",
            "row_count",
            "sample_count",
            "scored_row_count",
            "mean_numeric_score",
            "yes_count",
            "partial_count",
            "no_count",
            "null_or_blank_count",
        ],
    )

    summary_by_source = summarize_atom_rows(
        atom_rows,
        group_fields=["run_model", "judge_model", "judge_name", "axis_name", "atom_type"],
    )
    summary_by_source_path = out_dir / "03_llm_judge_atom_summary_by_source.csv"
    _write_csv(
        summary_by_source_path,
        summary_by_source,
        [
            "run_model",
            "judge_model",
            "judge_name",
            "axis_name",
            "atom_type",
            "row_count",
            "sample_count",
            "scored_row_count",
            "mean_numeric_score",
            "yes_count",
            "partial_count",
            "no_count",
            "null_or_blank_count",
        ],
    )

    manifest_path = out_dir / "manifest.json"
    manifest = {
        "input_csv": str(csv_path),
        "output_dir": str(out_dir),
        "atom_row_count": len(atom_rows),
        "files": [
            {"path": str(atom_path), "name": atom_path.name},
            {"path": str(summary_by_item_path), "name": summary_by_item_path.name},
            {"path": str(summary_by_source_path), "name": summary_by_source_path.name},
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return [atom_path, summary_by_item_path, summary_by_source_path, manifest_path]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export bottom-level LLM judge atomic decisions from detailed evaluation results."
    )
    parser.add_argument("--csv", type=Path, default=None, help="Path to detailed evaluation CSV.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save output CSVs.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    eval_dir = repo_root / "data" / "output" / "evaluation"
    csv_path = args.csv or _latest_detailed_csv(eval_dir)
    out_dir = args.out_dir or (csv_path.parent / f"{csv_path.stem}_llm_judge_atoms")

    atom_rows = extract_atom_rows(csv_path)
    outputs = write_atom_outputs(csv_path=csv_path, out_dir=out_dir, atom_rows=atom_rows)

    for output in outputs:
        print(output)
    print(f"atom_rows={len(atom_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
