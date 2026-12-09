from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


POINT_SPECS: list[dict[str, str]] = [
    {"group_name": "Graph", "judge_name": "graph", "point_key": "graph_evidence_node", "description": "证据节点是否被答案实质覆盖"},
    {"group_name": "Graph", "judge_name": "graph", "point_key": "graph_intermediate_claim", "description": "中间结论节点是否被答案实质覆盖"},
    {"group_name": "Requirement", "judge_name": "requirement", "point_key": "answers_main_question", "description": "是否直接回答主问题"},
    {"group_name": "Requirement", "judge_name": "requirement", "point_key": "covers_requested_joint_reading_or_comparison", "description": "是否完成题目要求的联合阅读/比较"},
    {"group_name": "Requirement", "judge_name": "requirement", "point_key": "states_requested_overall_takeaway", "description": "是否给出题目要求的整体结论/takeaway"},
    {"group_name": "Requirement", "judge_name": "requirement", "point_key": "addresses_key_requested_dimension", "description": "是否覆盖题目点名要求的关键维度"},
    {"group_name": "Requirement", "judge_name": "requirement", "point_key": "includes_question_required_condition_or_scope", "description": "是否保持在题目要求的条件/范围内"},
    {"group_name": "Reasoning", "judge_name": "reasoning", "point_key": "combines_multiple_required_evidence_points", "description": "是否把多个证据点真正合并使用"},
    {"group_name": "Reasoning", "judge_name": "reasoning", "point_key": "explains_relation_between_evidence_points", "description": "是否解释证据点之间的关系"},
    {"group_name": "Reasoning", "judge_name": "reasoning", "point_key": "integrates_evidence_into_one_coherent_conclusion", "description": "是否把证据整合成一个连贯结论"},
    {"group_name": "Reasoning", "judge_name": "reasoning", "point_key": "handles_required_tradeoff_or_qualification", "description": "是否处理必要的 tradeoff / 限定条件"},
    {"group_name": "Reasoning", "judge_name": "reasoning", "point_key": "uses_intermediate_reasoning_when_needed", "description": "是否在需要时补出中间推理桥接"},
    {"group_name": "Reasoning", "judge_name": "reasoning", "point_key": "avoids_non_sequitur_or_disconnected_inference", "description": "是否避免不连贯/不成立的推断"},
    {"group_name": "Communication", "judge_name": "communication", "point_key": "has_clear_structure_and_progression", "description": "表达结构是否清晰、有推进"},
    {"group_name": "Communication", "judge_name": "communication", "point_key": "uses_scientifically_precise_language", "description": "语言是否科学且精确"},
    {"group_name": "Communication", "judge_name": "communication", "point_key": "is_internally_consistent", "description": "表述是否自洽无自相矛盾"},
    {"group_name": "Communication", "judge_name": "communication", "point_key": "is_concise_without_losing_core_content", "description": "是否简洁但不丢核心内容"},
    {"group_name": "Communication", "judge_name": "communication", "point_key": "distinguishes_observation_vs_interpretation_clearly", "description": "是否区分观察事实与解释"},
    {"group_name": "Instruction", "judge_name": "instruction", "point_key": "stays_on_scope", "description": "是否不跑题"},
    {"group_name": "Instruction", "judge_name": "instruction", "point_key": "does_not_present_speculation_as_fact", "description": "是否不把猜测当事实"},
    {"group_name": "Instruction", "judge_name": "instruction", "point_key": "follows_requested_answer_style_or_constraint", "description": "是否遵守题目要求的回答形式/约束"},
    {"group_name": "Instruction", "judge_name": "instruction", "point_key": "does_not_ignore_explicit_task_constraints", "description": "是否不忽略显式任务约束"},
    {"group_name": "Exploration", "judge_name": "exploration", "point_key": "adds_nontrivial_extension_beyond_direct_answer", "description": "是否在直接回答之外提供非平凡扩展"},
    {"group_name": "Exploration", "judge_name": "exploration", "point_key": "extension_targets_relevant_scientific_question", "description": "扩展是否瞄准相关科学问题"},
    {"group_name": "Exploration", "judge_name": "exploration", "point_key": "extension_is_supported_or_explicitly_qualified", "description": "扩展是否有支持或明确限定"},
    {"group_name": "Exploration", "judge_name": "exploration", "point_key": "extension_adds_interpretive_value", "description": "扩展是否增加解释价值"},
    {"group_name": "Exploration", "judge_name": "exploration", "point_key": "extension_identifies_limitation_or_alternative_or_open_question", "description": "扩展是否指出局限/替代解释/开放问题"},
    {"group_name": "Exploration", "judge_name": "exploration", "point_key": "extension_suggests_useful_followup_action_or_experiment", "description": "扩展是否提出有用的后续动作/实验"},
    {"group_name": "Correctness", "judge_name": "correctness", "point_key": "gives_final_conclusion_to_question", "description": "是否给出面向问题的最终结论"},
    {"group_name": "Correctness", "judge_name": "correctness", "point_key": "matches_gold_final_claim", "description": "最终结论是否与 gold standard answer 一致"},
    {"group_name": "Correctness", "judge_name": "correctness", "point_key": "preserves_direction_polarity_comparison", "description": "是否保持方向/极性/比较关系"},
    {"group_name": "Correctness", "judge_name": "correctness", "point_key": "does_not_make_materially_conflicting_conclusion", "description": "是否没有给出实质冲突结论"},
    {"group_name": "ToolUse", "judge_name": "tool_use", "point_key": "closes_real_evidence_gap", "description": "该工具动作是否真的弥补证据缺口"},
    {"group_name": "ToolUse", "judge_name": "tool_use", "point_key": "action_type_is_appropriate_for_gap", "description": "动作类型是否匹配当前缺口"},
    {"group_name": "ToolUse", "judge_name": "tool_use", "point_key": "non_redundant", "description": "该动作是否不冗余"},
    {"group_name": "ToolUse", "judge_name": "tool_use", "point_key": "later_used_in_reasoning_or_answer", "description": "该动作结果是否后来被用于推理或回答"},
]

GROUP_COLORS = {
    "Graph": "#4c78a8",
    "Requirement": "#f58518",
    "Reasoning": "#54a24b",
    "Communication": "#e45756",
    "Instruction": "#72b7b2",
    "Exploration": "#b279a2",
    "Correctness": "#ff9da6",
    "ToolUse": "#9d755d",
}


def _latest_atom_csv(eval_dir: Path) -> Path:
    matches = sorted(eval_dir.glob("*_llm_judge_atoms/01_llm_judge_atom_rows.csv"))
    if not matches:
        raise FileNotFoundError(f"no llm judge atom CSV found under {eval_dir}")
    return matches[-1]


def _prepare_frame(atom_csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(atom_csv_path)
    df["numeric_score"] = pd.to_numeric(df["numeric_score"], errors="coerce")
    if "answer_text_length" in df.columns:
        df["answer_text_length"] = pd.to_numeric(df["answer_text_length"], errors="coerce").fillna(0)
    else:
        df["answer_text_length"] = 0
    if "answer_has_answer" in df.columns:
        df["answer_has_answer"] = (
            df["answer_has_answer"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "yes"})
        )
    else:
        df["answer_has_answer"] = df["answer_text_length"] > 0
    for column in ["run_model", "judge_model", "sample_id", "judge_name", "atom_type", "atom_key", "step_index"]:
        df[column] = df[column].fillna("").astype(str)
    return df


def _point_key(row: pd.Series) -> str:
    if row["judge_name"] == "graph":
        return row["atom_type"]
    return row["atom_key"]


def _consistency_bucket(exact_rate: float | None, mean_std: float | None) -> str:
    if exact_rate is None:
        return "insufficient"
    if exact_rate >= 0.85 and (mean_std or 0.0) <= 0.05:
        return "high"
    if exact_rate >= 0.70 and (mean_std or 0.0) <= 0.10:
        return "medium"
    return "low"


def _collapse_bucket(full_rate: float, zero_rate: float) -> str:
    strongest = max(full_rate, zero_rate)
    if strongest >= 0.80:
        return "strong"
    if strongest >= 0.60:
        return "moderate"
    return "weak"


def _analyze_points(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for spec in POINT_SPECS:
        judge_name = spec["judge_name"]
        point_key = spec["point_key"]
        if judge_name == "graph":
            part = df[(df["judge_name"] == "graph") & (df["atom_type"] == point_key)].copy()
        else:
            part = df[(df["judge_name"] == judge_name) & (df["atom_key"] == point_key)].copy()

        scored = part[part["numeric_score"].notna()].copy()
        grouped = (
            scored.groupby(
                ["run_model", "sample_id", "atom_type", "atom_key", "step_index"],
                sort=True,
            )["numeric_score"]
            .apply(list)
            .tolist()
        )
        comparable = [values for values in grouped if len(values) >= 2]

        exact_rate: float | None = None
        mean_std: float | None = None
        if comparable:
            exact_rate = sum(len(set(values)) == 1 for values in comparable) / len(comparable)
            stds = []
            for values in comparable:
                mean_value = sum(values) / len(values)
                variance = sum((value - mean_value) ** 2 for value in values) / len(values)
                stds.append(variance ** 0.5)
            mean_std = sum(stds) / len(stds)

        full_rate = float((scored["numeric_score"] == 1.0).mean()) if not scored.empty else 0.0
        partial_rate = float((scored["numeric_score"] == 0.5).mean()) if not scored.empty else 0.0
        zero_rate = float((scored["numeric_score"] == 0.0).mean()) if not scored.empty else 0.0
        signed_collapse = full_rate - zero_rate
        collapse_strength = max(full_rate, zero_rate)
        if full_rate > zero_rate:
            collapse_direction = "full"
        elif zero_rate > full_rate:
            collapse_direction = "zero"
        else:
            collapse_direction = "balanced"

        records.append(
            {
                "group_name": spec["group_name"],
                "judge_name": judge_name,
                "point_key": point_key,
                "description": spec["description"],
                "comparable_group_count": len(comparable),
                "scored_row_count": int(len(scored)),
                "null_row_count": int(part["numeric_score"].isna().sum()),
                "exact_agreement_rate": round(exact_rate, 4) if exact_rate is not None else "",
                "mean_std_across_judges": round(mean_std, 4) if mean_std is not None else "",
                "consistency_bucket": _consistency_bucket(exact_rate, mean_std),
                "full_score_rate": round(full_rate, 4),
                "partial_score_rate": round(partial_rate, 4),
                "zero_score_rate": round(zero_rate, 4),
                "signed_collapse_score": round(signed_collapse, 4),
                "collapse_strength": round(collapse_strength, 4),
                "collapse_direction": collapse_direction,
                "collapse_bucket": _collapse_bucket(full_rate, zero_rate),
            }
        )

    return pd.DataFrame(records)


def _plot_matrix(summary_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 8.5))
    for group_name, part in summary_df.groupby("group_name", sort=False):
        ax.scatter(
            part["exact_agreement_rate"],
            part["signed_collapse_score"],
            s=70,
            label=group_name,
            color=GROUP_COLORS.get(group_name, "#4c78a8"),
            alpha=0.9,
            edgecolors="white",
            linewidths=0.8,
        )
        for row in part.itertuples(index=False):
            label = str(row.point_key).replace("graph_", "").replace("extension_", "").replace("_", " ")
            ax.annotate(label, (row.exact_agreement_rate, row.signed_collapse_score), xytext=(5, 4), textcoords="offset points", fontsize=8)

    ax.axvline(0.85, color="#9ca3af", linestyle="--", linewidth=1.0)
    ax.axvline(0.70, color="#d1d5db", linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color="#6b7280", linestyle="-", linewidth=1.0)
    ax.axhline(0.60, color="#d1d5db", linestyle="--", linewidth=1.0)
    ax.axhline(-0.60, color="#d1d5db", linestyle="--", linewidth=1.0)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_xlabel("Same-result agreement across judge models")
    ax.set_ylabel("Signed collapse score (+1 = always full, -1 = always zero)")
    ax.set_title("Bottom-level LLM judge points: agreement vs score collapse (answered samples only)")
    ax.legend(title="", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def _write_outputs(out_dir: Path, atom_csv_path: Path, summary_df: pd.DataFrame) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "01_llm_judge_atom_matrix_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    plot_path = out_dir / "02_llm_judge_atom_matrix_scatter.png"
    _plot_matrix(summary_df, plot_path)

    manifest_path = out_dir / "manifest.json"
    manifest = {
        "input_atom_csv": str(atom_csv_path),
        "output_dir": str(out_dir),
        "answer_filter": "answered_only",
        "files": [
            {"path": str(summary_path), "name": summary_path.name},
            {"path": str(plot_path), "name": plot_path.name},
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return [summary_path, plot_path, manifest_path]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize bottom-level LLM judge points by judge agreement and score collapse."
    )
    parser.add_argument("--atoms-csv", type=Path, default=None, help="Path to 01_llm_judge_atom_rows.csv.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save outputs.")
    parser.add_argument(
        "--include-no-answer",
        action="store_true",
        help="Include records from samples without a final answer. Default is to exclude them.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    eval_dir = repo_root / "data" / "output" / "evaluation"
    atom_csv_path = args.atoms_csv or _latest_atom_csv(eval_dir)
    out_dir = args.out_dir or (atom_csv_path.parent / f"{atom_csv_path.parent.name}_matrix")

    df = _prepare_frame(atom_csv_path)
    if not args.include_no_answer:
        df = df[df["answer_has_answer"]].copy()

    summary_df = _analyze_points(df)
    outputs = _write_outputs(out_dir, atom_csv_path, summary_df)
    for output in outputs:
        print(output)
    print(f"points={len(summary_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
