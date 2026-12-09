from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import seaborn as sns


REUSABLE_ITEM_ORDER: list[tuple[str, str, str]] = [
    ("requirement", "answers_main_question", "Req: answers main question"),
    ("requirement", "covers_requested_joint_reading_or_comparison", "Req: joint reading / comparison"),
    ("requirement", "states_requested_overall_takeaway", "Req: overall takeaway"),
    ("requirement", "addresses_key_requested_dimension", "Req: key requested dimension"),
    ("requirement", "includes_question_required_condition_or_scope", "Req: condition / scope"),
    ("reasoning", "combines_multiple_required_evidence_points", "Reason: combine evidence"),
    ("reasoning", "explains_relation_between_evidence_points", "Reason: explain evidence relation"),
    ("reasoning", "integrates_evidence_into_one_coherent_conclusion", "Reason: coherent conclusion"),
    ("reasoning", "handles_required_tradeoff_or_qualification", "Reason: tradeoff / qualification"),
    ("reasoning", "uses_intermediate_reasoning_when_needed", "Reason: intermediate reasoning"),
    ("reasoning", "avoids_non_sequitur_or_disconnected_inference", "Reason: no non sequitur"),
    ("communication", "has_clear_structure_and_progression", "Comm: clear structure"),
    ("communication", "uses_scientifically_precise_language", "Comm: precise language"),
    ("communication", "is_internally_consistent", "Comm: internally consistent"),
    ("communication", "is_concise_without_losing_core_content", "Comm: concise with content"),
    ("communication", "distinguishes_observation_vs_interpretation_clearly", "Comm: obs vs interp"),
    ("instruction", "stays_on_scope", "Instr: stays on scope"),
    ("instruction", "does_not_present_speculation_as_fact", "Instr: no speculation as fact"),
    ("instruction", "follows_requested_answer_style_or_constraint", "Instr: follows requested style"),
    ("instruction", "does_not_ignore_explicit_task_constraints", "Instr: obeys constraints"),
    ("exploration", "adds_nontrivial_extension_beyond_direct_answer", "Expl: adds extension"),
    ("exploration", "extension_targets_relevant_scientific_question", "Expl: relevant target"),
    ("exploration", "extension_is_supported_or_explicitly_qualified", "Expl: supported / qualified"),
    ("exploration", "extension_adds_interpretive_value", "Expl: interpretive value"),
    ("exploration", "extension_identifies_limitation_or_alternative_or_open_question", "Expl: limitation / alternative"),
    ("exploration", "extension_suggests_useful_followup_action_or_experiment", "Expl: useful follow-up"),
    ("correctness", "gives_final_conclusion_to_question", "Corr: final conclusion"),
    ("correctness", "matches_gold_final_claim", "Corr: matches gold standard answer"),
    ("correctness", "preserves_direction_polarity_comparison", "Corr: preserves direction"),
    ("correctness", "does_not_make_materially_conflicting_conclusion", "Corr: no conflicting conclusion"),
    ("tool_use", "closes_real_evidence_gap", "Tool: closes evidence gap"),
    ("tool_use", "action_type_is_appropriate_for_gap", "Tool: action type fits gap"),
    ("tool_use", "non_redundant", "Tool: non-redundant"),
    ("tool_use", "later_used_in_reasoning_or_answer", "Tool: later used"),
]

REUSABLE_ATOM_TYPES = {"axis_item", "correctness_item", "tool_use_step_item"}
GRAPH_TYPE_LABELS = {
    "graph_evidence_node": "Graph: evidence node",
    "graph_intermediate_claim": "Graph: intermediate claim",
}


def _latest_atom_csv(eval_dir: Path) -> Path:
    matches = sorted(eval_dir.glob("*_llm_judge_atoms/01_llm_judge_atom_rows.csv"))
    if not matches:
        raise FileNotFoundError(f"no llm judge atom CSV found under {eval_dir}")
    return matches[-1]


def _label_map() -> dict[tuple[str, str], str]:
    return {(judge_name, atom_key): label for judge_name, atom_key, label in REUSABLE_ITEM_ORDER}


def _ordered_reusable_labels(df: pd.DataFrame) -> list[str]:
    label_map = _label_map()
    labels: list[str] = []
    present_pairs = {
        (str(row.judge_name), str(row.atom_key))
        for row in df[["judge_name", "atom_key"]].drop_duplicates().itertuples(index=False)
    }
    for judge_name, atom_key, label in REUSABLE_ITEM_ORDER:
        if (judge_name, atom_key) in present_pairs:
            labels.append(label)
    extra = []
    for judge_name, atom_key in sorted(present_pairs):
        if (judge_name, atom_key) not in label_map:
            extra.append(f"{judge_name}: {atom_key.replace('_', ' ')}")
    return labels + extra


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
    for column in [
        "run_model",
        "judge_model",
        "sample_id",
        "judge_name",
        "axis_name",
        "atom_type",
        "atom_key",
        "step_index",
    ]:
        df[column] = df[column].fillna("").astype(str)

    label_map = _label_map()

    def build_atom_label(row: pd.Series) -> str:
        if row["atom_type"] in GRAPH_TYPE_LABELS:
            return GRAPH_TYPE_LABELS[row["atom_type"]]
        label = label_map.get((row["judge_name"], row["atom_key"]))
        if label:
            return label
        return f"{row['judge_name']}: {row['atom_key'].replace('_', ' ')}"

    df["atom_label"] = df.apply(build_atom_label, axis=1)
    df["step_key"] = df["step_index"].where(df["step_index"] != "", "")
    df["atom_instance_key"] = (
        df["sample_id"]
        + "|"
        + df["atom_type"]
        + "|"
        + df["atom_key"]
        + "|"
        + df["step_key"]
    )
    return df


def _save_heatmap(
    data: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
    cmap: str,
    vmin: float,
    vmax: float,
    cbar_label: str,
) -> None:
    figsize = (max(8.0, data.shape[1] * 0.6 + 2.0), max(4.6, data.shape[0] * 0.55 + 1.0))
    annot = data.copy().astype(object)
    for row_idx in range(annot.shape[0]):
        for col_idx in range(annot.shape[1]):
            value = annot.iat[row_idx, col_idx]
            annot.iat[row_idx, col_idx] = "N/A" if pd.isna(value) else f"{float(value):.2f}"

    plt.figure(figsize=figsize)
    ax = sns.heatmap(
        data,
        annot=annot,
        fmt="",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": cbar_label},
    )
    for row_idx in range(data.shape[0]):
        for col_idx in range(data.shape[1]):
            if pd.isna(data.iat[row_idx, col_idx]):
                ax.add_patch(
                    Rectangle(
                        (col_idx, row_idx),
                        1,
                        1,
                        facecolor="#e5e7eb",
                        edgecolor="white",
                        linewidth=0.5,
                    )
                )
                ax.text(
                    col_idx + 0.5,
                    row_idx + 0.5,
                    "N/A",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#4b5563",
                )
    ax.set_title(title, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=55, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def _plot_reusable_means(df: pd.DataFrame, out_dir: Path, *, index_field: str, filename: str, title: str) -> Path:
    part = df[df["atom_type"].isin(REUSABLE_ATOM_TYPES)].copy()
    labels = _ordered_reusable_labels(part)
    data = (
        part.pivot_table(index=index_field, columns="atom_label", values="numeric_score", aggfunc="mean")
        .reindex(columns=[label for label in labels if label in part["atom_label"].unique()])
        .sort_index()
    )
    out_path = out_dir / filename
    _save_heatmap(
        data,
        title=title,
        out_path=out_path,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        cbar_label="Mean score",
    )
    return out_path


def _plot_graph_type_means(df: pd.DataFrame, out_dir: Path, *, index_field: str, filename: str, title: str) -> Path:
    part = df[df["atom_type"].isin(GRAPH_TYPE_LABELS)].copy()
    labels = [GRAPH_TYPE_LABELS[key] for key in GRAPH_TYPE_LABELS if GRAPH_TYPE_LABELS[key] in part["atom_label"].unique()]
    data = (
        part.pivot_table(index=index_field, columns="atom_label", values="numeric_score", aggfunc="mean")
        .reindex(columns=labels)
        .sort_index()
    )
    out_path = out_dir / filename
    _save_heatmap(
        data,
        title=title,
        out_path=out_path,
        cmap="YlOrBr",
        vmin=0.0,
        vmax=1.0,
        cbar_label="Mean score",
    )
    return out_path


def _plot_judge_disagreement(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    include_atom_types: set[str],
    filename: str,
    title: str,
    column_order: list[str],
) -> Path:
    part = df[df["atom_type"].isin(include_atom_types)].copy()
    if part.empty:
        raise ValueError(f"no rows available for disagreement plot: {filename}")

    collapsed = (
        part.groupby(["run_model", "atom_label", "atom_instance_key", "judge_model"], sort=True)["numeric_score"]
        .mean()
        .reset_index()
    )
    disagreement = (
        collapsed.groupby(["run_model", "atom_label", "atom_instance_key"], sort=True)["numeric_score"]
        .std(ddof=0)
        .reset_index(name="judge_std")
    )
    data = (
        disagreement.pivot_table(index="run_model", columns="atom_label", values="judge_std", aggfunc="mean")
        .reindex(columns=[label for label in column_order if label in disagreement["atom_label"].unique()])
        .sort_index()
    )
    vmax = float(data.max().max(skipna=True)) if not data.empty else 0.0
    vmax = max(0.25, vmax or 0.0)
    out_path = out_dir / filename
    _save_heatmap(
        data,
        title=title,
        out_path=out_path,
        cmap="OrRd",
        vmin=0.0,
        vmax=vmax,
        cbar_label="Std across judges",
    )
    return out_path


def _write_manifest(out_dir: Path, atom_csv_path: Path, files: list[Path]) -> Path:
    manifest = {
        "input_atom_csv": str(atom_csv_path),
        "output_dir": str(out_dir),
        "files": [{"path": str(path), "name": path.name} for path in files],
    }
    out_path = out_dir / "plots_manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate plots from bottom-level LLM judge atom CSV.")
    parser.add_argument("--atoms-csv", type=Path, default=None, help="Path to 01_llm_judge_atom_rows.csv.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save plot PNGs.")
    parser.add_argument(
        "--include-no-answer",
        action="store_true",
        help="Include records from samples without a final answer. Default is to exclude them.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    eval_dir = repo_root / "data" / "output" / "evaluation"
    atom_csv_path = args.atoms_csv or _latest_atom_csv(eval_dir)
    out_dir = args.out_dir or (atom_csv_path.parent / f"{atom_csv_path.parent.name}_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", font_scale=0.92)
    df = _prepare_frame(atom_csv_path)
    if not args.include_no_answer:
        df = df[df["answer_has_answer"]].copy()
    reusable_labels = _ordered_reusable_labels(df[df["atom_type"].isin(REUSABLE_ATOM_TYPES)])
    graph_labels = [label for _, label in GRAPH_TYPE_LABELS.items()]

    outputs = [
        _plot_reusable_means(
            df,
            out_dir,
            index_field="run_model",
            filename="01_reusable_atom_mean_by_run_model_heatmap.png",
            title="Reusable bottom-level LLM judge items: mean score by run model",
        ),
        _plot_reusable_means(
            df,
            out_dir,
            index_field="judge_model",
            filename="02_reusable_atom_mean_by_judge_model_heatmap.png",
            title="Reusable bottom-level LLM judge items: mean score by judge model",
        ),
        _plot_graph_type_means(
            df,
            out_dir,
            index_field="run_model",
            filename="03_graph_atom_type_mean_by_run_model_heatmap.png",
            title="Graph bottom-level judgments: mean score by run model",
        ),
        _plot_graph_type_means(
            df,
            out_dir,
            index_field="judge_model",
            filename="04_graph_atom_type_mean_by_judge_model_heatmap.png",
            title="Graph bottom-level judgments: mean score by judge model",
        ),
        _plot_judge_disagreement(
            df,
            out_dir,
            include_atom_types=REUSABLE_ATOM_TYPES,
            filename="05_reusable_atom_judge_disagreement_by_run_model_heatmap.png",
            title="Reusable bottom-level items: judge disagreement by run model",
            column_order=reusable_labels,
        ),
        _plot_judge_disagreement(
            df,
            out_dir,
            include_atom_types=set(GRAPH_TYPE_LABELS),
            filename="06_graph_atom_judge_disagreement_by_run_model_heatmap.png",
            title="Graph bottom-level items: judge disagreement by run model",
            column_order=graph_labels,
        ),
    ]
    manifest_path = _write_manifest(out_dir, atom_csv_path, outputs)

    print(out_dir)
    print(manifest_path)
    print(f"generated_files={len(outputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
