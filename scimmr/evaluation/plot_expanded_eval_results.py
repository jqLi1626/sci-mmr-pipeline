from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns

from scimmr.inference.core.trajectory import load_trajectory

from .plot_detailed_eval_results import AXIS_COLUMNS, AXIS_LABELS, _prepare_frame, _save_heatmap

RUN_LEVEL_KEY_COLUMNS = [
    "run_model",
    "discipline",
    "article",
    "sample_id",
    "candidate_id",
    "run_dir",
]

TOOL_ACTION_COLUMNS = [
    "search_action_count",
    "fetch_page_action_count",
    "crop_image_action_count",
]

TOOL_ACTION_LABELS = {
    "search_action_count": "Search",
    "fetch_page_action_count": "Fetch page",
    "crop_image_action_count": "Crop image",
}


def _sorted_table(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    return table.sort_index().reindex(sorted(table.columns), axis=1)


def _coerce_bool(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
    )


def _prepare_expanded_frame(csv_path: Path) -> pd.DataFrame:
    df = _prepare_frame(csv_path)
    for column in [
        "tool_use_judged_tool_action_count",
        "tool_use_useful_score_sum",
        "run_call_count",
        "evaluation_call_count",
        "overall_call_count",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    df["answer_has_answer_bool"] = _coerce_bool(df["answer_has_answer"])
    df["answer_has_trajectory_bool"] = _coerce_bool(df["answer_has_trajectory"])
    df["answer_has_answer_num"] = df["answer_has_answer_bool"].astype(float)
    df["correctness_available_num"] = df["is_correct_num"].notna().astype(float)
    return df


def _prepare_run_level_frame(df: pd.DataFrame) -> pd.DataFrame:
    key_columns = [column for column in RUN_LEVEL_KEY_COLUMNS if column in df.columns]
    columns = key_columns + [
        "answer_has_trajectory_bool",
        "run_call_count",
    ]
    available = [column for column in columns if column in df.columns]
    run_level = df[available].drop_duplicates(subset=key_columns).copy()
    tool_count_rows: list[dict[str, int]] = []
    tool_count_cache: dict[str, dict[str, int]] = {}
    for run_dir in run_level.get("run_dir", pd.Series(dtype=object)).fillna("").astype(str):
        if run_dir not in tool_count_cache:
            tool_count_cache[run_dir] = _load_tool_action_counts(Path(run_dir)) if run_dir else _empty_tool_action_counts()
        tool_count_rows.append(tool_count_cache[run_dir])
    if tool_count_rows:
        run_level = pd.concat([run_level.reset_index(drop=True), pd.DataFrame(tool_count_rows)], axis=1)
    else:
        for column in TOOL_ACTION_COLUMNS:
            run_level[column] = 0
    return run_level


def _empty_tool_action_counts() -> dict[str, int]:
    return {column: 0 for column in TOOL_ACTION_COLUMNS}


def _load_tool_action_counts(run_dir: Path) -> dict[str, int]:
    counts = _empty_tool_action_counts()
    trajectory_path = run_dir / "trajectory.jsonl"
    for row in load_trajectory(trajectory_path):
        if not isinstance(row, dict):
            continue
        action = row.get("action") or {}
        if not isinstance(action, dict):
            continue
        action_type = str(action.get("action_type") or "").strip().lower()
        if action_type == "search":
            counts["search_action_count"] += 1
        elif action_type == "fetch_page":
            counts["fetch_page_action_count"] += 1
        elif action_type == "crop_image":
            counts["crop_image_action_count"] += 1
    return counts


def _tool_table(table: pd.DataFrame) -> pd.DataFrame:
    renamed = table.rename(columns=TOOL_ACTION_LABELS)
    ordered_columns = [TOOL_ACTION_LABELS[column] for column in TOOL_ACTION_COLUMNS]
    return renamed.sort_index().reindex(columns=ordered_columns)


def _plot_run_model_axis_means(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.groupby("run_model", sort=True)[AXIS_COLUMNS]
        .mean()
        .rename(columns=AXIS_LABELS)
    )
    out_path = out_dir / "01_run_model_axis_mean_heatmap.png"
    _save_heatmap(data, title="Run models: mean score by evaluation axis", out_path=out_path)
    return out_path


def _plot_judge_axis_means(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.groupby("judge_model", sort=True)[AXIS_COLUMNS]
        .mean()
        .rename(columns=AXIS_LABELS)
    )
    out_path = out_dir / "02_judge_model_axis_mean_heatmap.png"
    _save_heatmap(data, title="Judge models: mean score by evaluation axis", out_path=out_path)
    return out_path


def _plot_run_judge_overall_mean(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.pivot_table(
            index="run_model",
            columns="judge_model",
            values="overall_mean_axis_score",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "03_run_model_vs_judge_model_overall_mean_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: mean overall axis score",
        out_path=out_path,
        figsize=(8.2, 4.8),
    )
    return out_path


def _plot_judge_disagreement(df: pd.DataFrame, out_dir: Path) -> Path:
    parts: list[pd.DataFrame] = []
    for axis in AXIS_COLUMNS:
        summary = (
            df.groupby(["run_model", "sample_id"], sort=True)[axis]
            .std(ddof=0)
            .groupby("run_model", sort=True)
            .mean()
            .rename(AXIS_LABELS[axis])
        )
        parts.append(summary)
    data = _sorted_table(pd.concat(parts, axis=1))
    vmax = float(data.max().max(skipna=True)) if not data.empty else 0.0
    out_path = out_dir / "04_judge_disagreement_by_run_model_and_axis_heatmap.png"
    _save_heatmap(
        data,
        title="Judge disagreement on the same result: mean std across judges",
        out_path=out_path,
        cmap="OrRd",
        vmin=0.0,
        vmax=max(0.25, vmax or 0.0),
        cbar_label="Std across judges",
    )
    return out_path


def _plot_judge_correlation(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.pivot_table(
            index="result_key",
            columns="judge_model",
            values="overall_mean_axis_score",
            aggfunc="mean",
        ).corr()
    )
    out_path = out_dir / "05_judge_score_correlation_heatmap.png"
    _save_heatmap(
        data,
        title="Judge agreement: correlation on the same generated results",
        out_path=out_path,
        cmap="PuBu",
        figsize=(7.2, 5.4),
    )
    return out_path


def _plot_review_flag_rates(df: pd.DataFrame, out_dir: Path, limit: int = 10) -> Path:
    flag_counts: dict[str, int] = {}
    for flags in df["review_flags"]:
        for flag in flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    top_flags = [name for name, _ in sorted(flag_counts.items(), key=lambda item: (-item[1], item[0]))[:limit]]
    rows = []
    for run_model, part in df.groupby("run_model", sort=True):
        row = {"run_model": run_model}
        for flag in top_flags:
            row[flag] = part["review_flags"].map(lambda flags: flag in flags).mean()
        rows.append(row)
    data = _sorted_table(pd.DataFrame(rows).set_index("run_model"))
    out_path = out_dir / "06_review_flag_rate_by_run_model_heatmap.png"
    _save_heatmap(
        data,
        title="Review flag rate by run model",
        out_path=out_path,
        cmap="Reds",
        figsize=(max(9.0, len(top_flags) * 1.0), 4.8),
        cbar_label="Flag rate",
    )
    return out_path


def _plot_overall_score_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    sns.boxplot(
        data=df,
        x="run_model",
        y="overall_mean_axis_score",
        ax=ax,
        color="#9ecae1",
        fliersize=2.5,
    )
    sns.stripplot(
        data=df,
        x="run_model",
        y="overall_mean_axis_score",
        ax=ax,
        color="#1f4e79",
        alpha=0.6,
        size=4,
    )
    ax.set_title("Overall score distribution by run model")
    ax.set_xlabel("")
    ax.set_ylabel("Mean of six axis scores")
    ax.set_ylim(0.0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    out_path = out_dir / "07_overall_score_distribution_by_run_model_box.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    return out_path


def _plot_answer_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.pivot_table(
            index="run_model",
            columns="judge_model",
            values="answer_has_answer_num",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "08_run_model_vs_judge_model_answer_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: answer rate",
        out_path=out_path,
        figsize=(8.2, 4.8),
        cmap="YlGn",
        cbar_label="Answer rate",
    )
    return out_path


def _plot_answered_only_correct_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    part = df[df["answer_has_answer_bool"] & df["is_correct_num"].notna()].copy()
    data = _sorted_table(
        part.pivot_table(
            index="run_model",
            columns="judge_model",
            values="is_correct_num",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "09_run_model_vs_judge_model_answered_only_correct_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: correctness rate among answered, judge-available samples",
        out_path=out_path,
        figsize=(8.2, 4.8),
        cmap="YlOrBr",
        cbar_label="Correct rate",
    )
    return out_path


def _plot_answered_false_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    part = df[df["answer_has_answer_bool"] & df["is_correct_num"].notna()].copy()
    part["answered_false_num"] = 1.0 - part["is_correct_num"]
    data = _sorted_table(
        part.pivot_table(
            index="run_model",
            columns="judge_model",
            values="answered_false_num",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "10_run_model_vs_judge_model_answered_false_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: false rate among answered, judge-available samples",
        out_path=out_path,
        figsize=(8.2, 4.8),
        cmap="Reds",
        cbar_label="False rate",
    )
    return out_path


def _plot_correctness_available_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    part = df[df["answer_has_answer_bool"]].copy()
    data = _sorted_table(
        part.pivot_table(
            index="run_model",
            columns="judge_model",
            values="correctness_available_num",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "11_run_model_vs_judge_model_correctness_judge_available_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: correctness-judge available rate among answered samples",
        out_path=out_path,
        figsize=(8.2, 4.8),
        cmap="Blues",
        cbar_label="Availability rate",
    )
    return out_path


def _plot_discipline_run_overall_score(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.pivot_table(
            index="discipline",
            columns="run_model",
            values="overall_mean_axis_score",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "12_discipline_vs_run_model_overall_mean_heatmap.png"
    _save_heatmap(
        data,
        title="Discipline vs run model: mean overall axis score",
        out_path=out_path,
        figsize=(9.0, 4.6),
    )
    return out_path


def _plot_discipline_run_answer_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    dedup = (
        df[["discipline", "run_model", "sample_id", "answer_has_answer_num"]]
        .drop_duplicates()
        .copy()
    )
    data = _sorted_table(
        dedup.pivot_table(
            index="discipline",
            columns="run_model",
            values="answer_has_answer_num",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "13_discipline_vs_run_model_answer_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Discipline vs run model: answer rate",
        out_path=out_path,
        figsize=(9.0, 4.6),
        cmap="YlGn",
        cbar_label="Answer rate",
    )
    return out_path


def _plot_run_judge_correctness_outcome_breakdown(df: pd.DataFrame, out_dir: Path) -> Path:
    part = df[["run_model", "judge_model", "answer_has_answer_bool", "is_correct_num"]].copy()
    part["outcome"] = "Judge failed after answer"
    part.loc[~part["answer_has_answer_bool"], "outcome"] = "No answer"
    part.loc[part["answer_has_answer_bool"] & part["is_correct_num"].isna(), "outcome"] = "Judge failed after answer"
    part.loc[part["answer_has_answer_bool"] & (part["is_correct_num"] == 0.0), "outcome"] = "Judged incorrect"
    part.loc[part["answer_has_answer_bool"] & (part["is_correct_num"] == 1.0), "outcome"] = "Correct"
    part["combo_label"] = part["run_model"] + " | " + part["judge_model"]

    outcome_order = [
        "Correct",
        "Judged incorrect",
        "Judge failed after answer",
        "No answer",
    ]
    color_map = {
        "Correct": "#2a9d8f",
        "Judged incorrect": "#e76f51",
        "Judge failed after answer": "#f4a261",
        "No answer": "#9ca3af",
    }

    counts = (
        part.groupby(["run_model", "judge_model", "combo_label", "outcome"], sort=True)
        .size()
        .rename("count")
        .reset_index()
    )
    counts["total_count"] = counts.groupby("combo_label", sort=False)["count"].transform("sum")
    counts["rate"] = counts["count"] / counts["total_count"]

    combo_order = (
        counts[["run_model", "judge_model", "combo_label"]]
        .drop_duplicates()
        .sort_values(["run_model", "judge_model"])["combo_label"]
        .tolist()
    )
    plot_data = (
        counts.pivot_table(index="combo_label", columns="outcome", values="rate", aggfunc="sum")
        .reindex(index=combo_order, columns=outcome_order)
        .fillna(0.0)
    )
    total_counts = counts.groupby("combo_label", sort=False)["total_count"].max().reindex(combo_order)
    correct_rates = plot_data["Correct"].reindex(combo_order)

    figsize = (12.5, max(8.0, len(combo_order) * 0.42 + 1.5))
    fig, ax = plt.subplots(figsize=figsize)
    left = pd.Series(0.0, index=plot_data.index)
    for outcome in outcome_order:
        values = plot_data[outcome]
        ax.barh(
            plot_data.index,
            values,
            left=left,
            color=color_map[outcome],
            edgecolor="white",
            linewidth=0.7,
            label=outcome,
        )
        left = left + values

    for combo_label in plot_data.index:
        y = plot_data.index.get_loc(combo_label)
        ax.text(
            1.005,
            y,
            f"{correct_rates[combo_label] * 100:.0f}%  (n={int(total_counts[combo_label])})",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#374151",
        )

    ax.set_xlim(0.0, 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_xlabel("Share of samples")
    ax.set_ylabel("")
    ax.set_title(
        "Run model × judge model: correctness outcome breakdown\n"
        "Correct = answered + correctness judge succeeded + judged correct"
    )
    ax.legend(title="", bbox_to_anchor=(1.01, 1.0), loc="upper left", frameon=False)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    out_path = out_dir / "14_run_model_vs_judge_model_correctness_outcome_breakdown_stacked_bar.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    return out_path


def _plot_run_judge_tool_action_count(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.pivot_table(
            index="run_model",
            columns="judge_model",
            values="tool_use_judged_tool_action_count",
            aggfunc="mean",
        )
    )
    vmax = float(data.max().max(skipna=True)) if not data.empty else 0.0
    out_path = out_dir / "15_run_model_vs_judge_model_tool_action_count_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: mean judged tool actions per sample",
        out_path=out_path,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=max(1.0, vmax or 0.0),
        cbar_label="Mean judged actions",
    )
    return out_path


def _plot_run_judge_tool_use_quality(df: pd.DataFrame, out_dir: Path) -> Path:
    data = _sorted_table(
        df.pivot_table(
            index="run_model",
            columns="judge_model",
            values="tool_use_quality_score",
            aggfunc="mean",
        )
    )
    out_path = out_dir / "16_run_model_vs_judge_model_tool_use_quality_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: mean tool-use quality score",
        out_path=out_path,
        cmap="YlGnBu",
        cbar_label="Tool-use quality",
    )
    return out_path


def _plot_run_model_tool_trace_summary(df: pd.DataFrame, out_dir: Path) -> Path:
    run_level = _prepare_run_level_frame(df)
    summary = (
        run_level.groupby("run_model", sort=True)
        .agg(
            mean_run_call_count=("run_call_count", "mean"),
            trajectory_rate=("answer_has_trajectory_bool", "mean"),
            sample_count=("sample_id", "size"),
        )
        .sort_values("mean_run_call_count", ascending=True)
    )

    fig, axes = plt.subplots(
        ncols=2,
        figsize=(12.2, max(4.4, len(summary) * 0.58 + 1.2)),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    axes[0].barh(summary.index, summary["mean_run_call_count"], color="#2563eb")
    axes[0].set_title("Mean run call count by run model")
    axes[0].set_xlabel("Mean calls per generated result")
    axes[0].set_ylabel("")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].grid(axis="y", visible=False)
    for idx, value in enumerate(summary["mean_run_call_count"]):
        axes[0].text(value + 0.25, idx, f"{value:.1f}", va="center", ha="left", fontsize=9)

    axes[1].barh(summary.index, summary["trajectory_rate"], color="#0f766e")
    axes[1].set_title("Trajectory availability by run model")
    axes[1].set_xlabel("Share of generated results with trajectory")
    axes[1].set_xlim(0.0, 1.08)
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].grid(axis="y", visible=False)
    for idx, (rate, count) in enumerate(
        zip(summary["trajectory_rate"], summary["sample_count"], strict=False)
    ):
        axes[1].text(
            min(rate + 0.02, 1.04),
            idx,
            f"{rate * 100:.0f}%  (n={int(count)})",
            va="center",
            ha="left",
            fontsize=9,
            color="#374151",
        )

    plt.tight_layout()
    out_path = out_dir / "17_run_model_tool_trace_summary_bar.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    return out_path


def _plot_run_model_tool_type_counts(df: pd.DataFrame, out_dir: Path) -> Path:
    run_level = _prepare_run_level_frame(df)
    data = _tool_table(
        run_level.groupby("run_model", sort=True)[TOOL_ACTION_COLUMNS].mean()
    )
    vmax = float(data.max().max(skipna=True)) if not data.empty else 0.0
    out_path = out_dir / "18_run_model_tool_type_count_heatmap.png"
    _save_heatmap(
        data,
        title="Run model: mean tool actions per generated result by tool type",
        out_path=out_path,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=max(1.0, vmax or 0.0),
        cbar_label="Mean action count",
    )
    return out_path


def _plot_run_model_tool_type_usage_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    run_level = _prepare_run_level_frame(df)
    usage = run_level.copy()
    for column in TOOL_ACTION_COLUMNS:
        usage[column] = (usage[column] > 0).astype(float)
    data = _tool_table(
        usage.groupby("run_model", sort=True)[TOOL_ACTION_COLUMNS].mean()
    )
    out_path = out_dir / "19_run_model_tool_type_usage_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Run model: share of generated results that use each tool type",
        out_path=out_path,
        cmap="YlGn",
        cbar_label="Usage rate",
    )
    return out_path


def _plot_correctness_vs_graph_coverage(df: pd.DataFrame, out_dir: Path) -> Path:
    metrics = [
        (
            "graph_witness_evidence_coverage",
            "graph_evidence_node coverage",
            "#0f766e",
        ),
        (
            "graph_intermediate_claim_coverage",
            "graph_intermediate_claim coverage",
            "#2563eb",
        ),
    ]

    fig, axes = plt.subplots(ncols=2, figsize=(13.0, 5.4), sharey=True)
    base = df[df["answer_has_answer_bool"] & df["is_correct_num"].notna()].copy()

    for ax, (column, title, color) in zip(axes, metrics, strict=False):
        part = base[base[column].notna()].copy()
        if part.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=11, color="#6b7280")
            ax.set_title(title)
            ax.set_xlabel("Coverage")
            continue

        part["coverage_value"] = pd.to_numeric(part[column], errors="coerce").round(4)
        summary = (
            part.groupby("coverage_value", sort=True)["is_correct_num"]
            .agg(sample_count="size", correct_rate="mean", correct_count="sum")
            .reset_index()
        )
        corr = part["is_correct_num"].corr(part[column])
        corr_text = "N/A" if pd.isna(corr) else f"{corr:.2f}"

        ax.plot(
            summary["coverage_value"],
            summary["correct_rate"],
            color=color,
            linewidth=2.0,
            alpha=0.9,
        )
        ax.scatter(
            summary["coverage_value"],
            summary["correct_rate"],
            s=summary["sample_count"] * 42 + 40,
            color=color,
            edgecolor="white",
            linewidth=1.1,
            alpha=0.95,
            zorder=3,
        )

        for row in summary.itertuples(index=False):
            label_y = min(float(row.correct_rate) + 0.055, 1.03)
            ax.text(
                float(row.coverage_value),
                label_y,
                f"{int(round(float(row.correct_count)))}/{int(row.sample_count)}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#374151",
            )

        ax.set_title(f"{title}\nr = {corr_text}, n = {len(part)}")
        ax.set_xlabel("Coverage")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.02, 1.08)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.grid(axis="y", alpha=0.25)
        ax.grid(axis="x", alpha=0.12)

    axes[0].set_ylabel("Correct rate among answered samples")
    axes[1].set_ylabel("")
    fig.suptitle("Answer correctness vs graph node coverage", y=1.02)
    fig.text(
        0.5,
        0.02,
        "Each point aggregates answered samples with correctness available at the same coverage value; labels show correct/total.",
        ha="center",
        va="center",
        fontsize=9,
        color="#4b5563",
    )
    plt.tight_layout()
    out_path = out_dir / "20_answer_correctness_vs_graph_coverage.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    return out_path


def _write_manifest(out_dir: Path, csv_path: Path, files: list[Path]) -> Path:
    manifest = {
        "input_csv": str(csv_path),
        "output_dir": str(out_dir),
        "files": [{"path": str(path), "name": path.name} for path in files],
    }
    out_path = out_dir / "plots_manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the expanded must-do plot set from detailed evaluation CSV.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to detailed evaluation CSV.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to save plot PNGs.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=0.95)
    df = _prepare_expanded_frame(args.csv)

    outputs = [
        _plot_run_model_axis_means(df, args.out_dir),
        _plot_judge_axis_means(df, args.out_dir),
        _plot_run_judge_overall_mean(df, args.out_dir),
        _plot_judge_disagreement(df, args.out_dir),
        _plot_judge_correlation(df, args.out_dir),
        _plot_review_flag_rates(df, args.out_dir),
        _plot_overall_score_distribution(df, args.out_dir),
        _plot_answer_rate(df, args.out_dir),
        _plot_answered_only_correct_rate(df, args.out_dir),
        _plot_answered_false_rate(df, args.out_dir),
        _plot_correctness_available_rate(df, args.out_dir),
        _plot_discipline_run_overall_score(df, args.out_dir),
        _plot_discipline_run_answer_rate(df, args.out_dir),
        _plot_run_judge_correctness_outcome_breakdown(df, args.out_dir),
        _plot_run_judge_tool_action_count(df, args.out_dir),
        _plot_run_judge_tool_use_quality(df, args.out_dir),
        _plot_run_model_tool_trace_summary(df, args.out_dir),
        _plot_run_model_tool_type_counts(df, args.out_dir),
        _plot_run_model_tool_type_usage_rate(df, args.out_dir),
        _plot_correctness_vs_graph_coverage(df, args.out_dir),
    ]
    manifest_path = _write_manifest(args.out_dir, args.csv, outputs)

    print(args.out_dir)
    print(manifest_path)
    print(f"generated_files={len(outputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
