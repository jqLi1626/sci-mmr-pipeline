from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import seaborn as sns


AXIS_COLUMNS = [
    "axis_use_of_references",
    "axis_explicit_requirements",
    "axis_synthesis_of_information",
    "axis_communication_quality",
    "axis_instruction_following",
    "axis_extra_exploration_quality",
]

AXIS_LABELS = {
    "axis_use_of_references": "Use of refs",
    "axis_explicit_requirements": "Requirements",
    "axis_synthesis_of_information": "Synthesis",
    "axis_communication_quality": "Communication",
    "axis_instruction_following": "Instruction",
    "axis_extra_exploration_quality": "Exploration",
}

SCORE_COLUMNS = AXIS_COLUMNS + [
    "rule_required_reference_coverage",
    "graph_witness_evidence_coverage",
    "graph_intermediate_claim_coverage",
    "tool_use_quality_score",
    "requirement_axis_score",
    "reasoning_axis_score",
    "communication_axis_score",
    "instruction_axis_score",
    "exploration_axis_score",
    "capability_figure_grounding",
    "capability_scientific_reasoning",
    "capability_report_quality",
    "capability_tool_use_quality",
    "capability_extra_exploration",
    "run_input_tokens",
    "run_output_tokens",
    "run_total_tokens",
    "evaluation_input_tokens",
    "evaluation_output_tokens",
    "evaluation_total_tokens",
    "overall_input_tokens",
    "overall_output_tokens",
    "overall_total_tokens",
    "article_full_agent_correct_rate",
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def _latest_detailed_csv(eval_dir: Path) -> Path:
    matches = sorted(eval_dir.glob("*_detailed_eval_results.csv"))
    if not matches:
        raise FileNotFoundError(f"no detailed eval CSV found under {eval_dir}")
    return matches[-1]


def _parse_review_flags(text: str) -> list[str]:
    value = str(text or "").strip()
    if not value:
        return []
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data]


def _prepare_frame(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for column in SCORE_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "is_correct" in df.columns:
        df["is_correct_num"] = (
            df["is_correct"]
            .astype(str)
            .str.strip()
            .map({"True": 1.0, "False": 0.0, "true": 1.0, "false": 0.0})
        )
    else:
        df["is_correct_num"] = pd.NA
    df["review_flags"] = df["review_flags_json"].map(_parse_review_flags)
    df["overall_mean_axis_score"] = df[AXIS_COLUMNS].mean(axis=1, skipna=True)
    df["result_key"] = df["run_model"] + " | " + df["sample_id"]
    df["sample_label"] = (
        df["discipline"].astype(str)
        + "/"
        + df["article"].astype(str)
        + "/"
        + df["candidate_id"].astype(str)
    )
    return df


def _save_heatmap(
    data: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
    cmap: str = "YlGnBu",
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    fmt: str = ".2f",
    figsize: tuple[float, float] | None = None,
    cbar_label: str = "Score",
) -> None:
    if figsize is None:
        figsize = (max(6.0, data.shape[1] * 1.25), max(4.0, data.shape[0] * 0.6 + 1.0))
    annot = data.copy().astype(object)
    for row_idx in range(annot.shape[0]):
        for col_idx in range(annot.shape[1]):
            value = annot.iat[row_idx, col_idx]
            if pd.isna(value):
                annot.iat[row_idx, col_idx] = "N/A"
            else:
                annot.iat[row_idx, col_idx] = format(float(value), fmt)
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
                    fontsize=9,
                    color="#4b5563",
                )
    ax.set_title(title, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def _plot_run_model_axis_means(df: pd.DataFrame, out_dir: Path) -> Path:
    data = (
        df.groupby("run_model", sort=True)[AXIS_COLUMNS]
        .mean()
        .rename(columns=AXIS_LABELS)
        .sort_index()
    )
    out_path = out_dir / "01_run_model_axis_mean_heatmap.png"
    _save_heatmap(data, title="Run models: mean score by evaluation axis", out_path=out_path)
    return out_path


def _plot_judge_axis_means(df: pd.DataFrame, out_dir: Path) -> Path:
    data = (
        df.groupby("judge_model", sort=True)[AXIS_COLUMNS]
        .mean()
        .rename(columns=AXIS_LABELS)
        .sort_index()
    )
    out_path = out_dir / "02_judge_model_axis_mean_heatmap.png"
    _save_heatmap(data, title="Judge models: mean score by evaluation axis", out_path=out_path)
    return out_path


def _plot_run_judge_overall_mean(df: pd.DataFrame, out_dir: Path) -> Path:
    data = (
        df.pivot_table(
            index="run_model",
            columns="judge_model",
            values="overall_mean_axis_score",
            aggfunc="mean",
        )
        .sort_index()
    )
    out_path = out_dir / "03_run_model_vs_judge_model_overall_mean_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: mean overall axis score",
        out_path=out_path,
        figsize=(8.0, 4.8),
    )
    return out_path


def _plot_run_judge_correct_rate(df: pd.DataFrame, out_dir: Path) -> Path:
    data = (
        df.pivot_table(
            index="run_model",
            columns="judge_model",
            values="is_correct_num",
            aggfunc="mean",
        )
        .sort_index()
    )
    out_path = out_dir / "04_run_model_vs_judge_model_correct_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Run model vs judge model: correctness rate",
        out_path=out_path,
        figsize=(8.0, 4.8),
        cmap="YlOrBr",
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
    data = pd.concat(parts, axis=1).sort_index()
    out_path = out_dir / "05_judge_disagreement_by_run_model_and_axis_heatmap.png"
    _save_heatmap(
        data,
        title="Judge disagreement on the same result: mean std across judges",
        out_path=out_path,
        cmap="OrRd",
        vmin=0.0,
        vmax=max(0.25, float(data.max().max(skipna=True) or 0.0)),
        cbar_label="Std across judges",
    )
    return out_path


def _plot_judge_correlation(df: pd.DataFrame, out_dir: Path) -> Path:
    data = (
        df.pivot_table(
            index="result_key",
            columns="judge_model",
            values="overall_mean_axis_score",
            aggfunc="mean",
        )
        .corr()
    )
    out_path = out_dir / "06_judge_score_correlation_heatmap.png"
    _save_heatmap(
        data,
        title="Judge agreement: correlation on the same generated results",
        out_path=out_path,
        cmap="PuBu",
        figsize=(6.8, 5.4),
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
    data = pd.DataFrame(rows).set_index("run_model")
    out_path = out_dir / "07_review_flag_rate_by_run_model_heatmap.png"
    _save_heatmap(
        data,
        title="Review flag rate by run model",
        out_path=out_path,
        cmap="Reds",
        figsize=(max(9.0, len(top_flags) * 1.0), 4.8),
        cbar_label="Flag rate",
    )
    return out_path


def _plot_token_usage(df: pd.DataFrame, out_dir: Path) -> Path:
    run_tokens = (
        df[["run_model", "sample_id", "run_total_tokens"]]
        .drop_duplicates()
        .groupby("run_model", sort=True)["run_total_tokens"]
        .mean()
        .rename("run_tokens")
    )
    eval_tokens = (
        df.groupby("run_model", sort=True)["evaluation_total_tokens"]
        .mean()
        .rename("evaluation_tokens")
    )
    chart = pd.concat([run_tokens, eval_tokens], axis=1).fillna(0.0)
    ax = chart.plot(kind="bar", figsize=(10.5, 5.4), width=0.8, color=["#2878b5", "#f28e2b"])
    ax.set_title("Mean token usage per sample")
    ax.set_xlabel("")
    ax.set_ylabel("Tokens")
    ax.legend(["Run", "Evaluation"], title="")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    out_path = out_dir / "08_mean_token_usage_by_run_model_bar.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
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
    out_path = out_dir / "09_overall_score_distribution_by_run_model_box.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    return out_path


def _plot_same_result_judge_panels(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    outputs: list[Path] = []
    for run_model, part in df.groupby("run_model", sort=True):
        judge_models = sorted(part["judge_model"].dropna().unique().tolist())
        sample_order = (
            part[["discipline", "article", "candidate_id", "sample_label"]]
            .drop_duplicates()
            .sort_values(["discipline", "article", "candidate_id"])["sample_label"]
            .tolist()
        )
        fig, axes = plt.subplots(1, len(judge_models), figsize=(5.0 * len(judge_models), 5.2), sharey=True)
        if len(judge_models) == 1:
            axes = [axes]
        for idx, judge_model in enumerate(judge_models):
            judge_part = part[part["judge_model"] == judge_model].set_index("sample_label")
            panel = judge_part.reindex(sample_order)[AXIS_COLUMNS].rename(columns=AXIS_LABELS)
            ax = axes[idx]
            sns.heatmap(
                panel,
                ax=ax,
                annot=panel.map(lambda value: "N/A" if pd.isna(value) else f"{value:.2f}"),
                fmt="",
                cmap="YlGnBu",
                vmin=0.0,
                vmax=1.0,
                linewidths=0.5,
                linecolor="white",
                cbar=idx == len(judge_models) - 1,
                cbar_kws={"label": "Score"} if idx == len(judge_models) - 1 else None,
            )
            for row_idx in range(panel.shape[0]):
                for col_idx in range(panel.shape[1]):
                    if pd.isna(panel.iat[row_idx, col_idx]):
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
            ax.set_title(judge_model)
            ax.set_xlabel("")
            ax.set_ylabel("" if idx else "Result")
            ax.tick_params(axis="x", rotation=25)
            ax.tick_params(axis="y", rotation=0, labelsize=8)
        fig.suptitle(f"Same generated result, different judges: {run_model}", y=1.02)
        plt.tight_layout()
        out_path = out_dir / f"10_same_result_judge_axis_panels__{_slug(run_model)}.png"
        plt.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close()
        outputs.append(out_path)
    return outputs


def _write_manifest(out_dir: Path, csv_path: Path, files: list[Path]) -> Path:
    manifest = {
        "input_csv": str(csv_path),
        "output_dir": str(out_dir),
        "files": [
            {
                "path": str(path),
                "name": path.name,
            }
            for path in files
        ],
    }
    out_path = out_dir / "plots_manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate analysis plots from detailed evaluation CSV.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to detailed evaluation CSV.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save plot PNGs.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    eval_dir = repo_root / "data" / "output" / "evaluation"
    csv_path = args.csv or _latest_detailed_csv(eval_dir)
    out_dir = args.out_dir or (csv_path.parent / f"{csv_path.stem}_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", font_scale=0.95)
    df = _prepare_frame(csv_path)

    outputs = [
        _plot_run_model_axis_means(df, out_dir),
        _plot_judge_axis_means(df, out_dir),
        _plot_run_judge_overall_mean(df, out_dir),
        _plot_run_judge_correct_rate(df, out_dir),
        _plot_judge_disagreement(df, out_dir),
        _plot_judge_correlation(df, out_dir),
        _plot_review_flag_rates(df, out_dir),
        _plot_token_usage(df, out_dir),
        _plot_overall_score_distribution(df, out_dir),
    ]
    outputs.extend(_plot_same_result_judge_panels(df, out_dir))
    manifest_path = _write_manifest(out_dir, csv_path, outputs)

    print(out_dir)
    print(manifest_path)
    print(f"generated_files={len(outputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
