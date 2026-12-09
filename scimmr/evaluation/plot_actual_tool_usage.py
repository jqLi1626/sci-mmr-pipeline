from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import seaborn as sns

from .plot_detailed_eval_results import _save_heatmap
from .plot_expanded_eval_results import (
    TOOL_ACTION_COLUMNS,
    _prepare_expanded_frame,
    _prepare_run_level_frame,
    _tool_table,
)


def _build_summary(run_level: pd.DataFrame) -> pd.DataFrame:
    usage = run_level.copy()
    for column in TOOL_ACTION_COLUMNS:
        usage[column] = (usage[column] > 0).astype(float)

    mean_counts = run_level.groupby("run_model", sort=True)[TOOL_ACTION_COLUMNS].mean()
    total_counts = run_level.groupby("run_model", sort=True)[TOOL_ACTION_COLUMNS].sum()
    usage_rates = usage.groupby("run_model", sort=True)[TOOL_ACTION_COLUMNS].mean()
    sample_counts = run_level.groupby("run_model", sort=True).size().rename("sample_count")

    rows: list[dict[str, float | int | str]] = []
    for run_model in sorted(sample_counts.index):
        row: dict[str, float | int | str] = {
            "run_model": run_model,
            "sample_count": int(sample_counts[run_model]),
        }
        for column in TOOL_ACTION_COLUMNS:
            row[f"{column}_mean_count"] = round(float(mean_counts.loc[run_model, column]), 4)
            row[f"{column}_total_count"] = int(total_counts.loc[run_model, column])
            row[f"{column}_usage_rate"] = round(float(usage_rates.loc[run_model, column]), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_tool_type_count_heatmap(run_level: pd.DataFrame, out_dir: Path) -> Path:
    data = _tool_table(run_level.groupby("run_model", sort=True)[TOOL_ACTION_COLUMNS].mean())
    vmax = float(data.max().max(skipna=True)) if not data.empty else 0.0
    out_path = out_dir / "02_run_model_tool_type_count_heatmap.png"
    _save_heatmap(
        data,
        title="Actual tool usage: mean explicit tool actions per generated result",
        out_path=out_path,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=max(1.0, vmax or 0.0),
        cbar_label="Mean action count",
    )
    return out_path


def _plot_tool_type_usage_rate_heatmap(run_level: pd.DataFrame, out_dir: Path) -> Path:
    usage = run_level.copy()
    for column in TOOL_ACTION_COLUMNS:
        usage[column] = (usage[column] > 0).astype(float)
    data = _tool_table(usage.groupby("run_model", sort=True)[TOOL_ACTION_COLUMNS].mean())
    out_path = out_dir / "03_run_model_tool_type_usage_rate_heatmap.png"
    _save_heatmap(
        data,
        title="Actual tool usage: share of generated results that use each tool type",
        out_path=out_path,
        cmap="YlGn",
        cbar_label="Usage rate",
    )
    return out_path


def _write_manifest(out_dir: Path, csv_path: Path, files: list[Path]) -> Path:
    manifest = {
        "input_csv": str(csv_path),
        "output_dir": str(out_dir),
        "definition": (
            "Actual tool usage only. Counts are derived from explicit non-final-answer "
            "agent actions recorded in trajectory.jsonl: search, fetch_page, crop_image."
        ),
        "files": [{"path": str(path), "name": path.name} for path in files],
    }
    out_path = out_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate real tool-usage-only plots from expanded evaluation CSV.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to detailed evaluation CSV.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to save real tool-usage outputs.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=0.95)

    df = _prepare_expanded_frame(args.csv)
    run_level = _prepare_run_level_frame(df)

    summary = _build_summary(run_level)
    summary_path = args.out_dir / "01_run_model_tool_type_summary.csv"
    summary.to_csv(summary_path, index=False)

    outputs = [
        summary_path,
        _plot_tool_type_count_heatmap(run_level, args.out_dir),
        _plot_tool_type_usage_rate_heatmap(run_level, args.out_dir),
    ]
    manifest_path = _write_manifest(args.out_dir, args.csv, outputs)

    print(args.out_dir)
    print(manifest_path)
    print(f"generated_files={len(outputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
