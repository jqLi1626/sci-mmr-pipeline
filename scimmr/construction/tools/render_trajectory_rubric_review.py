#!/usr/bin/env python3
"""Render an offline HTML rubric review page for a QA gold trajectory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scimmr.construction.core.viz.trajectory_review_html import write_trajectory_rubric_review_html


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="将 multihop_qa_output.json 渲染为 gold 轨迹人工 rubric 评测 HTML",
    )
    parser.add_argument("--input", required=True, help="multihop_qa_output.json 路径")
    parser.add_argument(
        "--out",
        default="",
        help="输出 HTML 路径（默认与输入同目录 trajectory_rubric_review.html）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    input_path = Path(ns.input).expanduser().resolve()
    output_path = Path(ns.out).expanduser().resolve() if ns.out else input_path.parent / "trajectory_rubric_review.html"
    write_trajectory_rubric_review_html(input_path, output_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
