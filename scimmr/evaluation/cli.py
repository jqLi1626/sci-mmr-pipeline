"""CLI for the QA evaluation package."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from scimmr.inference.core import batch_layout

from .core.evaluation_runner import run_evaluation_from_run_dir


def cmd_evaluate(ns: argparse.Namespace) -> int:
    targets = batch_layout.discover_run_article_targets(Path(str(ns.input_dir or "").strip()))
    if not targets:
        raise ValueError(f"no run outputs found under {ns.input_dir}")
    judge_model = ""
    judge_base_url = ""
    judge_api_key = ns.judge_api_key
    if not ns.skip_judge and ns.judge_model and ns.judge_base_url:
        judge_model = ns.judge_model
        judge_base_url = ns.judge_base_url
    batch_now = datetime.now()
    failures: list[str] = []
    summary_items_by_root: dict[Path, list[dict[str, object]]] = {}
    for target in targets:
        run_identity = batch_layout.infer_run_batch_identity(target.article_dir)
        include_full = run_identity.mode not in {"direct", "direct_evidence_hint", "direct_caption"}
        batch_name = batch_layout.build_evaluation_batch_name(
            run_identity.model,
            run_identity.mode,
            judge_model,
            now=batch_now,
        )
        batch_root = batch_layout.stage_batch_root("evaluation", now=batch_now, batch_name=batch_name)
        out_dir = batch_layout.default_stage_output_dir(
            "evaluation",
            target.discipline,
            target.article,
            now=batch_now,
            batch_name=batch_name,
        )
        try:
            aggregate = run_evaluation_from_run_dir(
                run_dir=target.article_dir,
                out_dir=out_dir,
                max_agent_turns=ns.max_agent_turns,
                include_direct=not ns.agent_only,
                include_full=include_full,
                judge_model=judge_model,
                judge_base_url=judge_base_url,
                judge_api_key=judge_api_key,
                judge_timeout=float(ns.judge_timeout),
                judge_profile=ns.judge_profile,
            )
        except Exception:
            failures.append(f"{target.discipline}/{target.article}")
            continue
        summary_items_by_root.setdefault(batch_root, []).append(
            {
                "discipline": target.discipline,
                "article": target.article,
                "input_dir": str(target.article_dir),
                "output_dir": str(out_dir.resolve()),
                "aggregate_summary_path": str((out_dir / "aggregate_summary.json").resolve()),
                "overall_sample_count": aggregate.overall_sample_count,
            }
        )
    for batch_root, summary_items in sorted(summary_items_by_root.items(), key=lambda item: str(item[0])):
        batch_layout.write_stage_summary(batch_root, stage="evaluation", items=summary_items)
    if failures:
        raise RuntimeError(f"evaluate finished with failures: {', '.join(failures)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scimmr.evaluation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    evaluate = sub.add_parser("evaluate", help="evaluate direct/full-agent run outputs")
    evaluate.add_argument(
        "--input-dir",
        required=True,
        help="run 输入目录；支持 run 根目录、时间批次、学科目录、文章目录或单个候选结果目录",
    )
    evaluate.add_argument("--max-agent-turns", type=int, default=12, help="max agent turns budget for tool_budget_exceeded check")
    evaluate.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", ""), help="model name for LLM judge")
    evaluate.add_argument("--judge-base-url", default=os.getenv("OPENAI_BASE_URL", ""), help="OpenAI-compatible base URL for LLM judge")
    evaluate.add_argument("--judge-api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"), help="API key for LLM judge")
    evaluate.add_argument("--judge-timeout", type=float, default=120.0, help="timeout in seconds for each judge call")
    evaluate.add_argument(
        "--judge-profile",
        choices=["full", "accuracy-coverage"],
        default="full",
        help="judge scope: full axes, or correctness plus evidence/claim coverage only",
    )
    evaluate.add_argument("--skip-judge", action="store_true", help="skip LLM judge entirely (diagnostics only)")
    evaluate.add_argument("--agent-only", action="store_true", help="skip direct-vision evaluation and only run full-agent evaluation")
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    try:
        return int(ns.func(ns))
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


__all__ = ["build_parser", "main"]
