"""CLI for the run-time QA execution package."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    def load_dotenv() -> None:
        return None

from .core import batch_layout
from .core.compression import default_page_text_compressor
from .core.environment import QAOperationEnvironment
from .core.runner import run_batch
from .model_pipeline import parse_model_spec, run_parallel_model_pipelines


def _load_action_payload(ns: argparse.Namespace) -> dict[str, Any]:
    if getattr(ns, "action_json", ""):
        payload = json.loads(ns.action_json)
    elif getattr(ns, "action_file", ""):
        payload = json.loads(Path(ns.action_file).expanduser().read_text(encoding="utf-8"))
    else:
        raise ValueError("please pass --action-json or --action-file")
    if not isinstance(payload, dict):
        raise ValueError("action payload must be a JSON object")
    return payload


def cmd_init_task(ns: argparse.Namespace) -> int:
    env = QAOperationEnvironment(ns.run_dir)
    payload = env.initialize_run(
        ns.qa_json,
        candidate_id=str(ns.candidate_id or "").strip() or None,
        question_prefix=str(ns.question_prefix or "").strip(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_run_action(ns: argparse.Namespace) -> int:
    env = QAOperationEnvironment(
        ns.run_dir,
        page_text_compressor=default_page_text_compressor(),
        search_result_count=ns.search_result_count,
        fetch_max_chars=ns.fetch_max_chars,
    )
    payload = _load_action_payload(ns)
    result = env.run_action(payload)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_replay(ns: argparse.Namespace) -> int:
    env = QAOperationEnvironment(ns.run_dir)
    print(json.dumps(env.replay(), ensure_ascii=False, indent=2))
    return 0


def _validate_direct_input_args(ns: argparse.Namespace) -> None:
    if str(getattr(ns, "direct_input_mode", "vision") or "vision") != "caption":
        return
    if not bool(getattr(ns, "direct_only", False)):
        raise ValueError("--direct-input-mode caption requires --direct-only")
    if str(getattr(ns, "direct_evidence_mode", "none") or "none") != "none":
        raise ValueError("--direct-input-mode caption cannot be combined with --direct-evidence-mode hint")


def cmd_run_batch_test(ns: argparse.Namespace) -> int:
    _validate_direct_input_args(ns)
    if not ns.model or not ns.base_url:
        raise ValueError("run-batch-test requires RUN_MODEL / OPENAI_BASE_URL or explicit --model / --base-url")
    payload = run_batch(ns)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_run(ns: argparse.Namespace) -> int:
    _validate_direct_input_args(ns)
    if not ns.model or not ns.base_url:
        raise ValueError("run requires RUN_MODEL / OPENAI_BASE_URL or explicit --model / --base-url")
    targets = batch_layout.discover_qa_article_targets(Path(str(ns.input_dir or "").strip()))
    if not targets:
        raise ValueError(f"no multihop_qa_output.json found under {ns.input_dir}")
    batch_now = datetime.now()
    batch_name = batch_layout.build_run_batch_name(
        ns.model,
        agent_only=bool(ns.agent_only),
        direct_only=bool(ns.direct_only),
        agent_image_mode=ns.agent_image_mode,
        enable_caption_tool=ns.enable_caption_tool,
        agent_tool_profile=ns.agent_tool_profile,
        direct_evidence_mode=ns.direct_evidence_mode,
        direct_input_mode=ns.direct_input_mode,
        now=batch_now,
    )
    batch_root = batch_layout.stage_batch_root("run", now=batch_now, batch_name=batch_name)
    failures: list[str] = []
    summary_items: list[dict[str, Any]] = []
    for target in targets:
        out_dir = batch_layout.default_stage_output_dir(
            "run",
            target.discipline,
            target.article,
            now=batch_now,
            batch_name=batch_name,
        )
        run_ns = argparse.Namespace(
            candidates_dir=str(target.article_dir),
            out_dir=str(out_dir),
            model=ns.model,
            base_url=ns.base_url,
            api_key=ns.api_key,
            search_result_count=ns.search_result_count,
            fetch_max_chars=ns.fetch_max_chars,
            max_agent_turns=ns.max_agent_turns,
            agent_only=ns.agent_only,
            direct_only=ns.direct_only,
            direct_evidence_mode=ns.direct_evidence_mode,
            direct_input_mode=ns.direct_input_mode,
            agent_mode=ns.agent_mode,
            agent_image_mode=ns.agent_image_mode,
            enable_caption_tool=ns.enable_caption_tool,
            agent_tool_profile=ns.agent_tool_profile,
            quiet_progress=ns.quiet_progress,
            structured_output=True,
        )
        try:
            payload = run_batch(run_ns)
        except Exception:
            failures.append(f"{target.discipline}/{target.article}")
            continue
        summary_items.append(
            {
                "discipline": target.discipline,
                "article": target.article,
                "input_dir": str(target.article_dir),
                "output_dir": str(out_dir.resolve()),
                "summary_path": str((out_dir / "summary.json").resolve()),
                "candidate_count": len(payload.get("outputs") or []),
            }
        )
    batch_layout.write_stage_summary(batch_root, stage="run", items=summary_items)
    if failures:
        raise RuntimeError(f"run finished with failures: {', '.join(failures)}")
    return 0


def cmd_run_model_pipelines(ns: argparse.Namespace) -> int:
    if not ns.judge_model or not ns.judge_base_url:
        raise ValueError("run-model-pipelines requires JUDGE_MODEL / OPENAI_BASE_URL or explicit --judge-model / --judge-base-url")
    specs = [parse_model_spec(item) for item in ns.model_spec]
    payload = run_parallel_model_pipelines(
        specs,
        input_dir=ns.input_dir,
        judge_model=ns.judge_model,
        judge_base_url=ns.judge_base_url,
        judge_api_key=ns.judge_api_key,
        max_workers=ns.max_workers,
        search_result_count=ns.search_result_count,
        fetch_max_chars=ns.fetch_max_chars,
        max_agent_turns=ns.max_agent_turns,
        judge_timeout=ns.judge_timeout,
        agent_mode=ns.agent_mode,
        agent_image_mode=ns.agent_image_mode,
        enable_caption_tool=ns.enable_caption_tool,
        agent_tool_profile=ns.agent_tool_profile,
        quiet_progress=ns.quiet_progress,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload.get("worker_failures"):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="scimmr.inference")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_cmd = sub.add_parser("run", help="run direct + agentic answers from QA outputs")
    run_cmd.add_argument(
        "--input-dir",
        required=True,
        help="QA 输入目录；支持 qa 根目录、时间批次、学科目录、文章目录或单个 candidate 目录",
    )
    run_cmd.add_argument("--model", default=os.getenv("RUN_MODEL", ""), help="OpenAI-compatible model name")
    run_cmd.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible base URL",
    )
    run_cmd.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"), help="OpenAI-compatible API key")
    run_cmd.add_argument(
        "--search-result-count",
        type=int,
        default=10,
        help="number of search results to return",
    )
    run_cmd.add_argument("--fetch-max-chars", type=int, default=12000, help="maximum characters per fetched page before compression")
    run_cmd.add_argument("--max-agent-turns", type=int, default=50, help="maximum model/tool-selection turns per candidate")
    run_cmd.add_argument("--agent-only", action="store_true", help="skip direct-answer calls and run only the agentic test")
    run_cmd.add_argument("--direct-only", action="store_true", help="skip agentic test and run only the direct-answer calls")
    run_cmd.add_argument(
        "--direct-evidence-mode",
        choices=["none", "hint"],
        default="none",
        help="direct-answer evidence hint mode: none keeps the baseline prompt, hint appends selected evidence statements",
    )
    run_cmd.add_argument(
        "--direct-input-mode",
        choices=["vision", "caption"],
        default="vision",
        help="direct-answer reference input: image pixels (vision) or source-paper captions only (caption)",
    )
    run_cmd.add_argument(
        "--agent-mode",
        choices=["tool-only", "react-json"],
        default="tool-only",
        help="agent loop style: function-tool action only, or ReAct JSON with explicit reasoning plus action/finish decisions",
    )
    run_cmd.add_argument(
        "--agent-image-mode",
        choices=["tool", "inline"],
        default="tool",
        help="agent image visibility: fetch_image/crop one-turn tool mode, or attach available images directly every turn",
    )
    run_cmd.add_argument(
        "--enable-caption-tool",
        action="store_true",
        help="enable update_image_caption in tool image mode so the model can persist concise image observations",
    )
    run_cmd.add_argument(
        "--agent-tool-profile",
        choices=["full", "crop-only"],
        default="full",
        help="visible agent tool set: full, or crop-only plus finish for crop-only visual ablations",
    )
    run_cmd.add_argument("--quiet-progress", action="store_true", help="disable stderr progress logs during batch tests")
    run_cmd.set_defaults(func=cmd_run)

    pipelines = sub.add_parser("run-model-pipelines", help="run 1 model per worker: agentic run first, then agentic evaluation")
    pipelines.add_argument(
        "--input-dir",
        required=True,
        help="QA 输入目录；通常传 data/output/qa/benchmark",
    )
    pipelines.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="model worker spec: label::model::base_url::api_key_or_env, where env refs use env:VARNAME",
    )
    pipelines.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", ""), help="model name for LLM judge")
    pipelines.add_argument("--judge-base-url", default=os.getenv("OPENAI_BASE_URL", ""), help="OpenAI-compatible base URL for LLM judge")
    pipelines.add_argument("--judge-api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"), help="API key for LLM judge")
    pipelines.add_argument("--judge-timeout", type=float, default=120.0, help="timeout in seconds for each judge call")
    pipelines.add_argument("--max-workers", type=int, default=5, help="maximum concurrent model workers")
    pipelines.add_argument(
        "--search-result-count",
        type=int,
        default=10,
        help="number of search results to return",
    )
    pipelines.add_argument("--fetch-max-chars", type=int, default=12000, help="maximum characters per fetched page before compression")
    pipelines.add_argument("--max-agent-turns", type=int, default=50, help="maximum model/tool-selection turns per candidate")
    pipelines.add_argument(
        "--agent-mode",
        choices=["tool-only", "react-json"],
        default="tool-only",
        help="agent loop style: function-tool action only, or ReAct JSON with explicit reasoning plus action/finish decisions",
    )
    pipelines.add_argument(
        "--agent-image-mode",
        choices=["tool", "inline"],
        default="tool",
        help="agent image visibility: fetch_image/crop one-turn tool mode, or attach available images directly every turn",
    )
    pipelines.add_argument(
        "--enable-caption-tool",
        action="store_true",
        help="enable update_image_caption in tool image mode so the model can persist concise image observations",
    )
    pipelines.add_argument(
        "--agent-tool-profile",
        choices=["full", "crop-only"],
        default="full",
        help="visible agent tool set: full, or crop-only plus finish for crop-only visual ablations",
    )
    pipelines.add_argument("--quiet-progress", action="store_true", help="disable stderr progress logs during run stage")
    pipelines.set_defaults(func=cmd_run_model_pipelines)

    init_task = sub.add_parser("init-task", help="initialize a QA-operation run directory")
    init_task.add_argument("--qa-json", required=True, help="path to multihop_qa_output.json")
    init_task.add_argument("--run-dir", required=True, help="run output directory")
    init_task.add_argument("--candidate-id", default="", help="optional candidate_id for root QA json")
    init_task.add_argument("--question-prefix", default="", help="optional question prefix to persist into task.json")
    init_task.set_defaults(func=cmd_init_task)

    run_action = sub.add_parser("run-action", help="apply one action to an initialized run")
    run_action.add_argument("--run-dir", required=True, help="run output directory")
    run_action.add_argument("--action-json", default="", help="inline JSON action payload")
    run_action.add_argument("--action-file", default="", help="path to action JSON file")
    run_action.add_argument(
        "--search-result-count",
        type=int,
        default=10,
        help="number of search results to return",
    )
    run_action.add_argument("--fetch-max-chars", type=int, default=12000, help="maximum characters per fetched page before compression")
    run_action.set_defaults(func=cmd_run_action)

    replay = sub.add_parser("replay", help="show state and trajectory for a run")
    replay.add_argument("--run-dir", required=True, help="run output directory")
    replay.set_defaults(func=cmd_replay)

    batch = sub.add_parser("run-batch-test", help="run direct and action-based model tests for candidate QA files")
    batch.add_argument("--candidates-dir", required=True, help="directory containing candidate_*/multihop_qa_output.json")
    batch.add_argument("--out-dir", required=True, help="directory for answer-test outputs")
    batch.add_argument("--model", default=os.getenv("RUN_MODEL", ""), help="OpenAI-compatible model name (defaults to RUN_MODEL)")
    batch.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible base URL",
    )
    batch.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"), help="OpenAI-compatible API key")
    batch.add_argument(
        "--search-result-count",
        type=int,
        default=10,
        help="number of search results to return",
    )
    batch.add_argument("--fetch-max-chars", type=int, default=12000, help="maximum characters per fetched page before compression")
    batch.add_argument("--max-agent-turns", type=int, default=50, help="maximum model/tool-selection turns per candidate")
    batch.add_argument("--agent-only", action="store_true", help="skip direct-answer calls and run only the agentic test")
    batch.add_argument("--direct-only", action="store_true", help="skip agentic test and run only the direct-answer calls")
    batch.add_argument(
        "--direct-evidence-mode",
        choices=["none", "hint"],
        default="none",
        help="direct-answer evidence hint mode: none keeps the baseline prompt, hint appends selected evidence statements",
    )
    batch.add_argument(
        "--direct-input-mode",
        choices=["vision", "caption"],
        default="vision",
        help="direct-answer reference input: image pixels (vision) or source-paper captions only (caption)",
    )
    batch.add_argument(
        "--agent-mode",
        choices=["tool-only", "react-json"],
        default="tool-only",
        help="agent loop style: function-tool action only, or ReAct JSON with explicit reasoning plus action/finish decisions",
    )
    batch.add_argument(
        "--agent-image-mode",
        choices=["tool", "inline"],
        default="tool",
        help="agent image visibility: fetch_image/crop one-turn tool mode, or attach available images directly every turn",
    )
    batch.add_argument(
        "--enable-caption-tool",
        action="store_true",
        help="enable update_image_caption in tool image mode so the model can persist concise image observations",
    )
    batch.add_argument(
        "--agent-tool-profile",
        choices=["full", "crop-only"],
        default="full",
        help="visible agent tool set: full, or crop-only plus finish for crop-only visual ablations",
    )
    batch.add_argument("--quiet-progress", action="store_true", help="disable stderr progress logs during batch tests")
    batch.add_argument(
        "--structured-output",
        action="store_true",
        help="write run_record.json (instead of candidate_XX_answers.json) to match `run` command layout",
    )
    batch.set_defaults(func=cmd_run_batch_test)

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
