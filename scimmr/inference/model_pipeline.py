"""Parallel model pipeline orchestration for agentic run + evaluation."""

from __future__ import annotations

import os
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from scimmr.evaluation.core.evaluation_runner import run_evaluation_from_run_dir

from .core import batch_layout
from .core.runner import run_batch


@dataclass(frozen=True)
class ModelPipelineSpec:
    label: str
    model: str
    base_url: str
    api_key: str


def parse_model_spec(text: str) -> ModelPipelineSpec:
    parts = str(text or "").split("::")
    if len(parts) != 4:
        raise ValueError("model spec must be 'label::model::base_url::api_key_or_env'")
    label, model, base_url, api_key_raw = (part.strip() for part in parts)
    if not label or not model or not base_url or not api_key_raw:
        raise ValueError("model spec fields must all be non-empty")
    if api_key_raw.startswith("env:"):
        env_name = api_key_raw[4:].strip()
        if not env_name:
            raise ValueError("env: api key reference must include an environment variable name")
        api_key = str(os.environ.get(env_name) or "").strip()
        if not api_key:
            raise ValueError(f"environment variable is empty: {env_name}")
    else:
        api_key = api_key_raw
    return ModelPipelineSpec(label=label, model=model, base_url=base_url, api_key=api_key)


def run_model_run_stage(
    spec: ModelPipelineSpec,
    *,
    input_dir: str | Path,
    search_result_count: int,
    fetch_max_chars: int,
    max_agent_turns: int,
    agent_mode: str,
    agent_image_mode: str,
    enable_caption_tool: bool,
    agent_tool_profile: str = "full",
    quiet_progress: bool = True,
) -> dict[str, Any]:
    targets = batch_layout.discover_qa_article_targets(Path(input_dir))
    batch_now = datetime.now()
    batch_name = batch_layout.build_run_batch_name(
        spec.model,
        agent_only=True,
        agent_image_mode=agent_image_mode,
        enable_caption_tool=enable_caption_tool,
        agent_tool_profile=agent_tool_profile,
        now=batch_now,
    )
    batch_root = batch_layout.stage_batch_root("run", now=batch_now, batch_name=batch_name)
    failures: list[dict[str, str]] = []
    items: list[dict[str, Any]] = []
    for target in targets:
        out_dir = batch_layout.default_stage_output_dir(
            "run",
            target.discipline,
            target.article,
            now=batch_now,
            batch_name=batch_name,
        )
        run_ns = Namespace(
            candidates_dir=str(target.article_dir),
            out_dir=str(out_dir),
            model=spec.model,
            base_url=spec.base_url,
            api_key=spec.api_key,
            search_result_count=search_result_count,
            fetch_max_chars=fetch_max_chars,
            max_agent_turns=max_agent_turns,
            agent_only=True,
            direct_only=False,
            agent_mode=agent_mode,
            agent_image_mode=agent_image_mode,
            enable_caption_tool=enable_caption_tool,
            agent_tool_profile=agent_tool_profile,
            quiet_progress=quiet_progress,
            structured_output=True,
        )
        try:
            payload = run_batch(run_ns)
        except Exception as exc:
            failures.append(
                {
                    "discipline": target.discipline,
                    "article": target.article,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        items.append(
            {
                "discipline": target.discipline,
                "article": target.article,
                "input_dir": str(target.article_dir),
                "output_dir": str(out_dir.resolve()),
                "summary_path": str((out_dir / "summary.json").resolve()),
                "candidate_count": len(payload.get("outputs") or []),
            }
        )
    batch_layout.write_stage_summary(batch_root, stage="run", items=items)
    return {
        "batch_name": batch_name,
        "batch_root": str(batch_root.resolve()),
        "run_mode": batch_layout.run_mode_dir_name(
            agent_only=True,
            agent_image_mode=agent_image_mode,
            enable_caption_tool=enable_caption_tool,
        ),
        "items": items,
        "failures": failures,
    }


def run_model_evaluation_stage(
    spec: ModelPipelineSpec,
    *,
    run_stage_result: dict[str, Any],
    judge_model: str,
    judge_base_url: str,
    judge_api_key: str,
    judge_timeout: float,
    max_agent_turns: int,
) -> dict[str, Any]:
    run_items = list(run_stage_result.get("items") or [])
    if not run_items:
        return {
            "batch_name": "",
            "batch_root": "",
            "items": [],
            "failures": [],
            "skipped": True,
        }
    batch_now = datetime.now()
    batch_name = batch_layout.build_evaluation_batch_name(
        spec.model,
        str(run_stage_result.get("run_mode") or "agentic"),
        judge_model,
        now=batch_now,
    )
    batch_root = batch_layout.stage_batch_root("evaluation", now=batch_now, batch_name=batch_name)
    failures: list[dict[str, str]] = []
    items: list[dict[str, Any]] = []
    for item in run_items:
        discipline = str(item["discipline"])
        article = str(item["article"])
        out_dir = batch_layout.default_stage_output_dir(
            "evaluation",
            discipline,
            article,
            now=batch_now,
            batch_name=batch_name,
        )
        try:
            aggregate = run_evaluation_from_run_dir(
                run_dir=str(item["output_dir"]),
                out_dir=str(out_dir),
                max_agent_turns=max_agent_turns,
                include_direct=False,
                include_full=True,
                judge_model=judge_model,
                judge_base_url=judge_base_url,
                judge_api_key=judge_api_key,
                judge_timeout=judge_timeout,
            )
        except Exception as exc:
            failures.append(
                {
                    "discipline": discipline,
                    "article": article,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        items.append(
            {
                "discipline": discipline,
                "article": article,
                "input_dir": str(item["output_dir"]),
                "output_dir": str(out_dir.resolve()),
                "aggregate_summary_path": str((out_dir / "aggregate_summary.json").resolve()),
                "overall_sample_count": aggregate.overall_sample_count,
            }
        )
    batch_layout.write_stage_summary(batch_root, stage="evaluation", items=items)
    return {
        "batch_name": batch_name,
        "batch_root": str(batch_root.resolve()),
        "items": items,
        "failures": failures,
        "skipped": False,
    }


def run_model_pipeline(
    spec: ModelPipelineSpec,
    *,
    input_dir: str | Path,
    judge_model: str,
    judge_base_url: str,
    judge_api_key: str,
    search_result_count: int = 10,
    fetch_max_chars: int = 12000,
    max_agent_turns: int = 50,
    judge_timeout: float = 120.0,
    agent_mode: str = "tool-only",
    agent_image_mode: str = "tool",
    enable_caption_tool: bool = False,
    agent_tool_profile: str = "full",
    quiet_progress: bool = True,
) -> dict[str, Any]:
    run_stage = run_model_run_stage(
        spec,
        input_dir=input_dir,
        search_result_count=search_result_count,
        fetch_max_chars=fetch_max_chars,
        max_agent_turns=max_agent_turns,
        agent_mode=agent_mode,
        agent_image_mode=agent_image_mode,
        enable_caption_tool=enable_caption_tool,
        agent_tool_profile=agent_tool_profile,
        quiet_progress=quiet_progress,
    )
    evaluation_stage = run_model_evaluation_stage(
        spec,
        run_stage_result=run_stage,
        judge_model=judge_model,
        judge_base_url=judge_base_url,
        judge_api_key=judge_api_key,
        judge_timeout=judge_timeout,
        max_agent_turns=max_agent_turns,
    )
    return {
        "label": spec.label,
        "model": spec.model,
        "base_url": spec.base_url,
        "run": run_stage,
        "evaluation": evaluation_stage,
    }


def _run_model_pipeline_worker(spec_payload: dict[str, str], kwargs: dict[str, Any]) -> dict[str, Any]:
    return run_model_pipeline(ModelPipelineSpec(**spec_payload), **kwargs)


def run_parallel_model_pipelines(
    specs: list[ModelPipelineSpec],
    *,
    input_dir: str | Path,
    judge_model: str,
    judge_base_url: str,
    judge_api_key: str,
    max_workers: int = 5,
    search_result_count: int = 10,
    fetch_max_chars: int = 12000,
    max_agent_turns: int = 50,
    judge_timeout: float = 120.0,
    agent_mode: str = "tool-only",
    agent_image_mode: str = "tool",
    enable_caption_tool: bool = False,
    agent_tool_profile: str = "full",
    quiet_progress: bool = True,
) -> dict[str, Any]:
    worker_count = min(max(1, int(max_workers)), len(specs)) if specs else 0
    worker_kwargs = {
        "input_dir": str(Path(input_dir)),
        "judge_model": judge_model,
        "judge_base_url": judge_base_url,
        "judge_api_key": judge_api_key,
        "search_result_count": search_result_count,
        "fetch_max_chars": fetch_max_chars,
        "max_agent_turns": max_agent_turns,
        "judge_timeout": judge_timeout,
        "agent_mode": agent_mode,
        "agent_image_mode": agent_image_mode,
        "enable_caption_tool": enable_caption_tool,
        "agent_tool_profile": agent_tool_profile,
        "quiet_progress": quiet_progress,
    }
    models: list[dict[str, Any]] = []
    worker_failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(max_workers=worker_count or 1) as executor:
        future_map = {
            executor.submit(_run_model_pipeline_worker, asdict(spec), worker_kwargs): spec
            for spec in specs
        }
        for future in as_completed(future_map):
            spec = future_map[future]
            try:
                models.append(future.result())
            except Exception as exc:
                worker_failures.append(
                    {
                        "label": spec.label,
                        "model": spec.model,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    models.sort(key=lambda item: str(item.get("label") or item.get("model") or ""))
    return {
        "requested_worker_count": max_workers,
        "worker_count": worker_count,
        "models": models,
        "worker_failures": worker_failures,
    }


__all__ = [
    "ModelPipelineSpec",
    "parse_model_spec",
    "run_model_pipeline",
    "run_parallel_model_pipelines",
]
