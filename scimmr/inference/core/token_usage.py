"""Provider-reported token usage helpers for QA operation runs and evaluation."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any, Iterator, Sequence


_TOKEN_USAGE_CONTEXT: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar(
    "scimmr.inference_token_usage",
    default=None,
)


def _coerce_token_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def normalize_token_usage(raw_usage: Any) -> dict[str, Any] | None:
    if not isinstance(raw_usage, dict):
        return None

    input_tokens = _coerce_token_int(
        raw_usage.get("input_tokens")
        or raw_usage.get("prompt_tokens")
        or raw_usage.get("prompt_token_count")
    )
    output_tokens = _coerce_token_int(
        raw_usage.get("output_tokens")
        or raw_usage.get("completion_tokens")
        or raw_usage.get("completion_token_count")
        or raw_usage.get("candidates_token_count")
    )
    total_tokens = _coerce_token_int(
        raw_usage.get("total_tokens")
        or raw_usage.get("total_token_count")
    )
    if total_tokens is None and (input_tokens is not None or output_tokens is not None):
        total_tokens = int(input_tokens or 0) + int(output_tokens or 0)
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None

    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }
    for key in (
        "input_token_details",
        "output_token_details",
        "prompt_tokens_details",
        "completion_tokens_details",
    ):
        value = raw_usage.get(key)
        if isinstance(value, dict):
            usage[key] = value
    return usage


def extract_response_token_usage(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    candidates: list[Any] = [payload.get("usage"), payload.get("token_usage"), payload]
    for candidate in candidates:
        usage = normalize_token_usage(candidate)
        if usage is not None:
            return usage
    return None


def _empty_bucket() -> dict[str, int]:
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def empty_token_usage_summary(*, include_calls: bool = True) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "total": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "call_count": 0,
        "usage_available_call_count": 0,
        "usage_missing_call_count": 0,
        "by_agent": {},
        "by_model": {},
    }
    if include_calls:
        summary["calls"] = []
    return summary


def coerce_token_usage_summary(summary: Any, *, include_calls: bool = True) -> dict[str, Any]:
    if not isinstance(summary, dict):
        return empty_token_usage_summary(include_calls=include_calls)

    output = empty_token_usage_summary(include_calls=include_calls)
    total = summary.get("total")
    if isinstance(total, dict):
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            output["total"][key] = int(total.get(key) or 0)
    for key in ("call_count", "usage_available_call_count", "usage_missing_call_count"):
        output[key] = int(summary.get(key) or 0)

    for bucket_key in ("by_agent", "by_model"):
        bucket = summary.get(bucket_key)
        if not isinstance(bucket, dict):
            continue
        for name, values in bucket.items():
            if not isinstance(values, dict):
                continue
            current = output[bucket_key].setdefault(str(name), _empty_bucket())
            for field in ("calls", "input_tokens", "output_tokens", "total_tokens"):
                current[field] += int(values.get(field) or 0)

    if include_calls:
        calls = summary.get("calls")
        if isinstance(calls, list):
            output["calls"] = [dict(call) for call in calls if isinstance(call, dict)]
    return output


def merge_token_usage_summaries(
    summaries: Sequence[dict[str, Any] | None],
    *,
    include_calls: bool = True,
) -> dict[str, Any]:
    merged = empty_token_usage_summary(include_calls=include_calls)
    for raw_summary in summaries:
        summary = coerce_token_usage_summary(raw_summary, include_calls=include_calls)
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            merged["total"][key] += int(summary["total"].get(key) or 0)
        for key in ("call_count", "usage_available_call_count", "usage_missing_call_count"):
            merged[key] += int(summary.get(key) or 0)

        for bucket_key in ("by_agent", "by_model"):
            for name, values in summary.get(bucket_key, {}).items():
                current = merged[bucket_key].setdefault(str(name), _empty_bucket())
                for field in ("calls", "input_tokens", "output_tokens", "total_tokens"):
                    current[field] += int(values.get(field) or 0)

        if include_calls:
            merged["calls"].extend(summary.get("calls", []))
    return merged


def record_token_usage(
    *,
    raw_usage: Any,
    agent: str,
    model: str,
    mode: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    usage = normalize_token_usage(raw_usage)
    entry: dict[str, Any] = {
        "agent": str(agent or "unknown"),
        "model": str(model or "unknown"),
        "mode": str(mode or ""),
        "usage_available": usage is not None,
        "input_tokens": usage.get("input_tokens") if usage else None,
        "output_tokens": usage.get("output_tokens") if usage else None,
        "total_tokens": usage.get("total_tokens") if usage else None,
    }
    if usage:
        for key in (
            "input_token_details",
            "output_token_details",
            "prompt_tokens_details",
            "completion_tokens_details",
        ):
            if key in usage:
                entry[key] = usage[key]
    if extra:
        for key, value in extra.items():
            if value is None:
                continue
            entry[key] = value

    collector = _TOKEN_USAGE_CONTEXT.get()
    if collector is not None:
        collector.append(entry)
    return entry


@contextmanager
def collect_token_usage() -> Iterator[list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    token = _TOKEN_USAGE_CONTEXT.set(calls)
    try:
        yield calls
    finally:
        _TOKEN_USAGE_CONTEXT.reset(token)


def summarize_token_usage(
    calls: Sequence[dict[str, Any]],
    *,
    include_calls: bool = True,
) -> dict[str, Any]:
    summary = empty_token_usage_summary(include_calls=include_calls)
    for raw_call in calls:
        if not isinstance(raw_call, dict):
            continue
        call = dict(raw_call)
        summary["call_count"] += 1
        if call.get("usage_available"):
            summary["usage_available_call_count"] += 1
            input_tokens = int(call.get("input_tokens") or 0)
            output_tokens = int(call.get("output_tokens") or 0)
            total_tokens = int(call.get("total_tokens") or (input_tokens + output_tokens))
            summary["total"]["input_tokens"] += input_tokens
            summary["total"]["output_tokens"] += output_tokens
            summary["total"]["total_tokens"] += total_tokens
        else:
            summary["usage_missing_call_count"] += 1
            input_tokens = 0
            output_tokens = 0
            total_tokens = 0

        agent = str(call.get("agent") or "unknown")
        agent_bucket = summary["by_agent"].setdefault(agent, _empty_bucket())
        agent_bucket["calls"] += 1
        agent_bucket["input_tokens"] += input_tokens
        agent_bucket["output_tokens"] += output_tokens
        agent_bucket["total_tokens"] += total_tokens

        model = str(call.get("model") or "unknown")
        model_bucket = summary["by_model"].setdefault(model, _empty_bucket())
        model_bucket["calls"] += 1
        model_bucket["input_tokens"] += input_tokens
        model_bucket["output_tokens"] += output_tokens
        model_bucket["total_tokens"] += total_tokens

        if include_calls:
            summary["calls"].append(call)
    return summary


__all__ = [
    "coerce_token_usage_summary",
    "collect_token_usage",
    "empty_token_usage_summary",
    "extract_response_token_usage",
    "merge_token_usage_summaries",
    "normalize_token_usage",
    "record_token_usage",
    "summarize_token_usage",
]
