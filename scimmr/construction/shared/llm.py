"""
Figure-KG scoped LLM factory and invocation helpers.

Copied from the legacy shared helper so ``scimmr.construction`` can run independently of
the old root-level multi-agent stack.
"""

from __future__ import annotations

import base64
import contextvars
import json
import logging
import mimetypes
import random
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Sequence, Union

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, message_chunk_to_message
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    DefaultAsyncHttpxClient,
    DefaultHttpxClient,
    InternalServerError,
    RateLimitError,
)

from scimmr.construction.shared.config import (
    LLM_INVOKE_HARD_MAX_ATTEMPTS,
    LLM_INVOKE_EXTRA_RETRIES,
    LLM_INVOKE_RETRY_BACKOFF_MAX_SEC,
    LLM_INVOKE_RETRY_BACKOFF_SEC,
    LLM_REQUEST_TIMEOUT,
    LLM_STREAM_INCLUDE_USAGE,
    LLM_STREAM_STDOUT,
    LLM_TRUST_ENV,
    LLM_USE_STREAMING,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    endpoint_url_is_local,
    resolve_llm_openai_proxy,
)


def _timeout_label() -> str:
    if LLM_REQUEST_TIMEOUT is None:
        return "unset (client default — can appear stuck for a long time)"
    return f"{LLM_REQUEST_TIMEOUT:g}s"


logger = logging.getLogger(__name__)

_VLLM_TOOL_DOC = "https://docs.vllm.ai/en/latest/features/tool_calling.html"
_TOKEN_USAGE_CONTEXT: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar(
    "scimmr.construction_llm_token_usage",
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


def _normalise_token_usage(raw_usage: Any) -> dict[str, Any] | None:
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
    for details_key in (
        "input_token_details",
        "output_token_details",
        "prompt_tokens_details",
        "completion_tokens_details",
    ):
        value = raw_usage.get(details_key)
        if isinstance(value, dict):
            usage[details_key] = value
    return usage


def _extract_message_token_usage(message: Any) -> dict[str, Any] | None:
    candidates: list[Any] = []
    usage_metadata = getattr(message, "usage_metadata", None)
    if isinstance(usage_metadata, dict):
        candidates.append(usage_metadata)

    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, dict):
        candidates.extend(
            [
                response_metadata.get("token_usage"),
                response_metadata.get("usage"),
                response_metadata,
            ]
        )

    additional_kwargs = getattr(message, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        candidates.extend(
            [
                additional_kwargs.get("token_usage"),
                additional_kwargs.get("usage"),
            ]
        )

    for candidate in candidates:
        usage = _normalise_token_usage(candidate)
        if usage is not None:
            return usage
    return None


def _llm_model_name(llm: Any) -> str | None:
    for attr in ("model_name", "model", "model_id"):
        value = getattr(llm, attr, None)
        if value:
            return str(value)
    return None


def _record_llm_token_usage(
    *,
    llm: Any,
    response: Any,
    agent: str,
    mode: str,
    attempts: int,
    method: str | None = None,
) -> None:
    collector = _TOKEN_USAGE_CONTEXT.get()
    if collector is None:
        return
    usage = _extract_message_token_usage(response)
    entry: dict[str, Any] = {
        "agent": agent,
        "model": _llm_model_name(llm),
        "mode": mode,
        "attempts": max(1, int(attempts or 1)),
        "usage_available": usage is not None,
        "input_tokens": usage.get("input_tokens") if usage else None,
        "output_tokens": usage.get("output_tokens") if usage else None,
        "total_tokens": usage.get("total_tokens") if usage else None,
    }
    if method:
        entry["method"] = method
    if usage:
        for key in (
            "input_token_details",
            "output_token_details",
            "prompt_tokens_details",
            "completion_tokens_details",
        ):
            if key in usage:
                entry[key] = usage[key]
    collector.append(entry)


@contextmanager
def collect_llm_token_usage() -> Iterator[list[dict[str, Any]]]:
    """
    Collect token usage reported by provider responses inside the current context.

    The collector only records provider-reported usage. It does not estimate tokens
    when a gateway omits usage metadata.
    """
    calls: list[dict[str, Any]] = []
    token = _TOKEN_USAGE_CONTEXT.set(calls)
    try:
        yield calls
    finally:
        _TOKEN_USAGE_CONTEXT.reset(token)


def summarize_llm_token_usage(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    by_agent: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, int]] = {}
    usage_available_count = 0
    usage_missing_count = 0

    for call in calls:
        if not isinstance(call, dict) or not call.get("usage_available"):
            usage_missing_count += 1
            continue
        usage_available_count += 1
        input_tokens = int(call.get("input_tokens") or 0)
        output_tokens = int(call.get("output_tokens") or 0)
        total_tokens = int(call.get("total_tokens") or (input_tokens + output_tokens))
        total["input_tokens"] += input_tokens
        total["output_tokens"] += output_tokens
        total["total_tokens"] += total_tokens

        agent = str(call.get("agent") or "unknown")
        agent_bucket = by_agent.setdefault(agent, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        agent_bucket["calls"] += 1
        agent_bucket["input_tokens"] += input_tokens
        agent_bucket["output_tokens"] += output_tokens
        agent_bucket["total_tokens"] += total_tokens

        model = str(call.get("model") or "unknown")
        model_bucket = by_model.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        model_bucket["calls"] += 1
        model_bucket["input_tokens"] += input_tokens
        model_bucket["output_tokens"] += output_tokens
        model_bucket["total_tokens"] += total_tokens

    return {
        "total": total,
        "call_count": len(calls),
        "usage_available_call_count": usage_available_count,
        "usage_missing_call_count": usage_missing_count,
        "by_agent": by_agent,
        "by_model": by_model,
        "calls": [dict(call) for call in calls],
    }


def _retry_backoff_delay(failure_index: int) -> float:
    """Increasing delay after each failed attempt (``failure_index`` is 1-based)."""
    base = LLM_INVOKE_RETRY_BACKOFF_SEC * (1.0 + random.random() * 0.25)
    scaled = base * (1.45 ** min(failure_index - 1, 14))
    return min(LLM_INVOKE_RETRY_BACKOFF_MAX_SEC, scaled)


def _llm_max_attempts() -> tuple[int, str]:
    if LLM_INVOKE_EXTRA_RETRIES < 0:
        max_attempts = max(1, int(LLM_INVOKE_HARD_MAX_ATTEMPTS))
        return max_attempts, f"∞ (capped at {max_attempts})"
    max_attempts = 1 + max(0, int(LLM_INVOKE_EXTRA_RETRIES))
    return max_attempts, str(max_attempts)


def _openai_error_text(exc: BaseException) -> str:
    parts: list[str] = []

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if msg:
                parts.append(str(msg))

    msg = str(exc)
    if msg:
        parts.append(msg)

    return "\n".join(parts)


def _looks_like_nonretryable_schema_error(exc: BaseException) -> bool:
    text = _openai_error_text(exc).lower()
    if not text:
        return False
    if "invalid_json_schema" in text:
        return True
    if "invalid schema for response_format" in text:
        return True
    if "response_format" in text and "additionalproperties" in text:
        return True
    return False


def _is_retryable_openai_transport_error(exc: BaseException) -> bool:
    """True for transient server/network overload errors."""
    if _looks_like_nonretryable_schema_error(exc):
        return False
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, InternalServerError):
        code = getattr(exc, "status_code", None)
        if code is None:
            return True
        return code in (500, 502, 503, 504, 529)
    return False


def _raise_vllm_tooling_hint_if_applicable(exc: BadRequestError) -> None:
    """Turn opaque vLLM 400s about tool_choice/parser into an actionable error."""
    msg = ""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message", "") or "")
    if not msg:
        msg = str(exc)
    low = msg.lower()
    if "tool-call-parser" not in low and "enable-auto-tool-choice" not in low:
        return
    raise RuntimeError(
        "vLLM rejected this request because tool calling is not fully enabled on the server.\n\n"
        "You must start vLLM with a tool-call parser, for example:\n"
        "  vllm serve <model> --tool-call-parser hermes\n"
        "Many Qwen Instruct checkpoints use ``hermes``; Qwen3-Coder style models often use "
        "``qwen3_xml``. Pick the parser that matches your model — see:\n"
        f"  {_VLLM_TOOL_DOC}\n\n"
        "If the client uses implicit or explicit tool_choice=auto, also add:\n"
        "  --enable-auto-tool-choice\n\n"
        f"Underlying API error: {msg}"
    ) from exc


def _chunk_content_as_text(content: Any) -> str:
    """Normalise streamed ``chunk.content`` to printable text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text") or "")
                elif "text" in block:
                    parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def message_text(message: Any) -> str:
    """Extract visible text from LLM replies across plain and structured paths."""
    content = getattr(message, "content", message)
    return _chunk_content_as_text(content)


def build_multimodal_user_content(
    text: str,
    image_paths: Sequence[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """
    Build OpenAI-style multimodal user content blocks from local image paths.

    Images are embedded as data URLs so downstream callers can stay repo-local
    without requiring externally hosted assets.
    """
    blocks: list[dict[str, Any]] = [{"type": "text", "text": str(text or "")}]
    for raw_path in image_paths or ():
        path = Path(raw_path).expanduser().resolve()
        mime, _ = mimetypes.guess_type(path.name)
        if not mime:
            mime = "image/jpeg"
        payload = base64.b64encode(path.read_bytes()).decode("ascii")
        blocks.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime};base64,{payload}",
                },
            }
        )
    return blocks


def aimessage_supplementary_trace_text(message: BaseMessage) -> str:
    """
    Text some providers store outside ``AIMessage.content``.
    Merged into traces so tool rounds still show visible thinking.
    """
    if not isinstance(message, AIMessage):
        return ""
    parts: list[str] = []

    extra = getattr(message, "additional_kwargs", None) or {}
    if isinstance(extra, dict):
        for key in (
            "reasoning_content",
            "reasoning",
            "thinking",
            "thought",
        ):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        for nested_key in ("google", "metadata"):
            blob = extra.get(nested_key)
            if isinstance(blob, dict):
                for key in ("reasoning", "thinking", "thought"):
                    v = blob.get(key)
                    if isinstance(v, str) and v.strip():
                        parts.append(v.strip())

    meta = getattr(message, "response_metadata", None) or {}
    if isinstance(meta, dict):
        for key in ("reasoning", "thinking"):
            v = meta.get(key)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())

    if not parts:
        return ""
    seen: set[str] = set()
    uniq: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return "\n\n".join(uniq)


def invoke_llm(
    llm: ChatOpenAI,
    messages: Sequence[BaseMessage],
    *,
    agent: str = "llm",
) -> Union[AIMessage, BaseMessage]:
    """
    Run the chat model with timing logs and transport-level retry handling.
    """
    t0 = time.perf_counter()
    max_attempts, max_label = _llm_max_attempts()

    if not LLM_USE_STREAMING:
        logger.info(
            "[%s] LLM request starting (invoke, no stream) | timeout=%s | max_attempts=%s",
            agent,
            _timeout_label(),
            max_label,
        )
        failures = 0
        try:
            while True:
                try:
                    logger.info("[%s] invoke attempt %d/%s", agent, failures + 1, max_label)
                    response = llm.invoke(messages)
                    _record_llm_token_usage(
                        llm=llm,
                        response=response,
                        agent=agent,
                        mode="invoke",
                        attempts=failures + 1,
                    )
                    return response
                except BadRequestError as e:
                    _raise_vllm_tooling_hint_if_applicable(e)
                    raise
                except Exception as e:
                    if not _is_retryable_openai_transport_error(e):
                        raise
                    failures += 1
                    if failures >= max_attempts:
                        raise
                    delay = _retry_backoff_delay(failures)
                    logger.warning(
                        "[%s] retryable error (%s); sleeping %.1fs (failure %d, max_attempts=%s)",
                        agent,
                        e,
                        delay,
                        failures,
                        max_label,
                    )
                    time.sleep(delay)
        finally:
            logger.info("[%s] LLM finished in %.2fs", agent, time.perf_counter() - t0)

    mode = "stream → stdout" if LLM_STREAM_STDOUT else "stream (silent)"
    logger.info(
        "[%s] LLM request starting (%s) | timeout=%s | max_attempts=%s",
        agent,
        mode,
        _timeout_label(),
        max_label,
    )
    if LLM_STREAM_STDOUT:
        print(f"\n--- LLM [{agent}] stream ─────────────────────────────────", flush=True)
    combined: AIMessageChunk | None = None
    failures = 0
    try:
        while True:
            try:
                logger.info("[%s] stream attempt %d/%s", agent, failures + 1, max_label)
                combined = None
                for chunk in llm.stream(messages):
                    combined = chunk if combined is None else combined + chunk
                    if LLM_STREAM_STDOUT:
                        txt = _chunk_content_as_text(chunk.content)
                        if txt:
                            print(txt, end="", flush=True)
                break
            except BadRequestError as e:
                _raise_vllm_tooling_hint_if_applicable(e)
                raise
            except Exception as e:
                if not _is_retryable_openai_transport_error(e):
                    raise
                failures += 1
                if failures >= max_attempts:
                    raise
                delay = _retry_backoff_delay(failures)
                logger.warning(
                    "[%s] retryable stream error (%s); sleeping %.1fs (failure %d, max_attempts=%s)",
                    agent,
                    e,
                    delay,
                    failures,
                    max_label,
                )
                time.sleep(delay)
    finally:
        elapsed = time.perf_counter() - t0
        if LLM_STREAM_STDOUT:
            print(
                f"\n--- LLM [{agent}] end ({elapsed:.2f}s) ─────────────────────\n",
                flush=True,
            )
        logger.info("[%s] LLM stream finished in %.2fs", agent, elapsed)

    if combined is None:
        response = AIMessage(content="", response_metadata={})
        _record_llm_token_usage(
            llm=llm,
            response=response,
            agent=agent,
            mode="stream",
            attempts=failures + 1,
        )
        return response
    response = message_chunk_to_message(combined)
    _record_llm_token_usage(
        llm=llm,
        response=response,
        agent=agent,
        mode="stream",
        attempts=failures + 1,
    )
    return response


def invoke_structured_llm(
    llm: ChatOpenAI,
    schema: dict[str, Any] | type,
    messages: Sequence[BaseMessage],
    *,
    agent: str = "llm_structured",
    method: str = "json_schema",
    strict: bool | None = True,
) -> dict[str, Any]:
    """
    Run a structured-output request and return parsed/raw payload details.
    """
    t0 = time.perf_counter()
    max_attempts, max_label = _llm_max_attempts()
    logger.info(
        "[%s] structured LLM request starting (method=%s, non-streaming) | timeout=%s | max_attempts=%s",
        agent,
        method,
        _timeout_label(),
        max_label,
    )
    failures = 0
    runnable = llm.with_structured_output(
        schema,
        method=method,
        include_raw=True,
        strict=strict,
    )
    try:
        while True:
            try:
                logger.info("[%s] structured attempt %d/%s", agent, failures + 1, max_label)
                result = runnable.invoke(messages)
                break
            except BadRequestError as e:
                _raise_vllm_tooling_hint_if_applicable(e)
                raise
            except Exception as e:
                if not _is_retryable_openai_transport_error(e):
                    raise
                failures += 1
                if failures >= max_attempts:
                    raise
                delay = _retry_backoff_delay(failures)
                logger.warning(
                    "[%s] retryable structured error (%s); sleeping %.1fs (failure %d, max_attempts=%s)",
                    agent,
                    e,
                    delay,
                    failures,
                    max_label,
                )
                time.sleep(delay)
    finally:
        logger.info("[%s] structured LLM finished in %.2fs", agent, time.perf_counter() - t0)

    if not isinstance(result, dict):
        parsed = result
        raw = None
        parsing_error = None
    else:
        parsed = result.get("parsed")
        raw = result.get("raw")
        parsing_error = result.get("parsing_error")

    _record_llm_token_usage(
        llm=llm,
        response=raw,
        agent=agent,
        mode="structured",
        attempts=failures + 1,
        method=method,
    )

    if hasattr(parsed, "model_dump"):
        parsed = parsed.model_dump()
    if hasattr(raw, "content"):
        raw_text = message_text(raw)
        if not raw_text:
            raw_text = aimessage_supplementary_trace_text(raw) if isinstance(raw, AIMessage) else ""
    elif parsed is not None:
        try:
            raw_text = json.dumps(parsed, ensure_ascii=False)
        except Exception:
            raw_text = str(parsed)
    else:
        raw_text = str(raw or "")

    return {
        "parsed": parsed,
        "raw": raw,
        "raw_text": raw_text,
        "parsing_error": parsing_error,
    }


@lru_cache(maxsize=64)
def _build_llm_cached(
    model: str,
    temperature: float,
    request_timeout: float | None,
    base_url: str,
    api_key: str,
    stream_include_usage: bool,
) -> ChatOpenAI:
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url
    if request_timeout is not None:
        kwargs["request_timeout"] = request_timeout
    if stream_include_usage:
        kwargs["stream_usage"] = True

    eff_base = base_url or None
    proxy = resolve_llm_openai_proxy(eff_base)
    if endpoint_url_is_local(eff_base):
        kwargs["http_client"] = DefaultHttpxClient(trust_env=False)
        kwargs["http_async_client"] = DefaultAsyncHttpxClient(trust_env=False)
    elif proxy:
        kwargs["openai_proxy"] = proxy
        logger.info(
            "[build_llm] remote endpoint → using proxy for LLM: %s",
            proxy[:64] + "…" if len(proxy) > 64 else proxy,
        )
    elif LLM_TRUST_ENV:
        pass
    else:
        kwargs["http_client"] = DefaultHttpxClient(trust_env=False)
        kwargs["http_async_client"] = DefaultAsyncHttpxClient(trust_env=False)

    return ChatOpenAI(**kwargs)


def build_llm(
    model: str,
    temperature: float,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ChatOpenAI:
    """Return a cached ChatOpenAI client for the given configuration."""
    eff_base = (OPENAI_BASE_URL or "") if base_url is None else (base_url or "")
    eff_key = OPENAI_API_KEY if api_key is None else api_key
    return _build_llm_cached(
        model,
        temperature,
        LLM_REQUEST_TIMEOUT,
        eff_base,
        eff_key,
        LLM_STREAM_INCLUDE_USAGE,
    )
