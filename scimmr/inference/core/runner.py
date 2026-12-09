"""Batch runner for direct and action-based QA model tests."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .media import resolve_reference_media_paths

from .compression import default_page_text_compressor
from .environment import QAOperationEnvironment
from .qa_loader import load_task_view
from .token_usage import (
    collect_token_usage,
    empty_token_usage_summary,
    extract_response_token_usage,
    merge_token_usage_summaries,
    record_token_usage,
    summarize_token_usage,
)
from .trajectory import append_trajectory_event, load_trajectory, trajectory_json_path


ProgressCallback = Callable[[str], None]


# Compatibility constant for old runs/tests. The research behavior now lives in
# RESEARCH_ORIENTED_SYSTEM_POLICY and is enabled for agentic runs by default.
RESEARCH_LINES_QUESTION_PREFIX = (
    "Use the provided figures/tables as the starting point for a research-oriented answer. "
    "Treat the question as an entry point rather than a hard boundary: answer it, but also notice what it reveals about the broader scientific issue, "
    "such as mechanisms, assumptions, anomalies, limitations, follow-up experiments, or open questions. "
    "Identify distinct external context lines that would help interpret the figures/tables, such as comparable methods, metrics, datasets, biological terms, experimental systems, mechanisms, "
    "or domain assumptions. "
    "When external research is useful, investigate these lines separately with focused searches, one handle or comparison point at a time. "
    "Do not combine many unrelated methods, metrics, genes, or experimental terms into one broad query. "
    "Avoid searching the current paper's unique method name when it would likely retrieve the original paper; instead search comparable methods, general mechanisms, metrics, datasets, or domain concepts visible in the figures/tables. "
    "Do not use the original paper or mirrors of it. "
    "After considering the figure/table evidence and any relevant external context you find, give your best judgment about what can be concluded, qualified, questioned, or further investigated."
)


RESEARCH_ORIENTED_SYSTEM_POLICY = """Research-oriented task policy:
Your task is to answer the user question using the provided figures/tables as the primary evidence source. Use extra exploration only when it is needed to resolve a key uncertainty that affects the answer.

Action selection strategy:
1. Choose the next action based on the biggest current uncertainty in answering the question.
2. Use crop_image when closer visual or table inspection is needed; avoid repeated crops of the same area unless the previous crop was unreadable or failed to resolve the uncertainty.
3. Use external research whenever a specific unresolved question could change the answer or materially affect confidence in the answer. Search one handle, mechanism, metric, dataset, comparison method, or domain term per query.
4. Do not combine many unrelated methods, metrics, genes, compounds, or experimental terms into one broad query.
5. Avoid searching the current paper's unique method name, article title, DOI, arXiv id, or other identifiers that would likely retrieve the original paper or mirrors.
6. Search results are triage only. Do not use search snippets as evidence in the final answer. If external information materially affects the answer, fetch at least one relevant source before relying on it. If no page is fetched, mention no external evidence was used.
7. After external reading, revisit the figure/table evidence only if doing so is necessary to verify, qualify, or revise the figure-grounded interpretation.
8. As soon as the current evidence is sufficient to answer the user question and no key unresolved uncertainty remains, stop exploring and form the final judgment.

Evidence discipline:
- Treat figure/table evidence as the main grounding source.
- Clearly separate direct figure/table observations, external context, and synthesized interpretation.
- Build intermediate conclusions explicitly from the observations and context before moving to the final conclusion.
- Do not overstate what attention maps, correlations, or qualitative examples prove.
- When evidence is suggestive rather than decisive, say so.
- If the figure/table evidence conflicts with external context, prioritize the figure/table for answering the specific question and use external context only as qualification.

Final answer:
- Explain the key figure/table observations first.
- Then explain any external context that materially changes or qualifies the interpretation.
- Then reason through the intermediate interpretations step by step, showing how each follows from the observations and context.
- Then give the synthesized conclusion.
- Include limitations, alternative explanations, or useful follow-up experiments when they are scientifically relevant."""


RESEARCH_DEPTH_BIAS = """Research-depth bias:
- Answer the user question as soon as the current evidence supports a stable conclusion.
- Explore further when the next action could resolve a key uncertainty that would change the answer or materially change confidence in it.
- If external context materially affects the answer, fetch at least one relevant source before relying on it.
- Do not continue exploring just to collect extra background knowledge or minor detail."""


PUBLIC_WORKING_MEMORY_REASONING_DESCRIPTION = (
    "Public working-memory note and action rationale. Carry forward any observation from previous turns "
    "that this action depends on and that may be needed later, especially visual facts from a fetched or "
    "cropped image because image pixels are shown only once. Include concrete labels, values, visual trends, "
    "table entries, fetched-page facts, or failed-action lessons when relevant. Then explain what uncertainty "
    "this action addresses and why this action is useful."
)


IMAGE_VISIBILITY_POLICY = """Image visibility:
- The Available images list is durable, but raw image pixels are ephemeral.
- fetch_image shows one listed image in the next model turn only.
- crop_image creates a new listed crop image and shows that crop in the next model turn only.
- If a later turn may need facts observed from an image, carry those facts forward in the next action's reasoning."""



INLINE_IMAGE_VISIBILITY_POLICY = """Image visibility:
- Images are attached directly in each model turn, alongside the Available images list.
- Original figure/table images are visible from the first turn.
- crop_image creates a new listed crop image; that crop is attached directly in later turns.
- Keep key visual facts in reasoning and, when available, image captions so later steps stay grounded."""


INLINE_WORKING_MEMORY_REASONING_DESCRIPTION = (
    "Public working-memory note and action rationale. Images are attached directly in the context, but "
    "carry forward concrete observations that this action depends on and that may be needed later. Include "
    "labels, values, visual trends, table entries, fetched-page facts, or failed-action lessons when relevant. "
    "Then explain what uncertainty this action addresses and why this action is useful."
)


CROP_ONLY_WORKING_MEMORY_REASONING_DESCRIPTION = (
    "Public working-memory note and action rationale. Images are attached directly in the context; "
    "carry forward concrete visual or table observations that this action depends on and that may be needed "
    "later. Include labels, values, visual trends, table entries, crop observations, or failed-action lessons "
    "when relevant. Then explain what uncertainty this action addresses and why this action is useful."
)


AGENTIC_MAX_TOKENS = 8192
CROP_ONLY_AGENT_TOOL_PROFILE = "crop-only"
FULL_AGENT_TOOL_PROFILE = "full"
DIRECT_EVIDENCE_MODE_NONE = "none"
DIRECT_EVIDENCE_MODE_HINT = "hint"
DIRECT_INPUT_MODE_VISION = "vision"
DIRECT_INPUT_MODE_CAPTION = "caption"


def _normalize_direct_evidence_mode(mode: str | None) -> str:
    value = str(mode or DIRECT_EVIDENCE_MODE_NONE).strip().lower() or DIRECT_EVIDENCE_MODE_NONE
    if value not in {DIRECT_EVIDENCE_MODE_NONE, DIRECT_EVIDENCE_MODE_HINT}:
        raise ValueError(f"unknown direct_evidence_mode: {mode}")
    return value


def _normalize_direct_input_mode(mode: str | None) -> str:
    value = str(mode or DIRECT_INPUT_MODE_VISION).strip().lower() or DIRECT_INPUT_MODE_VISION
    if value not in {DIRECT_INPUT_MODE_VISION, DIRECT_INPUT_MODE_CAPTION}:
        raise ValueError(f"unknown direct_input_mode: {mode}")
    return value


def _normalize_agent_tool_profile(profile: str | None) -> str:
    value = str(profile or FULL_AGENT_TOOL_PROFILE).strip() or FULL_AGENT_TOOL_PROFILE
    if value not in {FULL_AGENT_TOOL_PROFILE, CROP_ONLY_AGENT_TOOL_PROFILE}:
        raise ValueError(f"unknown agent_tool_profile: {profile}")
    return value


def _validate_agent_tool_profile_for_image_mode(agent_tool_profile: str, agent_image_mode: str) -> None:
    if agent_tool_profile == CROP_ONLY_AGENT_TOOL_PROFILE and agent_image_mode != "inline":
        raise ValueError("crop-only agent_tool_profile requires agent_image_mode='inline'")


def _visible_action_allowed_for_tool_profile(action_type: str, agent_tool_profile: str) -> bool:
    if agent_tool_profile != CROP_ONLY_AGENT_TOOL_PROFILE:
        return True
    return action_type in {"crop_image", "finish"}


class ProgressLogger:
    def __init__(self, *, enabled: bool = True):
        self.enabled = enabled

    def __call__(self, message: str) -> None:
        if not self.enabled:
            return
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[scimmr.inference {timestamp}] {message}", file=sys.stderr, flush=True)


class LLMResponseFormatError(ValueError):
    def __init__(self, message: str, *, raw_response: Any = None):
        super().__init__(message)
        self.raw_response = raw_response


def _consume_last_model_response_record(client: Any) -> dict[str, Any] | None:
    record = getattr(client, "last_model_response_record", None)
    if hasattr(client, "last_model_response_record"):
        client.last_model_response_record = None
    return record if isinstance(record, dict) else None


def _consume_model_response_payload(client: Any) -> dict[str, Any] | None:
    record = _consume_last_model_response_record(client)
    if not record:
        return None
    payload = dict(record)
    payload.pop("mode", None)
    return payload


def _coerce_nonnegative_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _extract_response_reasoning_trace(model_response: Any) -> dict[str, Any]:
    raw_response = model_response.get("raw_response") if isinstance(model_response, dict) else None
    message: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    if isinstance(raw_response, dict):
        choices = raw_response.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict) and isinstance(first_choice.get("message"), dict):
                message = first_choice["message"]
        if isinstance(raw_response.get("usage"), dict):
            usage = raw_response["usage"]

    readable_fields: dict[str, str] = {}
    for key in ("reasoning_content", "reasoning", "thinking", "thought"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            readable_fields[key] = value.strip()

    completion_details = usage.get("completion_tokens_details")
    reasoning_tokens = None
    if isinstance(completion_details, dict):
        reasoning_tokens = _coerce_nonnegative_int(completion_details.get("reasoning_tokens"))

    return {
        "readable_fields": readable_fields,
        "reasoning_tokens": reasoning_tokens,
        "has_readable_reasoning": bool(readable_fields),
    }


def _image_part(path: Path) -> dict[str, Any]:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _node_attributes(node: dict[str, Any]) -> dict[str, Any]:
    attrs = node.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _reference_paper_label(node: dict[str, Any]) -> str:
    attrs = _node_attributes(node)
    for key in ("citation", "paper_label", "citation_hint"):
        value = str(attrs.get(key) or node.get(key) or "").strip()
        if value:
            return value
    caption = str(node.get("caption_text") or attrs.get("caption_text") or "").strip()
    if caption.lower().startswith(("figure", "fig.", "table")):
        return caption.splitlines()[0].strip()
    return ""


def _ordered_reference_ids(task: Any) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for ref_id in getattr(task, "selected_reference_ids", []) or []:
        value = str(ref_id or "").strip()
        if value and value in task.reference_nodes and value not in seen:
            ordered.append(value)
            seen.add(value)
    for ref_id in task.reference_nodes:
        value = str(ref_id or "").strip()
        if value and value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered


def _reference_alias_rows(task: Any) -> list[dict[str, str]]:
    figure_index = 0
    table_index = 0
    rows: list[dict[str, str]] = []
    for ref_id in _ordered_reference_ids(task):
        node = task.reference_nodes.get(ref_id) or {}
        ref_type = str(node.get("type") or "").strip().lower()
        if ref_type == "figure_ref":
            figure_index += 1
            task_label = f"Figure {figure_index}"
        elif ref_type == "table_ref":
            table_index += 1
            task_label = f"Table {table_index}"
        else:
            task_label = "Reference"
        paper_label = _reference_paper_label(node)
        rows.append(
            {
                "ref_id": ref_id,
                "task_label": task_label,
                "paper_label": paper_label or task_label,
                "reference_type": ref_type,
            }
        )
    return rows


def _reference_type_for_action(ref_type: str) -> str:
    value = str(ref_type or "").strip().lower()
    if value == "figure_ref":
        return "image"
    if value == "table_ref":
        return "table"
    return "reference"


def _task_reference_rows(task: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for alias in _reference_alias_rows(task):
        rows.append(
            {
                "reference_type": _reference_type_for_action(alias["reference_type"]),
                "reference_number": int(str(alias["task_label"]).split()[-1]),
            }
        )
    return rows


def _visible_reference_labels(task: Any) -> list[str]:
    return [alias["task_label"] for alias in _reference_alias_rows(task)]


def _direct_evidence_hint_rows(task: Any) -> list[dict[str, Any]]:
    alias_by_ref_id = {alias["ref_id"]: alias for alias in _reference_alias_rows(task)}
    rows: list[dict[str, Any]] = []
    for index, step in enumerate(getattr(task, "evidence_steps", []) or [], start=1):
        statement = str(getattr(step, "derived_statement", "") or "").strip()
        if not statement:
            continue
        labels: list[str] = []
        for ref_id in getattr(step, "source_reference_ids", []) or []:
            alias = alias_by_ref_id.get(str(ref_id or "").strip())
            label = str((alias or {}).get("task_label") or "").strip()
            if label and label not in labels:
                labels.append(label)
        try:
            step_id = int(getattr(step, "step_id"))
        except (TypeError, ValueError):
            step_id = index
        rows.append(
            {
                "step_id": step_id,
                "derived_statement": statement,
                "source_reference_labels": labels,
            }
        )
    return rows


def _direct_evidence_hint_text(task: Any) -> str:
    rows = _direct_evidence_hint_rows(task)
    if not rows:
        return ""
    lines = ["Evidence hints:"]
    for row in rows:
        labels = row.get("source_reference_labels") if isinstance(row.get("source_reference_labels"), list) else []
        label_text = f" ({', '.join(str(label) for label in labels)})" if labels else ""
        lines.append(f"- Evidence {row['step_id']}{label_text}: {row['derived_statement']}")
    lines.append("")
    lines.append(
        "Use the evidence hints to focus on relevant visual evidence, but verify them against the provided "
        "figures/tables before answering."
    )
    return "\n".join(lines)


def _reference_caption_rows(task: Any) -> list[dict[str, str]]:
    aliases = {row["ref_id"]: row for row in _reference_alias_rows(task)}
    rows: list[dict[str, str]] = []
    for ref_id in _ordered_reference_ids(task):
        node = task.reference_nodes.get(ref_id) or {}
        attrs = _node_attributes(node)
        caption_text = str(node.get("caption_text") or attrs.get("caption_text") or "").strip()
        alias = aliases.get(ref_id) or {}
        task_label = str(alias.get("task_label") or "Reference").strip()
        if not caption_text:
            raise ValueError(f"missing caption_text for {task_label} ({ref_id})")
        rows.append(
            {
                "ref_id": ref_id,
                "task_label": task_label,
                "paper_label": str(alias.get("paper_label") or task_label).strip(),
                "caption_text": caption_text,
            }
        )
    return rows


def _visible_action_to_internal(
    action: dict[str, Any],
    task: Any,
    *,
    image_inventory: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    action_type = str(action.get("action_type") or "").strip()
    if action_type == "finish":
        return {"action_type": "submit_final_answer", "text": str(action.get("text") or "").strip()}
    if action_type != "crop_image":
        return action
    if str(action.get("ref_id") or "").strip():
        raise ValueError("crop_image target is invalid for the model-facing schema")
    image_name = str(action.get("image_name") or "").strip()
    if not image_name:
        raise ValueError("crop_image.image_name is required")
    inventory = image_inventory if image_inventory is not None else _initial_image_inventory(task)
    item = _inventory_by_name(inventory).get(image_name)
    if item is None or item.get("kind") != "original":
        raise ValueError(f"unknown crop source image: {image_name}")
    converted = dict(action)
    converted["ref_id"] = str(item.get("ref_id") or "")
    converted.pop("image_name", None)
    if not converted["ref_id"]:
        raise ValueError(f"crop source image is missing backing reference: {image_name}")
    return converted


def _visible_action_error(action: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "action": action,
        "observation": {
            "ok": False,
            "action_type": action.get("action_type", ""),
            "message": "invalid visible action",
            "data": {},
            "error_code": "invalid_visible_action",
            "error_message": str(exc),
        },
    }


def _runner_fetch_image_result(
    action: dict[str, Any],
    image_inventory: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
    image_name = str(action.get("image_name") or "").strip()
    if not image_name:
        observation = {
            "ok": False,
            "action_type": "fetch_image",
            "message": "invalid image request",
            "data": {},
            "error_code": "invalid_image_name",
            "error_message": "fetch_image.image_name is required",
        }
        return observation, []
    item = _inventory_by_name(image_inventory).get(image_name)
    if item is None:
        observation = {
            "ok": False,
            "action_type": "fetch_image",
            "message": "unknown image",
            "data": {"image_name": image_name},
            "error_code": "unknown_image",
            "error_message": f"unknown image: {image_name}",
        }
        return observation, []
    path = item.get("path")
    if not isinstance(path, Path) or not path.is_file():
        observation = {
            "ok": False,
            "action_type": "fetch_image",
            "message": "image file missing",
            "data": {"image_name": image_name},
            "error_code": "missing_image_file",
            "error_message": f"image file is not available for {image_name}",
        }
        return observation, []
    observation = {
        "ok": True,
        "action_type": "fetch_image",
        "message": "image will be shown in the next model turn only",
        "data": {"image_name": image_name},
        "error_code": None,
        "error_message": None,
    }
    return observation, [(image_name, path)]


def _apply_image_caption_update(
    image_inventory: list[dict[str, Any]],
    *,
    image_name: str,
    caption: str,
) -> bool:
    name = str(image_name or "").strip()
    text = str(caption or "").strip()
    if not name or not text:
        return False
    item = _inventory_by_name(image_inventory).get(name)
    if item is None:
        return False
    item["caption"] = text
    return True


def _runner_update_image_caption_result(
    action: dict[str, Any],
    image_inventory: list[dict[str, Any]],
) -> dict[str, Any]:
    image_name = str(action.get("image_name") or "").strip()
    caption = str(action.get("caption") or "").strip()
    if not image_name:
        return {
            "ok": False,
            "action_type": "update_image_caption",
            "message": "invalid caption update",
            "data": {},
            "error_code": "invalid_image_name",
            "error_message": "update_image_caption.image_name is required",
        }
    if not caption:
        return {
            "ok": False,
            "action_type": "update_image_caption",
            "message": "invalid caption update",
            "data": {"image_name": image_name},
            "error_code": "invalid_caption",
            "error_message": "update_image_caption.caption is required",
        }
    if not _apply_image_caption_update(image_inventory, image_name=image_name, caption=caption):
        return {
            "ok": False,
            "action_type": "update_image_caption",
            "message": "unknown image",
            "data": {"image_name": image_name},
            "error_code": "unknown_image",
            "error_message": f"unknown image: {image_name}",
        }
    return {
        "ok": True,
        "action_type": "update_image_caption",
        "message": "image caption updated",
        "data": {"image_name": image_name, "caption": caption},
        "error_code": None,
        "error_message": None,
    }


def _observation_for_model(row: dict[str, Any], task: Any) -> dict[str, Any]:
    if not isinstance(row, dict):
        return row
    if row.get("ok") is False and "error" in row:
        return row
    action = row.get("action")
    observation = row.get("observation")
    if not isinstance(action, dict) or not isinstance(observation, dict):
        return row
    visible = {"action": action, "observation": dict(observation)}
    data = observation.get("data")
    if isinstance(data, dict):
        visible_data = dict(data)
        visible_data.pop("ref_id", None)
        visible_data.pop("source_image_path", None)
        visible_data.pop("cropped_image_path", None)
        visible["observation"]["data"] = visible_data
    return visible


def _formatting_corrections_for_error_text(error_text: str) -> list[str]:
    normalized = str(error_text or "").lower()
    corrections: list[str] = []
    if "empty arguments" in normalized:
        corrections.append("Populate every required tool argument; do not return empty strings, null, or {} as tool arguments.")
    if "invalid json" in normalized or "jsondecodeerror" in normalized:
        corrections.append("Return exactly one valid JSON action with no prose or markdown fences.")
    if "json object" in normalized:
        corrections.append("Tool arguments must be a JSON object with named fields, not a bare string or array.")
    if "neither tool_calls nor content" in normalized or "neither tool_use nor text" in normalized:
        corrections.append("Return exactly one action payload; do not leave the tool call or text action empty.")
    if "final_answer_text" in normalized:
        corrections.append("When finishing in react-json mode, use `decision: \"finish\"` with a non-empty `final_answer_text` string.")
    return corrections


def _formatting_corrections_for_observation(row: dict[str, Any]) -> list[str]:
    observation = row.get("observation")
    if not isinstance(observation, dict) or observation.get("ok") is not False:
        return []
    corrections = _formatting_corrections_for_error_text(str(observation.get("error_message") or ""))
    error_code = str(observation.get("error_code") or "").strip().lower()
    error_message = str(observation.get("error_message") or "").strip()
    action = row.get("action")
    action_type = str(action.get("action_type") or "").strip() if isinstance(action, dict) else ""
    normalized = f"{error_code} {error_message}".lower()
    if "text is required" in normalized or action_type == "finish" and not error_message:
        corrections.append("If you are done, call `finish` with a non-empty `text` string and a `reasoning` that explains why the evidence is sufficient.")
    if "unknown visible reference" in normalized or "reference_number" in normalized:
        corrections.append("For `crop_image`, provide a valid image_name and bbox.")
    if "bbox" in normalized:
        corrections.append("For `crop_image`, `bbox` must contain four normalized numbers between 0 and 1.")
    if error_code == "invalid_action" and error_message and not corrections:
        corrections.append(f"The previous action was rejected: {error_message}. Fix that field and return one valid action.")
    if error_code == "invalid_visible_action" and error_message and not corrections:
        corrections.append(f"The previous visible action was rejected: {error_message}. Use the visible action schema exactly.")
    return corrections


def _formatting_correction_lines(model_observations: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for row in reversed(model_observations[-6:]):
        corrections: list[str] = []
        if isinstance(row, dict) and row.get("ok") is False and "error" in row:
            corrections = _formatting_corrections_for_error_text(str(row.get("error") or ""))
        elif isinstance(row, dict):
            corrections = _formatting_corrections_for_observation(row)
        for line in corrections:
            if line not in seen:
                seen.add(line)
                lines.append(line)
        if len(lines) >= 3:
            break
    lines.reverse()
    return lines


def _task_context(task: Any) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "candidate_id": task.candidate_id,
        "article_id": task.article_id,
        "question": _effective_question_text(task),
        "references": _task_reference_rows(task),
        "reference_labels": _visible_reference_labels(task),
    }


def _effective_question_text(task: Any, *, question_prefix: str = "") -> str:
    prefix = str(question_prefix or getattr(task, "question_prefix", "") or "").strip()
    question = str(getattr(task, "question", "") or "")
    if prefix:
        return f"{prefix}\n\n{question}"
    return question


def _build_user_text(
    task: Any,
    *,
    question_prefix: str = "",
    extra_text: str = "",
    direct_input_mode: str = DIRECT_INPUT_MODE_VISION,
) -> str:
    question = _effective_question_text(task, question_prefix=question_prefix)
    input_mode = _normalize_direct_input_mode(direct_input_mode)
    if input_mode == DIRECT_INPUT_MODE_CAPTION:
        text = (
            "Answer the question using only the source-paper figure/table captions provided below.\n"
            "No figure or table pixels are provided. The captions are text from the source paper, not "
            "model-generated image descriptions and not direct access to the visual content. Captions may "
            "omit details that are visible only in the figures/tables. Do not claim to have inspected the images.\n\n"
            f"Question:\n{question}\n\n"
            "Source-paper captions:"
        )
    else:
        text = "Answer the question using the provided figures/tables.\n\n" f"Question:\n{question}"
    if extra_text:
        text += "\n\n" + extra_text
    return text


def _reference_media_entries(task: Any) -> list[tuple[str, Path]]:
    alias_by_ref_id = {row["ref_id"]: row for row in _reference_alias_rows(task)}
    entries: list[tuple[str, Path]] = []
    for ref_id in _ordered_reference_ids(task):
        node = task.reference_nodes.get(ref_id) or {}
        media_paths = resolve_reference_media_paths(node, base_dir=Path(task.base_dir))
        source_path = next((path for path in media_paths if path.is_file()), None)
        if source_path is not None:
            alias = alias_by_ref_id.get(ref_id)
            label = str((alias or {}).get("task_label") or "Reference").strip()
            entries.append((label, source_path))
    return entries


def _public_name_for_alias(alias: dict[str, str]) -> str:
    action_type = _reference_type_for_action(alias["reference_type"])
    if action_type not in {"image", "table"}:
        label = str(alias.get("task_label") or "reference").strip().lower().replace(" ", "_")
        return label or "reference"
    number = int(str(alias["task_label"]).split()[-1])
    if action_type == "image":
        return f"figure{number}"
    return f"table{number}"


def _initial_image_inventory(task: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for alias in _reference_alias_rows(task):
        node = task.reference_nodes.get(alias["ref_id"]) or {}
        media_paths = resolve_reference_media_paths(node, base_dir=Path(task.base_dir))
        source_path = next((path for path in media_paths if path.is_file()), None)
        if source_path is None:
            continue
        action_type = _reference_type_for_action(alias["reference_type"])
        if action_type not in {"image", "table"}:
            reference_number = 0
        else:
            reference_number = int(str(alias["task_label"]).split()[-1])
        rows.append(
            {
                "image_name": _public_name_for_alias(alias),
                "kind": "original",
                "reference_type": action_type,
                "reference_number": reference_number,
                "task_label": alias["task_label"],
                "paper_label": alias["paper_label"],
                "ref_id": alias["ref_id"],
                "path": source_path,
                "parent_image_name": "",
                "bbox": None,
            }
        )
    return rows


def _available_images_text(inventory: list[dict[str, Any]]) -> str:
    lines = ["Available images:"]
    if not inventory:
        lines.append("- none")
        return "\n".join(lines)
    for item in inventory:
        name = str(item.get("image_name") or "")
        kind = str(item.get("kind") or "")
        caption = str(item.get("caption") or "").strip()
        if kind == "crop":
            parent = str(item.get("parent_image_name") or "")
            bbox = item.get("bbox")
            line = f"- {name}: crop from {parent}, bbox={bbox}"
        else:
            label = str(item.get("task_label") or name)
            line = f"- {name}: original {label}"
        if caption:
            line += f"; caption: {caption}"
        lines.append(line)
    return "\n".join(lines)


def _inventory_by_name(inventory: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("image_name") or ""): item
        for item in inventory
        if str(item.get("image_name") or "")
    }


def _add_crop_to_inventory(
    image_inventory: list[dict[str, Any]],
    *,
    source_image_name: str,
    crop_path: Path,
    bbox: list[Any],
) -> dict[str, Any]:
    source_root = source_image_name.split("_crop", 1)[0]
    existing = [
        item
        for item in image_inventory
        if str(item.get("image_name") or "").startswith(f"{source_root}_crop")
    ]
    crop_name = f"{source_root}_crop{len(existing) + 1}"
    item = {
        "image_name": crop_name,
        "kind": "crop",
        "reference_type": "",
        "reference_number": 0,
        "task_label": crop_name,
        "paper_label": crop_name,
        "ref_id": "",
        "path": crop_path,
        "parent_image_name": source_image_name,
        "bbox": bbox,
    }
    image_inventory.append(item)
    return item


def _agentic_context_image_entries(
    image_inventory: list[dict[str, Any]],
    *,
    agent_image_mode: str,
    one_turn_image_entries: list[tuple[str, Path]] | None = None,
) -> list[tuple[str, Path]]:
    if agent_image_mode == "inline":
        entries: list[tuple[str, Path]] = []
        seen: set[str] = set()
        for item in image_inventory:
            image_name = str(item.get("image_name") or "").strip()
            path = item.get("path")
            if not image_name or image_name in seen or not isinstance(path, Path):
                continue
            entries.append((image_name, path))
            seen.add(image_name)
        return entries
    return list(one_turn_image_entries or [])


def _user_content(
    task: Any,
    *,
    question_prefix: str = "",
    extra_text: str = "",
    extra_image_paths: list[Path] | None = None,
    direct_input_mode: str = DIRECT_INPUT_MODE_VISION,
) -> list[dict[str, Any]]:
    input_mode = _normalize_direct_input_mode(direct_input_mode)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": _build_user_text(
                task,
                question_prefix=question_prefix,
                extra_text=extra_text,
                direct_input_mode=input_mode,
            ),
        }
    ]
    if input_mode == DIRECT_INPUT_MODE_CAPTION:
        for row in _reference_caption_rows(task):
            content.append(
                {
                    "type": "text",
                    "text": f"{row['task_label']} caption from the source paper:\n{row['caption_text']}",
                }
            )
        return content
    for label, source_path in _reference_media_entries(task):
        content.append({"type": "text", "text": f"{label}:"})
        content.append(_image_part(source_path))
    for image_path in extra_image_paths or []:
        if image_path.is_file():
            content.append(_image_part(image_path))
    return content


def _user_prompt_log_content(
    task: Any,
    *,
    question_prefix: str = "",
    extra_text: str = "",
    extra_image_paths: list[Path] | None = None,
    direct_input_mode: str = DIRECT_INPUT_MODE_VISION,
) -> list[dict[str, Any]]:
    input_mode = _normalize_direct_input_mode(direct_input_mode)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": _build_user_text(
                task,
                question_prefix=question_prefix,
                extra_text=extra_text,
                direct_input_mode=input_mode,
            ),
        }
    ]
    if input_mode == DIRECT_INPUT_MODE_CAPTION:
        for row in _reference_caption_rows(task):
            content.append(
                {
                    "type": "text",
                    "text": f"{row['task_label']} caption from the source paper:\n{row['caption_text']}",
                }
            )
        return content
    for label, source_path in _reference_media_entries(task):
        content.append({"type": "text", "text": f"{label}:"})
        content.append({"type": "image_path", "path": str(source_path)})
    for image_path in extra_image_paths or []:
        if image_path.is_file():
            content.append({"type": "image_path", "path": str(image_path)})
    return content


def _agentic_user_content(
    task: Any,
    *,
    image_inventory: list[dict[str, Any]],
    agent_image_mode: str = "tool",
    question_prefix: str = "",
    extra_text: str = "",
    one_turn_image_entries: list[tuple[str, Path]] | None = None,
) -> list[dict[str, Any]]:
    inventory_text = _available_images_text(image_inventory)
    combined_extra = inventory_text
    if extra_text:
        combined_extra += "\n\n" + extra_text
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": _build_user_text(
                task,
                question_prefix=question_prefix,
                extra_text=combined_extra,
            ),
        }
    ]
    image_entries = _agentic_context_image_entries(
        image_inventory,
        agent_image_mode=agent_image_mode,
        one_turn_image_entries=one_turn_image_entries,
    )
    for image_name, image_path in image_entries:
        if image_path.is_file():
            content.append({"type": "text", "text": f"{image_name}:"})
            content.append(_image_part(image_path))
    return content


def _agentic_user_prompt_log_content(
    task: Any,
    *,
    image_inventory: list[dict[str, Any]],
    agent_image_mode: str = "tool",
    question_prefix: str = "",
    extra_text: str = "",
    one_turn_image_entries: list[tuple[str, Path]] | None = None,
) -> list[dict[str, Any]]:
    inventory_text = _available_images_text(image_inventory)
    combined_extra = inventory_text
    if extra_text:
        combined_extra += "\n\n" + extra_text
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": _build_user_text(
                task,
                question_prefix=question_prefix,
                extra_text=combined_extra,
            ),
        }
    ]
    image_entries = _agentic_context_image_entries(
        image_inventory,
        agent_image_mode=agent_image_mode,
        one_turn_image_entries=one_turn_image_entries,
    )
    for image_name, image_path in image_entries:
        if image_path.is_file():
            content.append({"type": "text", "text": f"{image_name}:"})
            content.append({"type": "image_path", "path": str(image_path)})
    return content


class OpenAICompatibleClient:
    def __init__(self, *, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.last_model_response_record: dict[str, Any] | None = None

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = str(self.api_key or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
            if token != "EMPTY":
                headers["x-api-key"] = token
        return headers

    def _chat_completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        base_url = self.base_url
        if base_url.endswith("/messages"):
            base_url = base_url.rsplit("/", 1)[0]
        return f"{base_url}/chat/completions"

    def chat(self, messages: list[dict[str, Any]], *, max_tokens: int | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        response = self._post_chat(payload)
        data = response.json()
        self.last_model_response_record = {"mode": "chat", "raw_response": data}
        record_token_usage(
            raw_usage=extract_response_token_usage(data),
            agent="scimmr.inference.direct_or_text_fallback",
            model=self.model,
            mode="chat",
            extra={},
        )
        choices = data.get("choices")
        if not choices:
            # 部分网关/模型（如 MiniMax 内容审查）会在 HTTP 200 下返回 choices=null，
            # 并在 base_resp 或 error 字段说明原因。给出明确错误而非 NoneType 下标异常。
            detail = ""
            base_resp = data.get("base_resp")
            if isinstance(base_resp, dict):
                detail = str(base_resp.get("status_msg") or base_resp.get("status_code") or "")
            err = data.get("error")
            if not detail and isinstance(err, dict):
                detail = str(err.get("message") or "")
            raise RuntimeError(f"model returned no choices (likely content moderation): {detail or data}")
        return str(choices[0]["message"]["content"])

    def chat_action(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "required",
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        tool_choice_used = "required"
        try:
            response = self._post_chat(payload)
        except httpx.HTTPStatusError as exc:
            if not _should_retry_with_auto_tool_choice(exc):
                raise
            payload = {**payload, "tool_choice": "auto"}
            tool_choice_used = "auto"
            response = self._post_chat(payload)
        data = response.json()
        self.last_model_response_record = {
            "mode": "chat_action",
            "tool_choice": tool_choice_used,
            "raw_response": data,
        }
        record_token_usage(
            raw_usage=extract_response_token_usage(data),
            agent="scimmr.inference.agent_tool_choice",
            model=self.model,
            mode="chat_action",
            extra={"tool_count": len(tools), "tool_choice": tool_choice_used},
        )
        message = data["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            call = tool_calls[0]
            function = call.get("function") or {}
            name = str(function.get("name") or "").strip()
            raw_arguments = function.get("arguments")
            if raw_arguments is None or (isinstance(raw_arguments, str) and not raw_arguments.strip()):
                raise LLMResponseFormatError(
                    f"tool call {name or '<unknown>'} returned empty arguments",
                    raw_response=data,
                )
            try:
                arguments = json.loads(str(raw_arguments))
            except json.JSONDecodeError as exc:
                raise LLMResponseFormatError(
                    f"tool call {name or '<unknown>'} returned invalid JSON arguments",
                    raw_response=data,
                ) from exc
            if not isinstance(arguments, dict):
                raise LLMResponseFormatError("tool call arguments must be a JSON object", raw_response=data)
            if not arguments:
                raise LLMResponseFormatError(
                    f"tool call {name or '<unknown>'} returned empty arguments object",
                    raw_response=data,
                )
            arguments["action_type"] = name
            return arguments
        content = str(message.get("content") or "")
        if content:
            return _extract_action(content)
        raise LLMResponseFormatError("model returned neither tool_calls nor content", raw_response=data)

    _RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
    _MAX_RETRIES: int = 3
    _RETRY_BASE_DELAY: float = 2.0
    _RATE_LIMIT_BASE_DELAY: float = 20.0  # 429 通常按分钟限流，退避从 20s 起

    def _post_chat(self, payload: dict[str, Any]) -> httpx.Response:
        # Qwen3 系列对话型号（如 qwen3.6/3.7-plus）默认 thinking 模式，thinking 下
        # 不支持 tool_choice=required，会强制回退 auto 且每轮多一次失败请求。
        # 关闭 thinking 后 required 直接可用，轨迹更顺。enable_thinking 是 DashScope
        # 原生顶层参数，非 thinking 模型会忽略它，故对 qwen3 对话系列统一注入是安全的。
        model = str(payload.get("model") or self.model or "").lower()
        if model.startswith("qwen3.") and "vl" not in model:
            payload.setdefault("enable_thinking", False)
        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES + 1):
            try:
                response = httpx.post(
                    self._chat_completions_url(),
                    headers=self._auth_headers(),
                    json=payload,
                    timeout=300.0,
                )
                response.raise_for_status()
                return response
            except (httpx.HTTPStatusError, httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ConnectError) as exc:
                last_exc = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status not in self._RETRYABLE_STATUSES:
                    raise
                if attempt >= self._MAX_RETRIES:
                    raise
                # 429 限流按分钟计算，用更长的退避；其他错误用短退避指数增长。
                if status == 429:
                    retry_after = self._retry_after_seconds(getattr(exc, "response", None))
                    delay = retry_after if retry_after is not None else self._RATE_LIMIT_BASE_DELAY * (2 ** attempt)
                else:
                    delay = self._RETRY_BASE_DELAY * (2 ** attempt)
                import time
                time.sleep(delay)
        raise last_exc  # type: ignore[misc]

    @staticmethod
    def _retry_after_seconds(response: httpx.Response | None) -> float | None:
        if response is None:
            return None
        header = response.headers.get("Retry-After") or response.headers.get("retry-after")
        if not header:
            return None
        try:
            return float(header)
        except (TypeError, ValueError):
            return None


def _should_retry_with_auto_tool_choice(exc: httpx.HTTPStatusError) -> bool:
    response = exc.response
    if response is None or response.status_code < 400 or response.status_code >= 500:
        return False
    text = ""
    try:
        payload = response.json()
    except json.JSONDecodeError:
        text = response.text
    else:
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                text = str(error.get("message") or "")
            else:
                text = str(payload.get("message") or "")
    normalized = text.lower()
    if "tool_choice" not in normalized or "required" not in normalized:
        return False
    return "thinking" in normalized or "incompatible" in normalized


def _extract_action(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return json.loads(stripped)


def _extract_react_step(text: str) -> dict[str, Any]:
    payload = _extract_action(text)
    if not isinstance(payload, dict):
        raise ValueError("react-json output must be a JSON object")
    reasoning = str(payload.get("reasoning") or payload.get("brief_reasoning") or "").strip()
    decision = str(payload.get("decision") or "").strip().lower()
    if not decision:
        if isinstance(payload.get("action"), dict):
            decision = "act"
        elif str(payload.get("final_answer_text") or payload.get("text") or "").strip():
            decision = "finish"
    if decision == "finish":
        final_answer_text = str(payload.get("final_answer_text") or payload.get("text") or "").strip()
        if not final_answer_text:
            raise ValueError("react-json finish output must include non-empty final_answer_text")
        return {
            "reasoning": reasoning,
            "decision": "finish",
            "final_answer_text": final_answer_text,
        }
    if decision == "act":
        action = payload.get("action")
        if not isinstance(action, dict):
            raise ValueError("react-json act output must contain an action object")
        if str(action.get("action_type") or "").strip() == "submit_final_answer":
            final_answer_text = str(action.get("text") or "").strip()
            if not final_answer_text:
                raise ValueError("react-json finish output must include non-empty final_answer_text")
            return {
                "reasoning": reasoning,
                "decision": "finish",
                "final_answer_text": final_answer_text,
            }
        return {
            "reasoning": reasoning,
            "decision": "act",
            "action": action,
        }
    raise ValueError('react-json output decision must be "act" or "finish"')


def _react_step_to_action(react_step: dict[str, Any]) -> dict[str, Any]:
    if react_step.get("decision") == "finish":
        return {
            "action_type": "finish",
            "text": str(react_step.get("final_answer_text") or "").strip(),
        }
    action = react_step.get("action")
    if not isinstance(action, dict):
        raise ValueError("react-json act output must contain an action object")
    return action


def _final_answer_expectation() -> str:
    return (
        "The final answer should explain the key figure/table observations first, then any external context "
        "that materially changes or qualifies the interpretation, then reason through intermediate interpretations "
        "step by step before giving the synthesized conclusion. "
        "When relevant, also include what new knowledge the exploration uncovered beyond the literal question, "
        "plus uncertainties, alternative explanations, worthwhile follow-up questions, possible experimental concerns, "
        "or future research directions suggested by the figure/table."
    )


def _crop_only_final_answer_expectation() -> str:
    return (
        "The final answer should explain the key figure/table observations and crop observations first, "
        "then reason through the visual evidence before giving the synthesized conclusion. "
        "When relevant, include uncertainty, alternative visual interpretations, or experimental concerns "
        "suggested by the provided figure/table."
    )


def _search_behavior_text() -> str:
    return (
        "Search returns only a list of result titles, URLs, and snippets. "
        "It does not fetch page text."
    )


def _fetch_page_policy_text() -> str:
    return (
        "Fetch_page reads a specific URL from search results or another relevant resource page. "
        "State what information you want from the page so the system can compress the page around that goal. "
        "The fetched text will be capped and compressed by the system before being passed onward."
    )


def _search_tool_description() -> str:
    return (
        "Search the web and return result titles, URLs, and snippets when external paper, method, benchmark, "
        "terminology, or comparison context could resolve an answer-relevant uncertainty. Include `reasoning` "
        "to explain what uncertainty this search should reduce and why it matters."
    )


def _fetch_page_tool_description() -> str:
    return (
        "Fetch the text of a specific URL from search results or another relevant source; include "
        "`reasoning` to say what information to look for so the system can cap and compress the fetched text "
        "around that goal."
    )


def _build_crop_only_agent_system_prompt(*, agent_mode: str) -> str:
    if agent_mode == "react-json":
        template = """You are a crop-only scientific figure/table QA agent.

You must answer using the provided figure/table pixels and crop operations only.
On every turn, output exactly one JSON object with a `reasoning` field. Do not call function tools.

__IMAGE_VISIBILITY_POLICY__

Available environment actions:

1. crop_image
Crop a specific region of a provided figure/table.
Use it only when closer inspection of labels, values, legends, axes, panels, or table cells could affect the answer.
Crop only original figure/table images, not crop outputs such as figure1_crop1.
The bbox must be normalized [x1, y1, x2, y2] with values in [0, 1].
Coordinates use the source image's top-left origin: (0, 0) is the top-left, x increases to the right, and y increases downward.
Schema:
{"action_type":"crop_image","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}

Finish decision:
Use decision "finish" only when the current visual evidence and crop observations are sufficient to answer the question, and additional crops are unlikely to change the core conclusion or add an important qualification.
__FINAL_EXPECTATION__
Do not mention hidden gold answers or internal task fields.
Do not wrap the final answer as an action; put the answer text in final_answer_text.

Decision policy:
- Images are attached directly in every turn; inspect the attached figure/table pixels before choosing an action.
- Use crop_image when closer visual/table inspection is needed.
- Use only the attached figure/table pixels, crop observations, and the user question.
- Avoid repeated crops of the same area unless the previous crop was unreadable.
- Continue cropping only if the next crop could change the core conclusion or add an important qualification.
- Finish once the remaining uncertainty would only add minor detail or confidence.

Output JSON schemas:
{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"crop_image","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}}
{"reasoning":"reasoning process...","decision":"finish","final_answer_text":"final answer..."}"""
    else:
        template = """You are a crop-only scientific figure/table QA agent.

You must answer using the provided figure/table pixels and crop operations only.
On every turn, call exactly one available tool. Every tool call must include `reasoning` explaining your thinking.

__IMAGE_VISIBILITY_POLICY__

Available actions:

1. crop_image
Crop a specific region of a provided figure/table.
Use it only when closer inspection of labels, values, legends, axes, panels, or table cells could affect the answer.
Crop only original figure/table images, not crop outputs such as figure1_crop1.
The bbox must be normalized [x1, y1, x2, y2] with values in [0, 1].
Coordinates use the source image's top-left origin: (0, 0) is the top-left, x increases to the right, and y increases downward.
Do not use crop_image for references that are not listed in the task.
Schema:
{"action_type":"crop_image","reasoning":"inspect the answer-relevant legend and axis labels more closely","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}

2. finish
Use this when the current visual evidence and crop observations are sufficient to answer the user question, and additional crops are unlikely to change the core conclusion or add an important qualification.
__FINAL_EXPECTATION__
Do not mention hidden gold answers or internal task fields.
Schema:
{"action_type":"finish","reasoning":"explain why the available visual evidence is sufficient to answer","text":"final answer..."}

Decision policy:
- Images are attached directly in every turn; inspect the attached figure/table pixels before choosing an action.
- Use crop_image when closer visual/table inspection is needed.
- Use only the attached figure/table pixels, crop observations, and the user question.
- Avoid repeated crops of the same area unless the previous crop was unreadable.
- Continue cropping only if the next crop could change the core conclusion or add an important qualification.
- Finish once the remaining uncertainty would only add minor detail or confidence.

Output format:
Call exactly one tool matching one of the schemas above."""
    return (
        template.replace("__FINAL_EXPECTATION__", _crop_only_final_answer_expectation())
        .replace("__IMAGE_VISIBILITY_POLICY__", INLINE_IMAGE_VISIBILITY_POLICY)
    )


def _build_agent_system_prompt(
    *,
    agent_mode: str,
    research_lines_enabled: bool,
    agent_image_mode: str = "tool",
    enable_caption_tool: bool = False,
    agent_tool_profile: str = FULL_AGENT_TOOL_PROFILE,
) -> str:
    agent_tool_profile = _normalize_agent_tool_profile(agent_tool_profile)
    research_bias = "\n" + RESEARCH_DEPTH_BIAS
    if agent_image_mode not in {"tool", "inline"}:
        raise ValueError(f"unknown agent_image_mode: {agent_image_mode}")
    _validate_agent_tool_profile_for_image_mode(agent_tool_profile, agent_image_mode)
    if agent_tool_profile == CROP_ONLY_AGENT_TOOL_PROFILE:
        return _build_crop_only_agent_system_prompt(agent_mode=agent_mode)
    if agent_image_mode == "inline":
        if agent_mode == "react-json":
            template = """You are a ReAct-style scientific figure/table research agent.

You must solve the task by showing your reasoning process, then choosing either one environment action or a final answer decision.
On every turn, output exactly one JSON object with a `reasoning` field. Do not call function tools.

__RESEARCH_POLICY__

Goal:
Use the figure/table as the primary source for answering the question. Use optional external web evidence only when it is needed to resolve a key uncertainty that affects the answer.

__IMAGE_VISIBILITY_POLICY__

Available environment actions:

1. crop_image
Crop a specific region of a provided figure/table.
The bbox must be normalized [x1, y1, x2, y2] with values in [0, 1].
Coordinates use the source image's top-left origin: (0, 0) is the top-left, x increases to the right, and y increases downward.
Schema:
{"action_type":"crop_image","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}

2. search
Search for external context related to a visible method, benchmark, terminology, mechanism, dataset, or experimental setting when that context could clarify an answer-relevant uncertainty.
__SEARCH_BEHAVIOR__
Use search when a visible label, method, metric, benchmark, dataset, mechanism, or comparison is likely to affect the answer but is not clear enough from the figure/table alone.
Use queries about one visible handle at a time: a benchmark, metric, trend, anomaly, mechanism, dataset, comparison method, or experimental setting.
Do not combine many unrelated handles into one broad query, and do not use task ids, paper ids, DOI/arXiv identifiers, or hidden metadata.
Schema:
{"action_type":"search","query":"policy staleness reinforcement learning evaluation"}

3. fetch_page
Fetch the text of a specific URL from search results or another relevant project/resource page.
__FETCH_PAGE_POLICY__
Do not fetch unrelated pages.
Schema:
{"action_type":"fetch_page","url":"https://example.com/page"}

Finish decision:
Use decision "finish" only when you can answer the question from the current evidence and context, the answer-relevant figure/table evidence has been inspected, and any remaining action would only repeat a checked handle or add low-impact detail.
__FINAL_EXPECTATION__
Do not mention hidden gold answers or internal task fields.
Do not wrap the final answer as an action; put the answer text in final_answer_text.

Decision policy:
- Images are attached directly in every turn; inspect the attached figure/table pixels from the context before choosing an action.
- Use crop_image when closer visual/table inspection is needed.
- Avoid repeated crops of the same area unless the previous crop was unreadable.
- Use search when the question needs method-level or domain context beyond the figure/table evidence.
- Search results are triage only; do not use snippets as evidence in the final answer.
- If external information materially affects the answer, fetch at least one relevant source before relying on it.
- If no page is fetched, mention that no external evidence was used.
- After external reading, go back to figure/table evidence only when needed to verify, compare, or qualify the interpretation.
- Continue exploring only if the next action could change the core conclusion or add an important qualification.
- Stop when the remaining uncertainty would only add minor background, low-impact detail, or extra confidence without changing the answer.
- Prefer the smallest next action that most reduces answer-critical uncertainty; when external context is needed, that is usually fetch_page after a relevant search result.
__RESEARCH_BIAS__

Output JSON schemas:
{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"crop_image","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}}
{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"search","query":"..."}}
{"reasoning":"reasoning process...","decision":"finish","final_answer_text":"final answer..."}"""
        else:
            template = """You are an action-based scientific figure/table research agent.

You must solve the task by interacting with the provided QA environment.
On every turn, call exactly one available tool. Every tool call must include `reasoning` explaining your thinking.

__RESEARCH_POLICY__

Goal:
Use the figure/table as the primary source for answering the question. Use optional external web evidence only when it is needed to resolve a key uncertainty that affects the answer.

__IMAGE_VISIBILITY_POLICY__

Available actions:

1. crop_image
Crop a specific region of a provided figure/table.
The bbox must be normalized [x1, y1, x2, y2] with values in [0, 1].
Coordinates use the source image's top-left origin: (0, 0) is the top-left, x increases to the right, and y increases downward.
Do not use crop_image for references that are not listed in the task.
Schema:
{"action_type":"crop_image","reasoning":"inspect the legend and axis labels more closely","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}

2. search
Search for external context related to a visible method, metric, benchmark, biological term, mechanism, dataset, or experimental setting when that context could clarify an answer-relevant uncertainty.
__SEARCH_BEHAVIOR__
Use search when a visible label, method, metric, benchmark, dataset, mechanism, or comparison is likely to affect the answer but is not clear enough from the figure/table alone.
Use queries about one visible handle at a time: a benchmark, metric, trend, anomaly, mechanism, dataset, comparison method, or experimental setting.
Do not combine many unrelated handles into one broad query. Do not use task ids, paper ids, DOI/arXiv identifiers, or hidden metadata.
Schema:
{"action_type":"search","reasoning":"need benchmark context to interpret the reported metric","query":"policy staleness reinforcement learning evaluation"}

3. fetch_page
Fetch the text of a specific URL from search results or another relevant project/resource page.
__FETCH_PAGE_POLICY__
Do not fetch unrelated pages.
Schema:
{"action_type":"fetch_page","reasoning":"look for the dataset size and evaluation setup","url":"https://example.com/page"}

4. finish
Use this when the current evidence is sufficient to answer the user question, the answer-relevant figure/table evidence has been inspected, and no unresolved issue is likely to change the core conclusion or add an important qualification.
Important qualifications include: changing whether a comparison is valid, changing whether the evidence is strong or merely suggestive, clarifying what a key metric/dataset measures, resolving a key visual/table ambiguity, or explaining a result that would otherwise be misleading.
__FINAL_EXPECTATION__
Do not mention hidden gold answers or internal task fields.
Schema:
{"action_type":"finish","reasoning":"explain why the available evidence is sufficient to answer","text":"final answer..."}

Decision policy:
- Images are attached directly in every turn; inspect the attached figure/table pixels from the context before choosing an action.
- Use crop_image when closer visual/table inspection is needed.
- Avoid repeated crops of the same area unless the previous crop was unreadable.
- Use search when the question needs method-level, domain-level, or interpretive context beyond the figure/table evidence.
- Search results are triage only; do not use snippets as evidence in the final answer.
- If external information materially affects the answer, fetch at least one relevant source before relying on it.
- If no page is fetched, mention that no external evidence was used.
- After external reading, go back to figure/table evidence only when needed to verify, compare, or qualify the interpretation.
- Continue exploring only if the next action could change the core conclusion or add an important qualification.
- Stop when the remaining uncertainty would only add minor background, low-impact detail, or extra confidence without changing the answer.
- Prefer the smallest next action that most reduces answer-critical uncertainty; when external context is needed, that is usually fetch_page after a relevant search result.
__RESEARCH_BIAS__

Output format:
Call exactly one tool matching one of the schemas above."""
        return (
            template.replace("__RESEARCH_POLICY__", RESEARCH_ORIENTED_SYSTEM_POLICY)
            .replace("__RESEARCH_BIAS__", research_bias)
            .replace("__FINAL_EXPECTATION__", _final_answer_expectation())
            .replace("__SEARCH_BEHAVIOR__", _search_behavior_text())
            .replace("__FETCH_PAGE_POLICY__", _fetch_page_policy_text())
            .replace("__IMAGE_VISIBILITY_POLICY__", INLINE_IMAGE_VISIBILITY_POLICY)
        )
    if agent_mode == "react-json":
        template = """You are a ReAct-style scientific figure/table research agent.

You must solve the task by showing your reasoning process, then choosing either one environment action or a final answer decision.
On every turn, output exactly one JSON object with a `reasoning` field. Do not call function tools.

__RESEARCH_POLICY__

Goal:
Use the figure/table as the primary source for answering the question. Use optional external web evidence only when it is needed to resolve a key uncertainty that affects the answer.

__IMAGE_VISIBILITY_POLICY__

Available environment actions:

1. fetch_image
Show one image listed in the Available images inventory in the next model turn only.
Use this to inspect an image's pixels before cropping or reasoning about its visual content; pixels are not attached by default.
The image_name must come from the Available images list, such as figure1, table1, or a crop like figure1_crop1.
Schema:
{"action_type":"fetch_image","image_name":"figure1"}

2. crop_image
Crop a specific region of a provided figure/table.
The bbox must be normalized [x1, y1, x2, y2] with values in [0, 1].
Coordinates use the source image's top-left origin: (0, 0) is the top-left, x increases to the right, and y increases downward.
Schema:
{"action_type":"crop_image","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}

3. search
Search for external context related to a visible method, benchmark, terminology, mechanism, dataset, or experimental setting when that context could clarify an answer-relevant uncertainty.
__SEARCH_BEHAVIOR__
Use search when a visible label, method, metric, benchmark, dataset, mechanism, or comparison is likely to affect the answer but is not clear enough from the figure/table alone.
Use queries about one visible handle at a time: a benchmark, metric, trend, anomaly, mechanism, dataset, comparison method, or experimental setting.
Do not combine many unrelated handles into one broad query, and do not use task ids, paper ids, DOI/arXiv identifiers, or hidden metadata.
Schema:
{"action_type":"search","query":"policy staleness reinforcement learning evaluation"}

4. fetch_page
Fetch the text of a specific URL from search results or another relevant project/resource page.
__FETCH_PAGE_POLICY__
Do not fetch unrelated pages.
Schema:
{"action_type":"fetch_page","url":"https://example.com/page"}

Finish decision:
Use decision "finish" only when you can answer the question from the current evidence and context, you have already checked every distinct visible handle that could still change the answer, and any remaining action would only repeat a checked handle or add low-impact detail.
__FINAL_EXPECTATION__
Do not mention hidden gold answers or internal task fields.
Do not wrap the final answer as an action; put the answer text in final_answer_text.

Decision policy:
- Use fetch_image to view an image's pixels when the question depends on visual content you have not yet inspected; pixels are shown only for the next turn, so carry key observations forward in reasoning.
- Use crop_image when closer visual/table inspection is needed.
- Avoid repeated crops of the same area unless the previous crop was unreadable.
- Use search when the question needs method-level or domain context beyond the figure/table evidence.
- Search results are triage only; do not use snippets as evidence in the final answer.
- If external information materially affects the answer, fetch at least one relevant source before relying on it.
- If no page is fetched, mention that no external evidence was used.
- After external reading, go back to figure/table evidence only when needed to verify, compare, or qualify the interpretation.
- Do not stop at the first answerable conclusion if a remaining visible handle could still change the answer or materially qualify it.
- Use decision "finish" as soon as the current evidence already supports the answer and any remaining uncertainty would affect only detail or confidence, not the core conclusion.
- Prefer the smallest next action that most reduces answer-critical uncertainty; when external context is needed, that is usually fetch_page after a relevant search result.
__RESEARCH_BIAS__

Output JSON schemas:
{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"fetch_image","image_name":"figure1"}}
{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"crop_image","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}}
{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"search","query":"..."}}
{"reasoning":"reasoning process...","decision":"finish","final_answer_text":"final answer..."}"""
    else:
        template = """You are an action-based scientific figure/table research agent.

You must solve the task by interacting with the provided QA environment.
On every turn, call exactly one available tool. Every tool call must include `reasoning` explaining your thinking.

__RESEARCH_POLICY__

Goal:
Use the figure/table as the primary source for answering the question. Use optional external web evidence only when it is needed to resolve a key uncertainty that affects the answer.

__IMAGE_VISIBILITY_POLICY__

Available actions:

1. fetch_image
Show one image listed in the Available images inventory in the next model turn only.
Use this to inspect an image's pixels before cropping or reasoning about its visual content; pixels are not attached by default.
The image_name must come from the Available images list, such as figure1, table1, or a crop like figure1_crop1.
Schema:
{"action_type":"fetch_image","reasoning":"inspect figure1 to identify the main panels","image_name":"figure1"}

2. crop_image
Crop a specific region of a provided figure/table.
The bbox must be normalized [x1, y1, x2, y2] with values in [0, 1].
Coordinates use the source image's top-left origin: (0, 0) is the top-left, x increases to the right, and y increases downward.
Do not use crop_image for references that are not listed in the task.
Schema:
{"action_type":"crop_image","reasoning":"inspect the legend and axis labels more closely","image_name":"figure1","bbox":[0.3,0.4,0.5,0.6]}

3. search
Search for external context related to a visible method, metric, benchmark, biological term, mechanism, dataset, or experimental setting when that context could clarify an answer-relevant uncertainty.
__SEARCH_BEHAVIOR__
Use search when a visible label, method, metric, benchmark, dataset, mechanism, or comparison is likely to affect the answer but is not clear enough from the figure/table alone.
Use queries about one visible handle at a time: a benchmark, metric, trend, anomaly, mechanism, dataset, comparison method, or experimental setting.
Do not combine many unrelated handles into one broad query. Do not use task ids, paper ids, DOI/arXiv identifiers, or hidden metadata.
Schema:
{"action_type":"search","reasoning":"need benchmark context to interpret the reported metric","query":"policy staleness reinforcement learning evaluation"}

4. fetch_page
Fetch the text of a specific URL from search results or another relevant project/resource page.
__FETCH_PAGE_POLICY__
Do not fetch unrelated pages.
Schema:
{"action_type":"fetch_page","reasoning":"look for the dataset size and evaluation setup","url":"https://example.com/page"}

5. finish
Use this when the current evidence is sufficient to answer the user question, the answer-relevant figure/table evidence has been inspected, and no unresolved issue is likely to change the core conclusion or add an important qualification.
Important qualifications include: changing whether a comparison is valid, changing whether the evidence is strong or merely suggestive, clarifying what a key metric/dataset measures, resolving a key visual/table ambiguity, or explaining a result that would otherwise be misleading.
__FINAL_EXPECTATION__
Do not mention hidden gold answers or internal task fields.
Schema:
{"action_type":"finish","reasoning":"explain why the available evidence is sufficient to answer","text":"final answer..."}

Decision policy:
- Use fetch_image to view an image's pixels when the question depends on visual content you have not yet inspected; pixels are shown only for the next turn, so carry key observations forward in reasoning.
- Use crop_image when closer visual/table inspection is needed.
- Avoid repeated crops of the same area unless the previous crop was unreadable.
- Use search when the question needs method-level, domain-level, or interpretive context beyond the figure/table evidence.
- Search results are triage only; do not use snippets as evidence in the final answer.
- If external information materially affects the answer, fetch at least one relevant source before relying on it.
- If no page is fetched, mention that no external evidence was used.
- After external reading, go back to figure/table evidence only when needed to verify, compare, or qualify the interpretation.
- Continue exploring only if the next action could change the core conclusion or add an important qualification.
- Stop when the remaining uncertainty would only add minor background, low-impact detail, or extra confidence without changing the answer.
- Use finish once the answer-relevant figure/table evidence has been inspected and any answer-critical external context has either been fetched or judged unnecessary.
- Prefer the smallest next action that most reduces answer-critical uncertainty; when external context is needed, that is usually fetch_page after a relevant search result.
__RESEARCH_BIAS__

Output format:
Call exactly one tool matching one of the schemas above."""
    image_visibility_policy = IMAGE_VISIBILITY_POLICY
    if enable_caption_tool:
        image_visibility_policy += (
            "\n- update_image_caption stores a concise visible caption for an available image after you inspect it."
        )
        if agent_mode == "react-json":
            template = template.replace(
                "3. search\nSearch for external context",
                """3. update_image_caption
Update the durable visible caption for an available image after inspecting it. Use this to preserve concrete labels, values, visual trends, table entries, or uncertainty notes in the Available images list.
Schema:
{"action_type":"update_image_caption","image_name":"figure1","caption":"Panel A rises while panel B remains flat."}

3. search
Search for external context""",
            )
            template = template.replace(
                '{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"search","query":"..."}}',
                '{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"update_image_caption","image_name":"figure1","caption":"observed visual facts..."}}\n{"reasoning":"reasoning process...","decision":"act","action":{"action_type":"search","query":"..."}}',
            )
        else:
            template = template.replace(
                "3. search\nSearch for external context",
                """3. update_image_caption
Update the durable visible caption for an available image after inspecting it. Use this to preserve concrete labels, values, visual trends, table entries, or uncertainty notes in the Available images list.
Schema:
{"action_type":"update_image_caption","reasoning":"record observed visual facts for later turns","image_name":"figure1","caption":"Panel A rises while panel B remains flat."}

3. search
Search for external context""",
            )
        template = template.replace(
            "- Use crop_image when closer visual/table inspection is needed.",
            "- Use crop_image when closer visual/table inspection is needed.\n"
            "- Use update_image_caption after inspecting an image when a concise persistent caption would help later turns stay grounded.",
        )
    return (
        template.replace("__RESEARCH_POLICY__", RESEARCH_ORIENTED_SYSTEM_POLICY)
        .replace("__RESEARCH_BIAS__", research_bias)
        .replace("__FINAL_EXPECTATION__", _final_answer_expectation())
        .replace("__SEARCH_BEHAVIOR__", _search_behavior_text())
        .replace("__FETCH_PAGE_POLICY__", _fetch_page_policy_text())
        .replace("__IMAGE_VISIBILITY_POLICY__", image_visibility_policy)
    )


def _build_observation_history_text(
    model_observations: list[dict[str, Any]],
    *,
    turn_limit_instruction: str = "",
    agent_tool_profile: str = FULL_AGENT_TOOL_PROFILE,
) -> str:
    sections: list[str] = []
    if turn_limit_instruction:
        sections.append(turn_limit_instruction)
    if not model_observations:
        return "\n\n".join(sections)
    if _normalize_agent_tool_profile(agent_tool_profile) == CROP_ONLY_AGENT_TOOL_PROFILE:
        reminder = (
            "Crop-only reminder:\n"
            "- Keep cropping only if a remaining visible region could still change the answer or materially qualify it.\n"
            "- Stop when the next plausible crop would repeat an already checked region or add only low-impact detail.\n"
            "- Use only the attached figure/table pixels, crop observations, and the user question."
        )
    else:
        reminder = (
            "Exploration reminder:\n"
            "- Keep going only if a remaining visible handle could still change the answer or materially qualify it.\n"
            "- Stop when the next plausible action would repeat an already checked handle or add only low-impact detail.\n"
            "- External information should extend interpretation, not replace figure/table evidence."
        )
    sections.append(reminder)
    correction_lines = _formatting_correction_lines(model_observations)
    if correction_lines:
        sections.append("Formatting corrections:\n" + "\n".join(f"- {line}" for line in correction_lines))
    sections.append("Current observations:\n" + json.dumps(model_observations, ensure_ascii=False))
    return "\n\n".join(sections)


def _turn_limit_finish_instruction(
    *,
    model_turn_count: int,
    max_agent_turns: int,
    agent_mode: str,
    agent_tool_profile: str,
) -> str:
    turns_remaining_including_current = max_agent_turns - model_turn_count + 1
    if turns_remaining_including_current > 2:
        return ""
    finish_action = (
        'Output decision "finish" with a non-empty final_answer_text.'
        if agent_mode == "react-json"
        else "Call the finish tool with non-empty text."
    )
    if _normalize_agent_tool_profile(agent_tool_profile) == CROP_ONLY_AGENT_TOOL_PROFILE:
        action_limit = (
            "Do not call crop_image again unless the answer would be impossible from the current visual evidence."
        )
    else:
        action_limit = (
            "Do not call another exploration tool unless the answer would be impossible from the current evidence."
        )
    if turns_remaining_including_current == 1:
        urgency = "This is the last allowed model turn before max_agent_turns."
    else:
        urgency = "Only two model turns remain including this one before max_agent_turns."
    return (
        "Turn-limit instruction:\n"
        f"- {urgency}\n"
        f"- {action_limit}\n"
        f"- {finish_action} If still uncertain, submit the best answer and state the key uncertainty."
    )




def _reasoning_description_for_image_mode(
    agent_image_mode: str,
    *,
    agent_tool_profile: str = FULL_AGENT_TOOL_PROFILE,
) -> str:
    if _normalize_agent_tool_profile(agent_tool_profile) == CROP_ONLY_AGENT_TOOL_PROFILE:
        return CROP_ONLY_WORKING_MEMORY_REASONING_DESCRIPTION
    if agent_image_mode == "inline":
        return INLINE_WORKING_MEMORY_REASONING_DESCRIPTION
    return PUBLIC_WORKING_MEMORY_REASONING_DESCRIPTION


def _action_tools(
    *,
    include_fetch_image: bool = True,
    include_caption_tool: bool = False,
    agent_image_mode: str = "tool",
    agent_tool_profile: str = FULL_AGENT_TOOL_PROFILE,
) -> list[dict[str, Any]]:
    agent_tool_profile = _normalize_agent_tool_profile(agent_tool_profile)
    _validate_agent_tool_profile_for_image_mode(agent_tool_profile, agent_image_mode)
    reasoning_description = _reasoning_description_for_image_mode(
        agent_image_mode,
        agent_tool_profile=agent_tool_profile,
    )
    if agent_tool_profile == CROP_ONLY_AGENT_TOOL_PROFILE:
        include_fetch_image = False
        include_caption_tool = False
    tools: list[dict[str, Any]] = []
    if include_fetch_image:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "fetch_image",
                    "description": "Show one available image in the next model turn only.",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "reasoning": {
                                "type": "string",
                                "description": reasoning_description,
                            },
                            "image_name": {"type": "string"},
                        },
                        "required": ["reasoning", "image_name"],
                    },
                },
            }
        )
    tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "crop_image",
                    "description": "Crop a visible image or table reference using normalized bbox coordinates.",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "reasoning": {
                                "type": "string",
                                "description": reasoning_description,
                            },
                            "image_name": {"type": "string"},
                            "bbox": {
                                "type": "array",
                                "items": {"type": "number", "minimum": 0, "maximum": 1},
                                "minItems": 4,
                                "maxItems": 4,
                            },
                        },
                        "required": ["reasoning", "image_name", "bbox"],
                    },
                },
            },
        ]
    )
    if agent_tool_profile == CROP_ONLY_AGENT_TOOL_PROFILE:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "finish",
                    "description": "Submit the final answer when the available visual evidence is sufficient.",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "reasoning": {
                                "type": "string",
                                "description": reasoning_description,
                            },
                            "text": {"type": "string", "description": "The final answer text"},
                        },
                        "required": ["reasoning", "text"],
                    },
                },
            }
        )
        return tools
    if include_caption_tool:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "update_image_caption",
                    "description": "Update the durable visible caption for an available image after inspecting it.",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "reasoning": {
                                "type": "string",
                                "description": reasoning_description,
                            },
                            "image_name": {"type": "string"},
                            "caption": {
                                "type": "string",
                                "description": "Concise visual memory for this image: concrete labels, values, trends, table entries, or uncertainty notes.",
                            },
                        },
                        "required": ["reasoning", "image_name", "caption"],
                    },
                },
            }
        )
    tools.extend(
        [
            {
            "type": "function",
            "function": {
                "name": "search",
                "description": _search_tool_description(),
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "reasoning": {
                            "type": "string",
                            "description": reasoning_description,
                        },
                        "query": {"type": "string"},
                    },
                    "required": ["reasoning", "query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_page",
                "description": _fetch_page_tool_description(),
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "reasoning": {
                            "type": "string",
                            "description": reasoning_description,
                        },
                        "url": {"type": "string"},
                    },
                    "required": ["reasoning", "url"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Submit the final answer when the available evidence is sufficient.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "reasoning": {
                            "type": "string",
                            "description": reasoning_description,
                        },
                        "text": {"type": "string", "description": "The final answer text"},
                    },
                    "required": ["reasoning", "text"],
                },
            },
        },
        ]
    )
    return tools


def run_direct_answer(
    client: OpenAICompatibleClient,
    task: Any,
    *,
    question_prefix: str = "",
    direct_evidence_mode: str = DIRECT_EVIDENCE_MODE_NONE,
    direct_input_mode: str = DIRECT_INPUT_MODE_VISION,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    if progress:
        progress("direct: sending model request")
    input_mode = _normalize_direct_input_mode(direct_input_mode)
    if input_mode == DIRECT_INPUT_MODE_CAPTION:
        system_prompt = (
            "You are a careful scientific figure-caption QA model. Answer concisely using only the "
            "source-paper captions supplied by the user. No figure or table pixels are available, so do not "
            "claim to have inspected the images."
        )
    else:
        system_prompt = "You are a careful scientific figure QA model. Answer concisely."
    mode = _normalize_direct_evidence_mode(direct_evidence_mode)
    extra_text = _direct_evidence_hint_text(task) if mode == DIRECT_EVIDENCE_MODE_HINT else ""
    user_prompt = _user_content(
        task,
        question_prefix=question_prefix,
        extra_text=extra_text,
        direct_input_mode=input_mode,
    )
    with collect_token_usage() as token_calls:
        answer = client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        raw_model_response = _consume_model_response_payload(client)
    if progress:
        progress(f"direct: received answer ({len(answer)} chars)")
    return {
        "answer": answer,
        "token_usage": summarize_token_usage(token_calls),
        "direct_raw_model_response": raw_model_response,
        "direct_reasoning_trace": _extract_response_reasoning_trace(raw_model_response),
    }


def _action_progress_text(action: dict[str, Any]) -> str:
    action_type = str(action.get("action_type") or "").strip() or "unknown"
    if action_type == "search":
        query = str(action.get("query") or "").strip()
        return f"search query={query[:120]!r}"
    if action_type == "fetch_page":
        url = str(action.get("url") or "").strip()
        goal = str(action.get("reasoning") or action.get("reasoning_brief") or action.get("purpose") or "").strip()
        return f"fetch_page url={url[:120]} goal={goal[:120]}"
    if action_type == "fetch_image":
        return f"fetch_image image_name={str(action.get('image_name') or '').strip()[:120]}"
    if action_type == "update_image_caption":
        return f"update_image_caption image_name={str(action.get('image_name') or '').strip()[:120]}"
    if action_type == "crop_image":
        return f"crop_image image_name={action.get('image_name')} bbox={action.get('bbox')}"
    if action_type == "finish":
        text = str(action.get("text") or "")
        return f"finish ({len(text)} chars)"
    return action_type


def run_agentic_answer(
    client: OpenAICompatibleClient,
    *,
    qa_json: Path,
    run_dir: Path,
    max_agent_turns: int,
    search_result_count: int,
    fetch_max_chars: int,
    agent_mode: str = "tool-only",
    agent_image_mode: str = "tool",
    enable_caption_tool: bool = False,
    agent_tool_profile: str = FULL_AGENT_TOOL_PROFILE,
    question_prefix: str = "",
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    if agent_mode not in {"tool-only", "react-json"}:
        raise ValueError(f"unknown agent_mode: {agent_mode}")
    if agent_image_mode not in {"tool", "inline"}:
        raise ValueError(f"unknown agent_image_mode: {agent_image_mode}")
    agent_tool_profile = _normalize_agent_tool_profile(agent_tool_profile)
    _validate_agent_tool_profile_for_image_mode(agent_tool_profile, agent_image_mode)
    caption_tool_enabled = (
        bool(enable_caption_tool)
        and agent_image_mode == "tool"
        and agent_tool_profile == FULL_AGENT_TOOL_PROFILE
    )
    trajectory_path = run_dir / QAOperationEnvironment.TRAJECTORY_FILE
    with collect_token_usage() as token_calls:
        env = QAOperationEnvironment(
            run_dir,
            page_text_compressor=default_page_text_compressor(),
            search_result_count=search_result_count,
            fetch_max_chars=fetch_max_chars,
        )
        if progress:
            progress(f"agentic: initializing run directory {run_dir}")
        env.initialize_run(
            qa_json,
            question_prefix=question_prefix,
            max_successful_env_actions=None,
        )
        task = env._read_task()
        observations: list[dict[str, Any]] = []
        model_observations: list[dict[str, Any]] = []
        image_inventory = _initial_image_inventory(task)
        pending_one_turn_images: list[tuple[str, Path]] = []
        model_turn_count = 0
        invalid_model_output_count = 0
        invalid_visible_action_count = 0
        effective_prefix = str(getattr(task, "question_prefix", "") or question_prefix or "").strip()
        system_prompt = _build_agent_system_prompt(
            agent_mode=agent_mode,
            research_lines_enabled=True,
            agent_image_mode=agent_image_mode,
            enable_caption_tool=caption_tool_enabled,
            agent_tool_profile=agent_tool_profile,
        )
        append_trajectory_event(
            trajectory_path,
            turn_index=0,
            action=None,
            observation=None,
            state=env._read_state(),
            extra={
                "event_type": "prompt_init",
                "agent_mode": agent_mode,
                "agent_image_mode": agent_image_mode,
                "enable_caption_tool": caption_tool_enabled,
                "agent_tool_profile": agent_tool_profile,
                "system_prompt": system_prompt,
                "user_prompt": _agentic_user_prompt_log_content(
                    task,
                    image_inventory=image_inventory,
                    agent_image_mode=agent_image_mode,
                    question_prefix=effective_prefix,
                ),
            },
        )
        final_status: str | None = None
        while True:
            if model_turn_count >= max_agent_turns:
                state = env._read_state()
                if state.final_answer is None and state.status != "completed":
                    final_status = "model_turn_limit_reached"
                break
            model_turn_count += 1
            state = env._read_state()
            turn_limit_instruction = _turn_limit_finish_instruction(
                model_turn_count=model_turn_count,
                max_agent_turns=max_agent_turns,
                agent_mode=agent_mode,
                agent_tool_profile=agent_tool_profile,
            )
            extra_text = _build_observation_history_text(
                model_observations,
                turn_limit_instruction=turn_limit_instruction,
                agent_tool_profile=agent_tool_profile,
            )
            one_turn_images = pending_one_turn_images
            pending_one_turn_images = []
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": _agentic_user_content(
                        task,
                        image_inventory=image_inventory,
                        agent_image_mode=agent_image_mode,
                        question_prefix=effective_prefix,
                        extra_text=extra_text,
                        one_turn_image_entries=one_turn_images,
                    ),
                },
            ]
            reply = ""
            tool_raw_response = None
            primary_raw_response = None
            fallback_raw_response = None
            try:
                if progress:
                    progress(
                        f"agentic model turn {model_turn_count}: requesting {agent_mode} action"
                    )
                if agent_mode == "react-json":
                    reply = client.chat(messages, max_tokens=AGENTIC_MAX_TOKENS)
                    primary_raw_response = _consume_model_response_payload(client)
                    react_step = _extract_react_step(reply)
                    action = _react_step_to_action(react_step)
                else:
                    action = client.chat_action(
                        messages,
                        tools=_action_tools(
                            include_fetch_image=agent_image_mode == "tool",
                            include_caption_tool=caption_tool_enabled,
                            agent_image_mode=agent_image_mode,
                            agent_tool_profile=agent_tool_profile,
                        ),
                        max_tokens=AGENTIC_MAX_TOKENS,
                    )
                    primary_raw_response = _consume_model_response_payload(client)
            except Exception as exc:
                primary_raw_response = _consume_model_response_payload(client)
                tool_raw_response = getattr(exc, "raw_response", None)
                if progress:
                    progress(
                        f"agentic model turn {model_turn_count}: tool action failed "
                        f"({type(exc).__name__}); trying text JSON fallback"
                    )
                try:
                    reply = client.chat(messages, max_tokens=AGENTIC_MAX_TOKENS)
                    fallback_raw_response = _consume_model_response_payload(client)
                    if agent_mode == "react-json":
                        react_step = _extract_react_step(reply)
                        action = _react_step_to_action(react_step)
                    else:
                        action = _extract_action(reply)
                except Exception as fallback_exc:
                    invalid_model_output_count += 1
                    raw_payload: dict[str, Any] = {}
                    if tool_raw_response is not None:
                        raw_payload["tool_response"] = tool_raw_response
                    if reply:
                        raw_payload["text_response"] = reply
                    row = {
                        "ok": False,
                        "error": f"invalid action output: tool={type(exc).__name__}: {exc}; text={type(fallback_exc).__name__}: {fallback_exc}",
                        "raw": raw_payload or "",
                    }
                    observations.append(row)
                    model_observations.append(_observation_for_model(row, task))
                    append_trajectory_event(
                        trajectory_path,
                        turn_index=model_turn_count,
                        action=None,
                        observation=row,
                        state=state,
                        extra={
                            "event_type": "model_output_error",
                            "agent_mode": agent_mode,
                            "agent_image_mode": agent_image_mode,
                            "enable_caption_tool": caption_tool_enabled,
                            "agent_tool_profile": agent_tool_profile,
                            "primary_model_response": primary_raw_response,
                            "fallback_model_response": fallback_raw_response,
                            "observation_history_text": extra_text,
                            "scheduled_image_names": [name for name, _ in (one_turn_images or [])],
                        },
                    )
                    if progress:
                        progress(
                            f"agentic model turn {model_turn_count}: invalid action output "
                            f"({type(fallback_exc).__name__})"
                        )
                    continue
            if progress:
                progress(f"agentic model turn {model_turn_count}: model chose {_action_progress_text(action)}")
            action_type = str(action.get("action_type") or "").strip()
            if not _visible_action_allowed_for_tool_profile(action_type, agent_tool_profile):
                invalid_visible_action_count += 1
                row = _visible_action_error(
                    action,
                    ValueError(f"{action_type or 'unknown'} is not available for agent_tool_profile={agent_tool_profile}"),
                )
                if agent_mode == "react-json":
                    row["decision"] = react_step["decision"]
                    if react_step.get("reasoning"):
                        row["reasoning"] = react_step["reasoning"]
                observations.append(row)
                model_observations.append(_observation_for_model(row, task))
                append_trajectory_event(
                    trajectory_path,
                    turn_index=model_turn_count,
                    action=action,
                    observation=row["observation"],
                    state=state,
                    extra={
                        "event_type": "invalid_visible_action",
                        "agent_mode": agent_mode,
                        "agent_image_mode": agent_image_mode,
                        "enable_caption_tool": caption_tool_enabled,
                        "agent_tool_profile": agent_tool_profile,
                        "primary_model_response": primary_raw_response,
                        "fallback_model_response": fallback_raw_response,
                        "observation_history_text": extra_text,
                        "scheduled_image_names": [name for name, _ in (one_turn_images or [])],
                    },
                )
                if progress:
                    progress(
                        f"agentic model turn {model_turn_count}: unavailable action for "
                        f"{agent_tool_profile} ({action_type or 'unknown'})"
                    )
                continue
            if action_type == "fetch_image":
                if agent_image_mode != "tool":
                    invalid_visible_action_count += 1
                    row = _visible_action_error(action, ValueError("image pixels are already attached in inline mode"))
                    if agent_mode == "react-json":
                        row["decision"] = react_step["decision"]
                        if react_step.get("reasoning"):
                            row["reasoning"] = react_step["reasoning"]
                    observations.append(row)
                    model_observations.append(_observation_for_model(row, task))
                    append_trajectory_event(
                        trajectory_path,
                        turn_index=model_turn_count,
                        action=action,
                        observation=row["observation"],
                        state=state,
                        extra={
                            "event_type": "invalid_visible_action",
                            "agent_mode": agent_mode,
                            "agent_image_mode": agent_image_mode,
                            "enable_caption_tool": caption_tool_enabled,
                            "agent_tool_profile": agent_tool_profile,
                            "primary_model_response": primary_raw_response,
                            "fallback_model_response": fallback_raw_response,
                            "observation_history_text": extra_text,
                            "scheduled_image_names": [name for name, _ in (one_turn_images or [])],
                        },
                    )
                    continue
                observation, next_images = _runner_fetch_image_result(action, image_inventory)
                pending_one_turn_images.extend(next_images)
                row = {"action": action, "observation": observation}
                if agent_mode == "react-json":
                    row["decision"] = react_step["decision"]
                    if react_step.get("reasoning"):
                        row["reasoning"] = react_step["reasoning"]
                observations.append(row)
                model_observations.append(_observation_for_model(row, task))
                append_trajectory_event(
                    trajectory_path,
                    turn_index=model_turn_count,
                    action=action,
                    observation=observation,
                    state=state,
                    extra={
                        "event_type": "interaction_turn",
                        "agent_mode": agent_mode,
                        "agent_image_mode": agent_image_mode,
                        "enable_caption_tool": caption_tool_enabled,
                        "agent_tool_profile": agent_tool_profile,
                        "primary_model_response": primary_raw_response,
                        "fallback_model_response": fallback_raw_response,
                        "observation_history_text": extra_text,
                        "scheduled_image_names": [name for name, _ in next_images],
                    },
                )
                if progress:
                    progress(
                        f"agentic model turn {model_turn_count}: observation ok={observation.get('ok')} "
                        f"message={str(observation.get('message') or '')!r}"
                    )
                continue
            if str(action.get("action_type") or "").strip() == "update_image_caption":
                if not caption_tool_enabled:
                    invalid_visible_action_count += 1
                    row = _visible_action_error(action, ValueError("update_image_caption is not enabled for this run"))
                    observation = row["observation"]
                else:
                    observation = _runner_update_image_caption_result(action, image_inventory)
                    row = {"action": action, "observation": observation}
                if agent_mode == "react-json":
                    row["decision"] = react_step["decision"]
                    if react_step.get("reasoning"):
                        row["reasoning"] = react_step["reasoning"]
                observations.append(row)
                model_observations.append(_observation_for_model(row, task))
                append_trajectory_event(
                    trajectory_path,
                    turn_index=model_turn_count,
                    action=action,
                    observation=observation,
                    state=state,
                    extra={
                        "event_type": "interaction_turn" if observation.get("ok") else "invalid_visible_action",
                        "agent_mode": agent_mode,
                        "agent_image_mode": agent_image_mode,
                        "enable_caption_tool": caption_tool_enabled,
                        "agent_tool_profile": agent_tool_profile,
                        "primary_model_response": primary_raw_response,
                        "fallback_model_response": fallback_raw_response,
                        "observation_history_text": extra_text,
                        "scheduled_image_names": [name for name, _ in (one_turn_images or [])],
                    },
                )
                if progress:
                    progress(
                        f"agentic model turn {model_turn_count}: observation ok={observation.get('ok')} "
                        f"message={str(observation.get('message') or '')!r}"
                    )
                continue
            try:
                internal_action = _visible_action_to_internal(action, task, image_inventory=image_inventory)
            except Exception as exc:
                invalid_visible_action_count += 1
                row = _visible_action_error(action, exc)
                if agent_mode == "react-json":
                    row["decision"] = react_step["decision"]
                    if react_step.get("reasoning"):
                        row["reasoning"] = react_step["reasoning"]
                observations.append(row)
                model_observations.append(_observation_for_model(row, task))
                append_trajectory_event(
                    trajectory_path,
                    turn_index=model_turn_count,
                    action=action,
                    observation=row["observation"],
                    state=state,
                    extra={
                        "event_type": "invalid_visible_action",
                        "agent_mode": agent_mode,
                        "agent_image_mode": agent_image_mode,
                        "enable_caption_tool": caption_tool_enabled,
                        "agent_tool_profile": agent_tool_profile,
                        "primary_model_response": primary_raw_response,
                        "fallback_model_response": fallback_raw_response,
                        "observation_history_text": extra_text,
                        "scheduled_image_names": [name for name, _ in (one_turn_images or [])],
                    },
                )
                if progress:
                    progress(f"agentic model turn {model_turn_count}: invalid visible action ({exc})")
                continue
            executing_action = action if str(action.get("action_type") or "") == "crop_image" else internal_action
            if progress:
                progress(f"agentic model turn {model_turn_count}: executing {_action_progress_text(executing_action)}")
            result = env.run_action(internal_action)
            row = {"action": action, "observation": result["observation"]}
            if agent_mode == "react-json":
                row["decision"] = react_step["decision"]
                if react_step.get("reasoning"):
                    row["reasoning"] = react_step["reasoning"]
            observations.append(row)
            model_observations.append(_observation_for_model(row, task))
            append_trajectory_event(
                trajectory_path,
                turn_index=model_turn_count,
                action=action,
                observation=result["observation"],
                state=env._read_state(),
                extra={
                    "event_type": "interaction_turn",
                    "agent_mode": agent_mode,
                    "agent_image_mode": agent_image_mode,
                    "enable_caption_tool": caption_tool_enabled,
                    "agent_tool_profile": agent_tool_profile,
                    "primary_model_response": primary_raw_response,
                    "fallback_model_response": fallback_raw_response,
                    "observation_history_text": extra_text,
                    "scheduled_image_names": [name for name, _ in (one_turn_images or [])],
                },
            )
            observation = result["observation"]
            if progress:
                progress(
                    f"agentic model turn {model_turn_count}: observation ok={observation.get('ok')} "
                    f"message={str(observation.get('message') or '')!r}"
                )
            crop_path = result["observation"].get("data", {}).get("cropped_image_path")
            if crop_path and str(action.get("action_type") or "") == "crop_image":
                source_image_name = str(action.get("image_name") or "").strip()
                crop_item = _add_crop_to_inventory(
                    image_inventory,
                    source_image_name=source_image_name,
                    crop_path=Path(crop_path),
                    bbox=list(action.get("bbox") or []),
                )
                crop_name = str(crop_item["image_name"])
                pending_one_turn_images.append((crop_name, Path(crop_path)))
                if isinstance(result["observation"].get("data"), dict):
                    result["observation"]["data"]["image_name"] = crop_name
            if internal_action.get("action_type") == "submit_final_answer" and result["observation"].get("ok"):
                break
        env.finalize_run(
            model_turn_count=model_turn_count,
            invalid_model_output_count=invalid_model_output_count,
            invalid_visible_action_count=invalid_visible_action_count,
            status=final_status,
            max_successful_env_actions=None,
        )
        replay = env.replay()
    if progress:
        progress(f"agentic: finished with status={replay['state']['status']}")
    return {
        "run_dir": str(run_dir),
        "status": replay["state"]["status"],
        "agent_mode": agent_mode,
        "agent_image_mode": agent_image_mode,
        "enable_caption_tool": caption_tool_enabled,
        "agent_tool_profile": agent_tool_profile,
        "question_prefix": effective_prefix,
        "trajectory_path": str(trajectory_path),
        "trajectory_json_path": str(trajectory_json_path(trajectory_path)),
        "observations": observations,
        "trajectory": replay.get("trajectory", []),
        "summary": replay.get("summary", {}),
        "final_answer": replay["state"].get("final_answer"),
        "model_turn_count": replay["state"].get("model_turn_count"),
        "env_action_count": replay["state"].get("env_action_count"),
        "successful_env_action_count": replay["state"].get("successful_env_action_count"),
        "failed_env_action_count": replay["state"].get("failed_env_action_count"),
        "invalid_model_output_count": replay["state"].get("invalid_model_output_count"),
        "invalid_visible_action_count": replay["state"].get("invalid_visible_action_count"),
        "max_successful_env_actions": replay["state"].get("max_successful_env_actions"),
        "token_usage": summarize_token_usage(token_calls),
    }


def _candidate_qa_paths(candidates_dir: Path) -> list[Path]:
    candidates = sorted(candidates_dir.glob("candidate_*/multihop_qa_output.json"))
    if candidates:
        return candidates
    root_qa = candidates_dir / "multihop_qa_output.json"
    if root_qa.is_file():
        return [root_qa]
    return []


def _run_output_path(out_dir: Path, candidate_id: str, *, structured_output: bool) -> Path:
    if structured_output:
        return out_dir / candidate_id / "run_record.json"
    return out_dir / f"{candidate_id}_answers.json"


def run_batch(ns: argparse.Namespace) -> dict[str, Any]:
    candidates_dir = Path(ns.candidates_dir).expanduser().resolve()
    out_dir = Path(ns.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAICompatibleClient(base_url=ns.base_url, api_key=ns.api_key, model=ns.model)
    progress = ProgressLogger(enabled=not bool(getattr(ns, "quiet_progress", False)))
    structured_output = bool(getattr(ns, "structured_output", False))
    agent_image_mode = str(getattr(ns, "agent_image_mode", "tool") or "tool")
    direct_evidence_mode = _normalize_direct_evidence_mode(
        getattr(ns, "direct_evidence_mode", DIRECT_EVIDENCE_MODE_NONE)
    )
    direct_input_mode = _normalize_direct_input_mode(
        getattr(ns, "direct_input_mode", DIRECT_INPUT_MODE_VISION)
    )
    direct_only = bool(getattr(ns, "direct_only", False))
    if direct_input_mode == DIRECT_INPUT_MODE_CAPTION:
        if not direct_only:
            raise ValueError("direct_input_mode=caption requires --direct-only")
        if direct_evidence_mode != DIRECT_EVIDENCE_MODE_NONE:
            raise ValueError("direct_input_mode=caption cannot be combined with direct evidence hints")
    agent_tool_profile = _normalize_agent_tool_profile(
        str(getattr(ns, "agent_tool_profile", FULL_AGENT_TOOL_PROFILE) or FULL_AGENT_TOOL_PROFILE)
    )
    if not direct_only:
        _validate_agent_tool_profile_for_image_mode(agent_tool_profile, agent_image_mode)
    candidates = _candidate_qa_paths(candidates_dir)
    progress(f"batch: found {len(candidates)} candidate QA files in {candidates_dir}")
    summary: list[dict[str, Any]] = []
    for index, qa_json in enumerate(candidates, start=1):
        task = load_task_view(qa_json)
        candidate_id = str(getattr(task, "candidate_id", "") or "").strip() or qa_json.parent.name or "root"
        progress(f"candidate {index}/{len(candidates)} {candidate_id}: loading task")
        question_prefix = ""
        direct_evidence_hints = (
            _direct_evidence_hint_rows(task) if direct_evidence_mode == DIRECT_EVIDENCE_MODE_HINT else []
        )
        direct_caption_references = (
            _reference_caption_rows(task) if direct_input_mode == DIRECT_INPUT_MODE_CAPTION else []
        )
        record: dict[str, Any] = {
            "candidate_id": candidate_id,
            "qa_json": str(qa_json),
            "question": task.question,
            "effective_question": task.question,
            "research_oriented_system_prompt": True,
            "model": ns.model,
            "base_url": ns.base_url,
            "agent_only": bool(getattr(ns, "agent_only", False)),
            "direct_only": bool(getattr(ns, "direct_only", False)),
            "agent_mode": str(getattr(ns, "agent_mode", "tool-only") or "tool-only"),
            "agent_image_mode": agent_image_mode,
            "enable_caption_tool": bool(getattr(ns, "enable_caption_tool", False)),
            "agent_tool_profile": agent_tool_profile,
            "direct_evidence_mode": direct_evidence_mode,
            "direct_input_mode": direct_input_mode,
            "direct_reference_media_attached": (
                direct_input_mode == DIRECT_INPUT_MODE_VISION and bool(_reference_media_entries(task))
            ),
            "direct_caption_count": len(direct_caption_references),
            "direct_caption_references": direct_caption_references,
            "direct_evidence_hints": direct_evidence_hints,
        }
        if bool(getattr(ns, "agent_only", False)):
            record["direct_skipped"] = True
            progress(f"candidate {index}/{len(candidates)} {candidate_id}: skipping direct answer")
        else:
            try:
                progress(f"candidate {index}/{len(candidates)} {candidate_id}: starting direct answer")
                direct_result = run_direct_answer(
                    client,
                    task,
                    question_prefix=question_prefix,
                    direct_evidence_mode=direct_evidence_mode,
                    direct_input_mode=direct_input_mode,
                    progress=progress,
                )
                record["direct_answer"] = direct_result["answer"]
                record["direct_token_usage"] = direct_result["token_usage"]
                if "direct_raw_model_response" in direct_result:
                    record["direct_raw_model_response"] = direct_result["direct_raw_model_response"]
                if "direct_reasoning_trace" in direct_result:
                    record["direct_reasoning_trace"] = direct_result["direct_reasoning_trace"]
                progress(f"candidate {index}/{len(candidates)} {candidate_id}: direct answer completed")
            except Exception as exc:
                record["direct_error"] = f"{type(exc).__name__}: {exc}"
                record["direct_token_usage"] = empty_token_usage_summary()
                progress(f"candidate {index}/{len(candidates)} {candidate_id}: direct answer failed ({record['direct_error']})")
        if record.get("direct_skipped"):
            record["direct_token_usage"] = empty_token_usage_summary()
        if bool(getattr(ns, "direct_only", False)):
            record["agentic_skipped"] = True
            record["agentic"] = {"token_usage": empty_token_usage_summary()}
            progress(f"candidate {index}/{len(candidates)} {candidate_id}: skipping agentic answer (direct-only)")
        else:
            try:
                progress(f"candidate {index}/{len(candidates)} {candidate_id}: starting agentic answer")
                record["agentic"] = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=out_dir / candidate_id / "agentic_run",
                    max_agent_turns=ns.max_agent_turns,
                    search_result_count=ns.search_result_count,
                    fetch_max_chars=ns.fetch_max_chars,
                    agent_mode=record["agent_mode"],
                    agent_image_mode=record["agent_image_mode"],
                    enable_caption_tool=record["enable_caption_tool"],
                    agent_tool_profile=record["agent_tool_profile"],
                    question_prefix=question_prefix,
                    progress=progress,
                )
                progress(f"candidate {index}/{len(candidates)} {candidate_id}: agentic answer completed")
            except Exception as exc:
                record["agentic_error"] = f"{type(exc).__name__}: {exc}"
                record["agentic"] = {"token_usage": empty_token_usage_summary()}
                progress(f"candidate {index}/{len(candidates)} {candidate_id}: agentic answer failed ({record['agentic_error']})")
        record["token_usage"] = {
            "direct": record.get("direct_token_usage") or empty_token_usage_summary(),
            "agentic": ((record.get("agentic") or {}).get("token_usage") if isinstance(record.get("agentic"), dict) else None)
            or empty_token_usage_summary(),
        }
        record["token_usage"]["overall"] = merge_token_usage_summaries(
            [record["token_usage"]["direct"], record["token_usage"]["agentic"]]
        )
        agentic_result = record.get("agentic") if isinstance(record.get("agentic"), dict) else {}
        agentic_run_dir = Path(str(agentic_result.get("run_dir") or out_dir / candidate_id / "agentic_run"))
        trajectory_path_value = agentic_result.get("trajectory_path") or str(agentic_run_dir / QAOperationEnvironment.TRAJECTORY_FILE)
        trajectory_json_path_value = agentic_result.get("trajectory_json_path") or str(Path(trajectory_path_value).with_suffix(".json"))
        record["trajectory_path"] = str(Path(str(trajectory_path_value)))
        record["trajectory_json_path"] = str(Path(str(trajectory_json_path_value)))
        output_path = _run_output_path(out_dir, candidate_id, structured_output=structured_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        progress(f"candidate {index}/{len(candidates)} {candidate_id}: writing {output_path}")
        output_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        summary.append({"candidate_id": candidate_id, "qa_json": str(qa_json), "output": str(output_path)})
    summary_payload = {"outputs": summary}
    summary_path = out_dir / "summary.json"
    progress(f"batch: writing summary {summary_path}")
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    progress("batch: completed")
    return summary_payload


__all__ = ["run_batch"]
