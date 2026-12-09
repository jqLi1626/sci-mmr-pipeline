"""Schemas and validation helpers for the QA runtime package."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .media import normalize_bbox


@dataclass(frozen=True)
class TaskStep:
    step_id: int
    step_kind: str
    derived_node_id: str
    derived_statement: str
    source_reference_ids: list[str] = field(default_factory=list)
    dependency_step_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskView:
    task_id: str
    source_path: str
    base_dir: str
    article_id: str
    discipline: str
    prompt_profile: str
    candidate_id: str
    question: str
    question_prefix: str
    selected_reference_ids: list[str]
    reference_nodes: dict[str, dict[str, Any]]
    evidence_steps: list[TaskStep]
    claim_steps: list[TaskStep]
    final_step: TaskStep | None
    subgraph: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence_steps"] = [step.to_dict() for step in self.evidence_steps]
        data["claim_steps"] = [step.to_dict() for step in self.claim_steps]
        data["final_step"] = self.final_step.to_dict() if self.final_step is not None else None
        return data


@dataclass
class AgentState:
    task_id: str
    source_path: str
    candidate_id: str
    article_id: str
    discipline: str
    status: str = "in_progress"
    turn_index: int = 0
    model_turn_count: int = 0
    env_action_count: int = 0
    successful_env_action_count: int = 0
    failed_env_action_count: int = 0
    invalid_model_output_count: int = 0
    invalid_visible_action_count: int = 0
    max_successful_env_actions: int | None = None
    search_counter: int = 0
    fetch_counter: int = 0
    crop_counter: int = 0
    latest_search_results: list[dict[str, Any]] = field(default_factory=list)
    search_history: list[dict[str, Any]] = field(default_factory=list)
    fetch_history: list[dict[str, Any]] = field(default_factory=list)
    crop_history: list[dict[str, Any]] = field(default_factory=list)
    final_answer: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentAction:
    action_type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SearchAction(AgentAction):
    reasoning: str = ""
    query: str = ""


@dataclass(frozen=True)
class FetchPageAction(AgentAction):
    reasoning: str = ""
    url: str = ""
    purpose: str = ""


@dataclass(frozen=True)
class CropImageAction(AgentAction):
    reasoning: str = ""
    ref_id: str = ""
    bbox: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class SubmitFinalAnswerAction(AgentAction):
    text: str = ""


@dataclass
class AgentObservation:
    ok: bool
    action_type: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def state_summary(state: AgentState) -> dict[str, Any]:
    return {
        "task_id": state.task_id,
        "status": state.status,
        "turn_index": state.turn_index,
        "model_turn_count": state.model_turn_count,
        "env_action_count": state.env_action_count,
        "successful_env_action_count": state.successful_env_action_count,
        "failed_env_action_count": state.failed_env_action_count,
        "invalid_model_output_count": state.invalid_model_output_count,
        "invalid_visible_action_count": state.invalid_visible_action_count,
        "max_successful_env_actions": state.max_successful_env_actions,
        "search_count": len(state.search_history),
        "fetch_count": len(state.fetch_history),
        "crop_count": len(state.crop_history),
        "has_final_answer": state.final_answer is not None,
    }


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = str(payload.get(key) or "").strip()
    if not value:
        raise ValueError(f"{key} is required")
    return value


def _optional_string(payload: dict[str, Any], key: str) -> str:
    return str(payload.get(key) or "").strip()


def _reasoning_field(payload: dict[str, Any]) -> str:
    """Extract reasoning from payload, compatible with old `reasoning_brief` and `purpose` fields."""
    for key in ("reasoning", "reasoning_brief", "purpose"):
        value = _optional_string(payload, key)
        if value:
            return value
    return ""


def _common_action_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "action_type": _required_string(payload, "action_type"),
    }


def parse_action(payload: dict[str, Any]) -> AgentAction:
    if not isinstance(payload, dict):
        raise ValueError("action payload must be a JSON object")
    common = _common_action_fields(payload)
    action_type = common["action_type"]
    if action_type == "search":
        return SearchAction(
            **common,
            reasoning=_reasoning_field(payload),
            query=_required_string(payload, "query"),
        )
    if action_type == "fetch_page":
        reasoning = _reasoning_field(payload)
        if not reasoning:
            raise ValueError("reasoning is required")
        return FetchPageAction(
            **common,
            reasoning=reasoning,
            url=_required_string(payload, "url"),
            purpose=_optional_string(payload, "purpose"),
        )
    if action_type == "crop_image":
        return CropImageAction(
            **common,
            reasoning=_reasoning_field(payload),
            ref_id=_required_string(payload, "ref_id"),
            bbox=normalize_bbox(payload.get("bbox")),
        )
    if action_type in ("submit_final_answer", "finish"):
        return SubmitFinalAnswerAction(**common, text=_required_string(payload, "text"))
    raise ValueError(f"unsupported action_type: {action_type}")


def state_from_dict(payload: dict[str, Any]) -> AgentState:
    allowed_keys = set(AgentState.__dataclass_fields__.keys())
    normalized = {key: value for key, value in payload.items() if key in allowed_keys}
    return AgentState(**normalized)


__all__ = [
    "AgentAction",
    "AgentObservation",
    "AgentState",
    "CropImageAction",
    "FetchPageAction",
    "SearchAction",
    "SubmitFinalAnswerAction",
    "TaskStep",
    "TaskView",
    "parse_action",
    "state_from_dict",
    "state_summary",
]
