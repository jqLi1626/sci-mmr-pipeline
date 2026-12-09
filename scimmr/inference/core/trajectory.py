"""Trajectory persistence for QA operation runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import AgentObservation, AgentState, state_summary


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def trajectory_json_path(trajectory_path: Path) -> Path:
    return trajectory_path.with_suffix(".json")


def _write_pretty_trajectory_json(trajectory_path: Path) -> None:
    rows = load_trajectory(trajectory_path)
    trajectory_json_path(trajectory_path).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def append_trajectory_event(
    trajectory_path: Path,
    *,
    turn_index: int,
    action: dict[str, Any] | None,
    observation: AgentObservation | dict[str, Any] | None,
    state: AgentState | None = None,
    state_summary_override: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    event: dict[str, Any] = {
        "turn_index": turn_index,
        "timestamp": utc_now_iso(),
        "state_summary": state_summary_override if state_summary_override is not None else _safe_state_summary(state),
    }
    if action is not None:
        event["action"] = action
    if observation is not None:
        event["observation"] = observation.to_dict() if isinstance(observation, AgentObservation) else observation
    if extra:
        event.update(extra)
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    with trajectory_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    _write_pretty_trajectory_json(trajectory_path)


def load_trajectory(trajectory_path: Path) -> list[dict[str, Any]]:
    if not trajectory_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in trajectory_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rows.append(json.loads(stripped))
    return rows


def _safe_count(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(value)
    except TypeError:
        return 0


def _safe_state_summary(state: AgentState | Any | None) -> dict[str, Any]:
    if state is None:
        return {}
    try:
        return state_summary(state)
    except AttributeError:
        final_answer = getattr(state, "final_answer", None)
        return {
            "task_id": getattr(state, "task_id", ""),
            "status": getattr(state, "status", ""),
            "turn_index": getattr(state, "turn_index", 0),
            "model_turn_count": getattr(state, "model_turn_count", 0),
            "env_action_count": getattr(state, "env_action_count", 0),
            "successful_env_action_count": getattr(state, "successful_env_action_count", 0),
            "failed_env_action_count": getattr(state, "failed_env_action_count", 0),
            "invalid_model_output_count": getattr(state, "invalid_model_output_count", 0),
            "invalid_visible_action_count": getattr(state, "invalid_visible_action_count", 0),
            "max_successful_env_actions": getattr(state, "max_successful_env_actions", None),
            "search_count": _safe_count(getattr(state, "search_history", None)),
            "fetch_count": _safe_count(getattr(state, "fetch_history", None)),
            "crop_count": _safe_count(getattr(state, "crop_history", None)),
            "has_final_answer": final_answer is not None,
        }


def _interaction_stats(state: AgentState) -> dict[str, Any]:
    return {
        "model_turn_count": state.model_turn_count,
        "env_action_count": state.env_action_count,
        "successful_env_action_count": state.successful_env_action_count,
        "failed_env_action_count": state.failed_env_action_count,
        "invalid_model_output_count": state.invalid_model_output_count,
        "invalid_visible_action_count": state.invalid_visible_action_count,
        "max_successful_env_actions": state.max_successful_env_actions,
        "search_query_count": len(state.search_history),
        "fetch_page_count": len(state.fetch_history),
        "crop_count": len(state.crop_history),
        "has_final_answer": state.final_answer is not None,
    }


def build_run_summary(state: AgentState) -> dict[str, Any]:
    return {
        "task_id": state.task_id,
        "source_path": state.source_path,
        "candidate_id": state.candidate_id,
        "article_id": state.article_id,
        "discipline": state.discipline,
        "status": state.status,
        "turn_index": state.turn_index,
        "model_turn_count": state.model_turn_count,
        "env_action_count": state.env_action_count,
        "successful_env_action_count": state.successful_env_action_count,
        "failed_env_action_count": state.failed_env_action_count,
        "invalid_model_output_count": state.invalid_model_output_count,
        "invalid_visible_action_count": state.invalid_visible_action_count,
        "max_successful_env_actions": state.max_successful_env_actions,
        "interaction_stats": _interaction_stats(state),
        "search_history": state.search_history,
        "fetch_history": state.fetch_history,
        "crop_history": state.crop_history,
        "final_answer": state.final_answer,
    }


__all__ = ["append_trajectory_event", "build_run_summary", "load_trajectory"]
