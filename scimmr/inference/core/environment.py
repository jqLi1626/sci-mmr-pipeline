"""Runtime environment and state machine for QA runtime actions."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .media import crop_image_to_path, resolve_reference_media_paths, sanitize_filename_part

from .compression import (
    PageCompressionContext,
    PageCompressionProviderError,
    PageTextCompressor,
)
from .qa_loader import load_task_view
from .schemas import (
    AgentAction,
    AgentObservation,
    AgentState,
    CropImageAction,
    FetchPageAction,
    SearchAction,
    SubmitFinalAnswerAction,
    TaskStep,
    TaskView,
    parse_action,
    state_from_dict,
)
from .search import (
    PageFetchProvider,
    PageFetchProviderError,
    SearchProvider,
    SearchProviderError,
    default_page_fetch_provider,
    default_search_provider,
)
from .trajectory import append_trajectory_event, build_run_summary, load_trajectory


def _effective_task_question(task: TaskView) -> str:
    prefix = str(task.question_prefix or "").strip()
    if prefix:
        return f"{prefix}\n\n{task.question}"
    return task.question


class QAOperationEnvironment:
    TASK_FILE = "task.json"
    STATE_FILE = "agent_state.json"
    TRAJECTORY_FILE = "trajectory.jsonl"
    SUMMARY_FILE = "run_summary.json"
    CROP_DIR = "crops"

    def __init__(
        self,
        run_dir: str | Path,
        *,
        search_provider: SearchProvider | None = None,
        page_fetch_provider: PageFetchProvider | None = None,
        page_text_compressor: PageTextCompressor | None = None,
        search_result_count: int = 10,
        fetch_max_chars: int = 12000,
    ):
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.search_provider = search_provider or default_search_provider()
        self.page_fetch_provider = page_fetch_provider or default_page_fetch_provider()
        self.page_text_compressor = page_text_compressor
        self.search_result_count = max(1, int(search_result_count))
        self.fetch_max_chars = max(1, int(fetch_max_chars))

    @property
    def task_path(self) -> Path:
        return self.run_dir / self.TASK_FILE

    @property
    def state_path(self) -> Path:
        return self.run_dir / self.STATE_FILE

    @property
    def trajectory_path(self) -> Path:
        return self.run_dir / self.TRAJECTORY_FILE

    @property
    def summary_path(self) -> Path:
        return self.run_dir / self.SUMMARY_FILE

    @property
    def crop_dir(self) -> Path:
        return self.run_dir / self.CROP_DIR

    def initialize_run(
        self,
        qa_json_path: str | Path,
        *,
        candidate_id: str | None = None,
        question_prefix: str = "",
        max_successful_env_actions: int | None = None,
    ) -> dict[str, Any]:
        task = load_task_view(qa_json_path, candidate_id=candidate_id)
        task = TaskView(
            task_id=task.task_id,
            source_path=task.source_path,
            base_dir=task.base_dir,
            article_id=task.article_id,
            discipline=task.discipline,
            prompt_profile=task.prompt_profile,
            candidate_id=task.candidate_id,
            question=task.question,
            question_prefix=str(question_prefix or "").strip(),
            selected_reference_ids=task.selected_reference_ids,
            reference_nodes=task.reference_nodes,
            evidence_steps=task.evidence_steps,
            claim_steps=task.claim_steps,
            final_step=task.final_step,
            subgraph=task.subgraph,
        )
        state = AgentState(
            task_id=task.task_id,
            source_path=task.source_path,
            candidate_id=task.candidate_id,
            article_id=task.article_id,
            discipline=task.discipline,
            max_successful_env_actions=max_successful_env_actions,
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.task_path.write_text(json.dumps(task.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self._write_state(state)
        self._write_summary(state)
        if not self.trajectory_path.exists():
            self.trajectory_path.write_text("", encoding="utf-8")
        return {
            "run_dir": str(self.run_dir),
            "task": task.to_dict(),
            "state": state.to_dict(),
        }

    def replay(self) -> dict[str, Any]:
        state = self._read_state()
        return {
            "run_dir": str(self.run_dir),
            "state": state.to_dict(),
            "trajectory": load_trajectory(self.trajectory_path),
            "summary": build_run_summary(state),
        }

    def run_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        task = self._read_task()
        state = self._read_state()
        previous_state = deepcopy(state)
        state.env_action_count += 1
        try:
            action = parse_action(payload)
        except ValueError as exc:
            state.turn_index = state.env_action_count
            state.failed_env_action_count += 1
            observation = AgentObservation(
                ok=False,
                action_type=str(payload.get("action_type") or ""),
                message="invalid action payload",
                error_code="invalid_action",
                error_message=str(exc),
                data={},
            )
            self._persist_turn(state, action_payload=payload, observation=observation)
            return {"observation": observation.to_dict(), "state": previous_state.to_dict()}

        observation = self._dispatch(task, state, action)
        state.turn_index = state.env_action_count
        if observation.ok:
            state.successful_env_action_count += 1
        else:
            state.failed_env_action_count += 1
        self._persist_turn(state, action_payload=action.to_dict(), observation=observation)
        return {"observation": observation.to_dict(), "state": state.to_dict()}

    def finalize_run(
        self,
        *,
        model_turn_count: int | None = None,
        invalid_model_output_count: int | None = None,
        invalid_visible_action_count: int | None = None,
        status: str | None = None,
        max_successful_env_actions: int | None = None,
    ) -> dict[str, Any]:
        state = self._read_state()
        if model_turn_count is not None:
            state.model_turn_count = max(0, int(model_turn_count))
        if invalid_model_output_count is not None:
            state.invalid_model_output_count = max(0, int(invalid_model_output_count))
        if invalid_visible_action_count is not None:
            state.invalid_visible_action_count = max(0, int(invalid_visible_action_count))
        if max_successful_env_actions is not None:
            state.max_successful_env_actions = max(0, int(max_successful_env_actions))
        if status and state.status != "completed":
            state.status = status
        self._write_state(state)
        self._write_summary(state)
        return state.to_dict()

    def _persist_turn(self, state: AgentState, *, action_payload: dict[str, Any], observation: AgentObservation) -> None:
        self._write_state(state)
        self._write_summary(state)
        append_trajectory_event(
            self.trajectory_path,
            turn_index=state.turn_index,
            action=action_payload,
            observation=observation,
            state=state,
        )

    def _read_task(self) -> TaskView:
        payload = json.loads(self.task_path.read_text(encoding="utf-8"))
        evidence_steps = [
            TaskStep(
                step_id=int(item.get("step_id")),
                step_kind=str(item.get("step_kind") or ""),
                derived_node_id=str(item.get("derived_node_id") or ""),
                derived_statement=str(item.get("derived_statement") or ""),
                source_reference_ids=[str(value) for value in item.get("source_reference_ids") or []],
                dependency_step_ids=[int(value) for value in item.get("dependency_step_ids") or []],
            )
            for item in payload.get("evidence_steps") or []
            if isinstance(item, dict)
        ]
        claim_steps = [
            TaskStep(
                step_id=int(item.get("step_id")),
                step_kind=str(item.get("step_kind") or ""),
                derived_node_id=str(item.get("derived_node_id") or ""),
                derived_statement=str(item.get("derived_statement") or ""),
                source_reference_ids=[str(value) for value in item.get("source_reference_ids") or []],
                dependency_step_ids=[int(value) for value in item.get("dependency_step_ids") or []],
            )
            for item in payload.get("claim_steps") or []
            if isinstance(item, dict)
        ]
        final_step_data = payload.get("final_step")
        final_step = None
        if isinstance(final_step_data, dict):
            final_step = TaskStep(
                step_id=int(final_step_data.get("step_id")),
                step_kind=str(final_step_data.get("step_kind") or ""),
                derived_node_id=str(final_step_data.get("derived_node_id") or ""),
                derived_statement=str(final_step_data.get("derived_statement") or ""),
                source_reference_ids=[str(value) for value in final_step_data.get("source_reference_ids") or []],
                dependency_step_ids=[int(value) for value in final_step_data.get("dependency_step_ids") or []],
            )
        return TaskView(
            task_id=str(payload.get("task_id") or ""),
            source_path=str(payload.get("source_path") or ""),
            base_dir=str(payload.get("base_dir") or ""),
            article_id=str(payload.get("article_id") or ""),
            discipline=str(payload.get("discipline") or ""),
            prompt_profile=str(payload.get("prompt_profile") or ""),
            candidate_id=str(payload.get("candidate_id") or ""),
            question=str(payload.get("question") or ""),
            question_prefix=str(payload.get("question_prefix") or "").strip(),
            selected_reference_ids=[str(item) for item in payload.get("selected_reference_ids") or []],
            reference_nodes={str(key): value for key, value in (payload.get("reference_nodes") or {}).items() if isinstance(value, dict)},
            evidence_steps=evidence_steps,
            claim_steps=claim_steps,
            final_step=final_step,
            subgraph=dict(payload.get("subgraph") or {}),
        )

    def _read_state(self) -> AgentState:
        return state_from_dict(json.loads(self.state_path.read_text(encoding="utf-8")))

    def _write_state(self, state: AgentState) -> None:
        self.state_path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_summary(self, state: AgentState) -> None:
        self.summary_path.write_text(json.dumps(build_run_summary(state), ensure_ascii=False, indent=2), encoding="utf-8")

    def _dispatch(self, task: TaskView, state: AgentState, action: AgentAction) -> AgentObservation:
        if isinstance(action, SearchAction):
            return self._handle_search(task, state, action)
        if isinstance(action, FetchPageAction):
            return self._handle_fetch_page(task, state, action)
        if isinstance(action, CropImageAction):
            return self._handle_crop(task, state, action)
        if isinstance(action, SubmitFinalAnswerAction):
            return self._handle_submit_final_answer(task, state, action)
        return AgentObservation(ok=False, action_type=action.action_type, message="unsupported action", error_code="unsupported_action")

    def _action_context(self, action: AgentAction) -> dict[str, Any]:
        return {}

    def _handle_search(self, task: TaskView, state: AgentState, action: SearchAction) -> AgentObservation:
        search_policy = _build_external_search_policy(task)
        blocked_terms = _current_paper_query_terms(action.query, search_policy)
        if blocked_terms:
            return AgentObservation(
                ok=False,
                action_type=action.action_type,
                message="search query appears to target the current paper",
                error_code="blocked_current_paper_query",
                error_message=(
                    "query must not contain the current paper id, DOI, arXiv id, or other direct current-paper locator; "
                    "search external context from visible methods, metrics, terms, benchmarks, or experimental settings instead"
                ),
                data={"query": action.query, "blocked_terms": blocked_terms},
            )
        try:
            results = self.search_provider.search(action.query, top_k=self.search_result_count)
        except SearchProviderError as exc:
            return AgentObservation(
                ok=False,
                action_type=action.action_type,
                message="search provider error",
                error_code=exc.code,
                error_message=exc.message,
                data={},
            )
        state.search_history.append(
            {
                "query": action.query,
                "result_ids": [],
            }
        )
        state.latest_search_results = []
        search_results: list[dict[str, Any]] = []
        blocked_results: list[dict[str, Any]] = []
        for item in results:
            row = item.to_dict()
            block_reason = _current_paper_result_reason(row, search_policy)
            if block_reason:
                blocked = dict(row)
                blocked["block_reason"] = block_reason
                blocked_results.append(blocked)
                continue
            state.search_counter += 1
            result_id = f"search_result_{state.search_counter:04d}"
            row["result_id"] = result_id
            search_results.append(row)
        state.latest_search_results = search_results
        state.search_history[-1]["result_ids"] = [row["result_id"] for row in search_results]
        state.search_history[-1]["results"] = search_results
        state.search_history[-1]["blocked_results"] = blocked_results
        return AgentObservation(
            ok=True,
            action_type=action.action_type,
            message=f"search returned {len(search_results)} external results and blocked {len(blocked_results)} current-paper results",
            data={
                "query": action.query,
                "results": search_results,
                "blocked_results": blocked_results,
            },
        )

    def _handle_fetch_page(self, task: TaskView, state: AgentState, action: FetchPageAction) -> AgentObservation:
        block_reason = _current_paper_url_reason(action.url, _build_external_search_policy(task))
        if block_reason:
            return AgentObservation(
                ok=False,
                action_type=action.action_type,
                message="page blocked because it appears to be the current paper or a mirror",
                data={"url": action.url, "block_reason": block_reason},
                error_code="blocked_current_paper_source",
                error_message=block_reason,
            )
        page = self._fetch_page_record(
            state,
            action.url,
            max_chars=self.fetch_max_chars,
            compression_context=self._compression_context_for_fetch(task, action),
        )
        ok = "error_code" not in page
        return AgentObservation(
            ok=ok,
            action_type=action.action_type,
            message="page fetched" if ok else "page fetch failed",
            data={"page": page},
            error_code=page.get("error_code"),
            error_message=page.get("error_message"),
        )

    def _fetch_page_record(
        self,
        state: AgentState,
        url: str,
        *,
        max_chars: int,
        compression_context: PageCompressionContext | None = None,
    ) -> dict[str, Any]:
        state.fetch_counter += 1
        page_id = f"fetched_page_{state.fetch_counter:04d}"
        record: dict[str, Any] = {
            "page_id": page_id,
            "url": url,
        }
        try:
            fetched = self.page_fetch_provider.fetch(url, max_chars=max_chars)
            record.update(fetched.to_dict())
            compression = self._compress_fetched_page(
                fetched,
                target_chars=max_chars,
                context=compression_context,
            )
            if compression is not None:
                record["text"] = compression["text"]
                record["compression"] = compression["meta"]
        except PageFetchProviderError as exc:
            record.update({"error_code": exc.code, "error_message": exc.message})
        state.fetch_history.append(record)
        return record

    def _compress_fetched_page(
        self,
        page: Any,
        *,
        target_chars: int,
        context: PageCompressionContext | None = None,
    ) -> dict[str, Any] | None:
        if self.page_text_compressor is None:
            return None
        try:
            compressed = self.page_text_compressor.compress(page, target_chars=target_chars, context=context)
        except PageCompressionProviderError as exc:
            return {
                "text": page.text,
                "meta": {
                    "applied": False,
                    "error_code": exc.code,
                    "error_message": exc.message,
                    "original_char_count": len(page.text),
                    "target_char_count": target_chars,
                },
            }
        return {"text": compressed.text, "meta": compressed.to_dict()}

    def _compression_context_for_search_result(
        self,
        task: TaskView,
        action: SearchAction,
        result: dict[str, Any],
    ) -> PageCompressionContext:
        return PageCompressionContext(
            task_question=_effective_task_question(task),
            action_type=action.action_type,
            search_query=action.query,
            search_result_title=str(result.get("title") or "").strip(),
            search_result_snippet=str(result.get("snippet") or "").strip(),
        )

    def _compression_context_for_fetch(
        self,
        task: TaskView,
        action: FetchPageAction,
    ) -> PageCompressionContext:
        return PageCompressionContext(
            task_question=_effective_task_question(task),
            action_type=action.action_type,
            fetch_goal=action.reasoning or action.purpose,
        )

    def _handle_crop(self, task: TaskView, state: AgentState, action: CropImageAction) -> AgentObservation:
        node = task.reference_nodes.get(action.ref_id)
        if node is None:
            return AgentObservation(
                ok=False,
                action_type=action.action_type,
                message="unknown reference",
                error_code="unknown_reference",
                error_message=f"ref_id {action.ref_id!r} is not in the task subgraph",
                data=self._action_context(action),
            )
        media_paths = resolve_reference_media_paths(node, base_dir=Path(task.base_dir))
        source_path = next((path for path in media_paths if path.is_file()), None)
        if source_path is None:
            return AgentObservation(
                ok=False,
                action_type=action.action_type,
                message="reference image missing",
                error_code="missing_reference_media",
                error_message=f"no readable image found for ref_id {action.ref_id!r}",
                data=self._action_context(action),
            )
        state.crop_counter += 1
        output_path = self.crop_dir / f"crop_{state.crop_counter:04d}_{sanitize_filename_part(action.ref_id)}.png"
        crop_meta = crop_image_to_path(source_path, bbox=action.bbox, output_path=output_path)
        crop_meta.update({"crop_id": f"crop_{state.crop_counter:04d}", "ref_id": action.ref_id})
        state.crop_history.append(crop_meta)
        return AgentObservation(
            ok=True,
            action_type=action.action_type,
            message="image cropped successfully",
            data=crop_meta,
        )

    def _handle_submit_final_answer(self, task: TaskView, state: AgentState, action: SubmitFinalAnswerAction) -> AgentObservation:
        if state.final_answer is not None:
            return AgentObservation(
                ok=False,
                action_type=action.action_type,
                message="final answer already submitted",
                error_code="already_completed",
                error_message="this run already has a final answer",
                data=self._action_context(action),
            )
        state.final_answer = {
            "final_answer_id": "final_answer_0001",
            "text": action.text,
            "target_final_node_id": task.final_step.derived_node_id if task.final_step is not None else "",
        }
        state.status = "completed"
        return AgentObservation(
            ok=True,
            action_type=action.action_type,
            message="final answer submitted",
            data=state.final_answer,
        )


def _node_attributes(node: dict[str, Any]) -> dict[str, Any]:
    attrs = node.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _build_external_search_policy(task: TaskView) -> dict[str, Any]:
    article_id = str(task.article_id or "").strip()
    terms = {article_id}
    if article_id:
        terms.add(re.sub(r"v\d+$", "", article_id))
        if "_" in article_id:
            terms.add(article_id.replace("_", "/"))
    for node in task.reference_nodes.values():
        attrs = _node_attributes(node)
        for value in (
            attrs.get("doi"),
            attrs.get("arxiv_id"),
            attrs.get("paper_id"),
            node.get("doi"),
            node.get("arxiv_id"),
            node.get("paper_id"),
        ):
            text = str(value or "").strip()
            if text:
                terms.add(text)
    normalized_terms = {term.strip().strip("/").lower() for term in terms if str(term or "").strip()}
    return {
        "article_id": article_id,
        "terms": normalized_terms,
    }


def _current_paper_query_terms(query: str, policy: dict[str, Any]) -> list[str]:
    text = str(query or "").lower()
    blocked: list[str] = []
    for term in sorted(policy.get("terms") or [], key=len, reverse=True):
        if not term:
            continue
        if term in text:
            blocked.append(term)
    blocked.extend(match.group(0) for match in re.finditer(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", text))
    blocked.extend(match.group(0) for match in re.finditer(r"\barxiv\s*:\s*\d{4}\.\d{4,5}(v\d+)?\b", text, flags=re.IGNORECASE))
    blocked.extend(match.group(0) for match in re.finditer(r"\b\d{4}\.\d{4,5}(v\d+)?\b", text, flags=re.IGNORECASE))
    deduped: list[str] = []
    seen: set[str] = set()
    for term in blocked:
        if term not in seen:
            deduped.append(term)
            seen.add(term)
    return deduped


def _host_matches(host: str, blocked_host: str) -> bool:
    return host == blocked_host or host.endswith("." + blocked_host)


def _current_paper_url_reason(url: str, policy: dict[str, Any]) -> str:
    text = str(url or "").strip().lower()
    if not text:
        return ""
    parsed = urlparse(text)
    host = (parsed.netloc or "").removeprefix("www.")
    path = parsed.path or ""
    for term in policy.get("terms") or []:
        if term and term in text:
            return f"contains current paper identifier {term!r}"
    if _host_matches(host, "researchgate.net") and ("publication" in path or "figure" in path):
        return "researchgate paper or figure page without external context"
    if _host_matches(host, "huggingface.co") and "papers" in path:
        return "paper index page without external context"
    if _host_matches(host, "scribd.com"):
        return "document mirror page without external context"
    return ""


def _current_paper_result_reason(result: dict[str, Any], policy: dict[str, Any]) -> str:
    combined = " ".join(str(result.get(key) or "") for key in ("title", "url", "snippet")).lower()
    for term in policy.get("terms") or []:
        if term and term in combined:
            return f"contains current paper identifier {term!r}"
    return _current_paper_url_reason(str(result.get("url") or ""), policy)


__all__ = ["QAOperationEnvironment"]
