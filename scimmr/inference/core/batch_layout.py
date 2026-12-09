"""Run/evaluation batch path discovery and output layout helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from scimmr.construction.shared.article_dir_names import build_article_dirname, extract_article_id_from_dirname

_SAFE_BATCH_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")

@dataclass(frozen=True)
class QAArticleTarget:
    discipline: str
    article: str
    article_dir: Path


@dataclass(frozen=True)
class RunArticleTarget:
    discipline: str
    article: str
    article_dir: Path


@dataclass(frozen=True)
class RunBatchIdentity:
    model: str
    mode: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_output_root() -> Path:
    return _repo_root() / "data" / "output"


def repo_root_from_output_root() -> Path:
    return default_output_root().resolve().parents[1]


def normalize_discipline(discipline: str) -> str:
    cleaned = str(discipline or "").strip().lower()
    if not cleaned:
        raise ValueError("empty discipline")
    return cleaned


def normalize_article_name(name: str) -> str:
    trimmed = extract_article_id_from_dirname(str(name or "").strip())
    if trimmed.endswith("_parsed"):
        return trimmed[:-7]
    return trimmed


def read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def timestamp_dir_name(now: datetime | None = None) -> str:
    current = now or datetime.now()
    return current.strftime("%Y%m%d_%H%M%S")


def normalize_batch_label_part(text: str, *, fallback: str) -> str:
    cleaned = _SAFE_BATCH_NAME_RE.sub("_", str(text or "").strip()).strip("._")
    return cleaned or fallback


def canonical_model_name(model: str) -> str:
    cleaned = str(model or "").strip()
    if cleaned == "kimi-k2.7-code":
        return "kimi-k2.7"
    return cleaned


def normalize_agent_tool_profile(profile: str | None) -> str:
    value = str(profile or "full").strip() or "full"
    if value not in {"full", "crop-only"}:
        raise ValueError(f"unknown agent_tool_profile: {profile}")
    return value


def normalize_direct_evidence_mode(mode: str | None) -> str:
    value = str(mode or "none").strip().lower() or "none"
    if value not in {"none", "hint"}:
        raise ValueError(f"unknown direct_evidence_mode: {mode}")
    return value


def normalize_direct_input_mode(mode: str | None) -> str:
    value = str(mode or "vision").strip().lower() or "vision"
    if value not in {"vision", "caption"}:
        raise ValueError(f"unknown direct_input_mode: {mode}")
    return value


def run_mode_dir_name(
    *,
    agent_only: bool,
    direct_only: bool = False,
    agent_image_mode: str = "tool",
    enable_caption_tool: bool = False,
    agent_tool_profile: str = "full",
    direct_evidence_mode: str = "none",
    direct_input_mode: str = "vision",
) -> str:
    if direct_only:
        if normalize_direct_input_mode(direct_input_mode) == "caption":
            if normalize_direct_evidence_mode(direct_evidence_mode) != "none":
                raise ValueError("direct caption mode cannot be combined with direct evidence hints")
            return "direct_caption"
        if normalize_direct_evidence_mode(direct_evidence_mode) == "hint":
            return "direct_evidence_hint"
        return "direct"
    base = "agentic" if agent_only else "direct_agentic"
    if not agent_only and normalize_direct_evidence_mode(direct_evidence_mode) == "hint":
        base = f"{base}_evidence_hint"
    if normalize_agent_tool_profile(agent_tool_profile) == "crop-only":
        base = f"{base}_crop_only"
    if str(agent_image_mode or "tool") == "inline":
        return f"{base}_inline_images"
    if enable_caption_tool:
        return f"{base}_caption_tool"
    return base


def build_run_batch_name(
    model: str,
    *,
    agent_only: bool,
    direct_only: bool = False,
    agent_image_mode: str = "tool",
    enable_caption_tool: bool = False,
    agent_tool_profile: str = "full",
    direct_evidence_mode: str = "none",
    direct_input_mode: str = "vision",
    now: datetime | None = None,
) -> str:
    return "_".join(
        [
            normalize_batch_label_part(canonical_model_name(model), fallback="unknown_model"),
            run_mode_dir_name(
                agent_only=agent_only,
                direct_only=direct_only,
                agent_image_mode=agent_image_mode,
                enable_caption_tool=enable_caption_tool,
                agent_tool_profile=agent_tool_profile,
                direct_evidence_mode=direct_evidence_mode,
                direct_input_mode=direct_input_mode,
            ),
            timestamp_dir_name(now),
        ]
    )


def build_evaluation_batch_name(
    run_model: str,
    run_mode: str,
    judge_model: str,
    *,
    now: datetime | None = None,
) -> str:
    return "_".join(
        [
            normalize_batch_label_part(canonical_model_name(run_model), fallback="unknown_run_model"),
            normalize_batch_label_part(run_mode, fallback="unknown_mode"),
            normalize_batch_label_part(judge_model, fallback="no_judge"),
            timestamp_dir_name(now),
        ]
    )


def stage_batch_root(stage: str, *, now: datetime | None = None, batch_name: str | None = None) -> Path:
    normalized_stage = stage.strip()
    if normalized_stage not in {"run", "evaluation"}:
        raise ValueError(f"unsupported output stage: {stage!r}")
    resolved_batch_name = str(batch_name or "").strip() or timestamp_dir_name(now)
    return default_output_root() / normalized_stage / resolved_batch_name


def default_stage_output_dir(
    stage: str,
    discipline: str,
    article: str,
    *,
    now: datetime | None = None,
    batch_name: str | None = None,
) -> Path:
    normalized_stage = stage.strip()
    normalized_discipline = normalize_discipline(discipline)
    normalized_article = normalize_article_name(article)
    if normalized_stage not in {"run", "evaluation"}:
        raise ValueError(f"unsupported output stage: {stage!r}")
    if not normalized_article:
        raise ValueError("cannot build output directory for empty article")
    article_dirname = build_article_dirname(
        normalized_discipline,
        normalized_article,
        repo_root=repo_root_from_output_root(),
    )
    return stage_batch_root(normalized_stage, now=now, batch_name=batch_name) / normalized_discipline / article_dirname


def stage_layout_parts(path: Path, stage: str) -> tuple[str, str, str] | None:
    resolved = path.expanduser().resolve()
    try:
        rel = resolved.relative_to((default_output_root() / stage).resolve())
    except ValueError:
        return None
    if len(rel.parts) < 3:
        return None
    timestamp, discipline, article = rel.parts[:3]
    return timestamp, normalize_discipline(discipline), normalize_article_name(article)


def qa_article_dir_from_qa_json(qa_json: Path) -> Path:
    if qa_json.parent.name.startswith("candidate_"):
        return qa_json.parent.parent.resolve()
    return qa_json.parent.resolve()


def infer_qa_identity(qa_json: Path) -> tuple[str, str]:
    article_dir = qa_article_dir_from_qa_json(qa_json)
    data = read_json_dict(qa_json)
    discipline = str(data.get("discipline") or data.get("prompt_profile") or "").strip()
    article = normalize_article_name(str(data.get("article_id") or ""))
    layout = stage_layout_parts(article_dir, "qa")
    if not discipline and layout is not None:
        _, discipline, _ = layout
    if not article and layout is not None:
        _, _, article = layout
    if not article:
        article = normalize_article_name(article_dir.name)
    if not discipline:
        raise ValueError(f"cannot infer discipline for QA file: {qa_json}")
    return normalize_discipline(discipline), article


def discover_qa_article_targets(input_dir: Path) -> list[QAArticleTarget]:
    root = input_dir.expanduser().resolve()
    if not root.exists():
        raise ValueError(f"input-dir does not exist: {root}")
    if root.is_file():
        qa_json_paths = [root] if root.name == "multihop_qa_output.json" else []
    else:
        qa_json_paths = [path for path in root.rglob("multihop_qa_output.json") if path.is_file()]
    article_dirs: dict[Path, tuple[str, str]] = {}
    for qa_json in sorted(qa_json_paths):
        article_dir = qa_article_dir_from_qa_json(qa_json)
        if article_dir in article_dirs:
            continue
        discipline, article = infer_qa_identity(qa_json)
        article_dirs[article_dir] = (discipline, article)
    return [
        QAArticleTarget(discipline=discipline, article=article, article_dir=article_dir)
        for article_dir, (discipline, article) in sorted(
            article_dirs.items(),
            key=lambda item: (item[1][0], item[1][1], str(item[0])),
        )
    ]


def run_article_dir_from_record_path(path: Path) -> Path:
    if path.name == "run_record.json" and path.parent.name.startswith("candidate_"):
        return path.parent.parent.resolve()
    return path.parent.resolve()


def infer_run_target(record_path: Path) -> RunArticleTarget:
    article_dir = run_article_dir_from_record_path(record_path)
    layout = stage_layout_parts(article_dir, "run")
    record = read_json_dict(record_path)
    qa_json_path = Path(str(record.get("qa_json") or "")).expanduser()
    discipline = ""
    article = ""
    if qa_json_path.is_file():
        discipline, article = infer_qa_identity(qa_json_path)
    if layout is not None:
        _, layout_discipline, layout_article = layout
        discipline = discipline or layout_discipline
        article = article or layout_article
    if not discipline or not article:
        raise ValueError(f"cannot infer run target for record: {record_path}")
    return RunArticleTarget(discipline=discipline, article=article, article_dir=article_dir)


def discover_run_article_targets(input_dir: Path) -> list[RunArticleTarget]:
    root = input_dir.expanduser().resolve()
    if not root.exists():
        raise ValueError(f"input-dir does not exist: {root}")
    if root.is_file():
        candidate_records = [root] if root.name == "run_record.json" else []
        legacy_records = [root] if root.name.endswith("_answers.json") else []
    else:
        candidate_records = [path for path in root.rglob("run_record.json") if path.is_file()]
        legacy_records = [path for path in root.rglob("*_answers.json") if path.is_file()]
    record_paths = sorted({path.resolve() for path in [*candidate_records, *legacy_records]})
    targets: dict[Path, RunArticleTarget] = {}
    for path in record_paths:
        target = infer_run_target(path)
        targets[target.article_dir] = target
    return [
        targets[path]
        for path in sorted(targets, key=lambda item: (targets[item].discipline, targets[item].article, str(item)))
    ]


def infer_run_batch_identity(article_dir: Path) -> RunBatchIdentity:
    resolved_dir = article_dir.expanduser().resolve()
    record_paths = sorted(resolved_dir.glob("candidate_*/run_record.json"))
    if not record_paths:
        record_paths = sorted(resolved_dir.glob("*_answers.json"))
    models: list[str] = []
    saw_direct_only = False
    saw_direct_agentic = False
    saw_agentic_only = False
    saw_inline_images = False
    saw_caption_tool = False
    saw_crop_only = False
    saw_direct_evidence_hint = False
    saw_direct_caption = False
    for record_path in record_paths:
        record = read_json_dict(record_path)
        model = canonical_model_name(str(record.get("model") or "").strip())
        if model and model not in models:
            models.append(model)
        if str(record.get("agent_image_mode") or "tool") == "inline":
            saw_inline_images = True
        if bool(record.get("enable_caption_tool")):
            saw_caption_tool = True
        if normalize_agent_tool_profile(str(record.get("agent_tool_profile") or "full")) == "crop-only":
            saw_crop_only = True
        is_direct_only = bool(record.get("direct_only")) or bool(record.get("agentic_skipped"))
        if is_direct_only:
            saw_direct_only = True
            if normalize_direct_input_mode(str(record.get("direct_input_mode") or "vision")) == "caption":
                saw_direct_caption = True
            if normalize_direct_evidence_mode(str(record.get("direct_evidence_mode") or "none")) == "hint":
                saw_direct_evidence_hint = True
            continue
        if bool(record.get("agent_only")) or bool(record.get("direct_skipped")):
            saw_agentic_only = True
        else:
            saw_direct_agentic = True
            if normalize_direct_evidence_mode(str(record.get("direct_evidence_mode") or "none")) == "hint":
                saw_direct_evidence_hint = True
    if saw_direct_agentic:
        mode = run_mode_dir_name(
            agent_only=False,
            direct_evidence_mode="hint" if saw_direct_evidence_hint else "none",
            agent_image_mode="inline" if saw_inline_images else "tool",
            enable_caption_tool=saw_caption_tool,
            agent_tool_profile="crop-only" if saw_crop_only else "full",
        )
    elif saw_direct_only:
        mode = run_mode_dir_name(
            agent_only=False,
            direct_only=True,
            direct_evidence_mode="hint" if saw_direct_evidence_hint else "none",
            direct_input_mode="caption" if saw_direct_caption else "vision",
        )
    else:
        mode = run_mode_dir_name(
            agent_only=saw_agentic_only,
            agent_image_mode="inline" if saw_inline_images else "tool",
            enable_caption_tool=saw_caption_tool,
            agent_tool_profile="crop-only" if saw_crop_only else "full",
        )
    model = models[0] if models else "unknown_model"
    return RunBatchIdentity(model=model, mode=mode)


def write_stage_summary(batch_root: Path, *, stage: str, items: list[dict[str, Any]]) -> None:
    batch_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "batch_root": str(batch_root.resolve()),
        "items": items,
    }
    (batch_root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


__all__ = [
    "QAArticleTarget",
    "RunArticleTarget",
    "RunBatchIdentity",
    "build_evaluation_batch_name",
    "build_run_batch_name",
    "canonical_model_name",
    "default_output_root",
    "default_stage_output_dir",
    "discover_qa_article_targets",
    "discover_run_article_targets",
    "infer_qa_identity",
    "infer_run_batch_identity",
    "infer_run_target",
    "normalize_agent_tool_profile",
    "normalize_direct_input_mode",
    "normalize_batch_label_part",
    "normalize_article_name",
    "normalize_discipline",
    "qa_article_dir_from_qa_json",
    "read_json_dict",
    "run_mode_dir_name",
    "run_article_dir_from_record_path",
    "stage_batch_root",
    "stage_layout_parts",
    "timestamp_dir_name",
    "write_stage_summary",
]
