"""CLI: 从 content_list 抽取论点–论据图，并生成交互式 HTML。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from scimmr.construction.core.graph.extract import run_argument_extract
from scimmr.construction.core.qa.audit_mix import audit_mix_main
from scimmr.construction.core.qa.pipeline import run_pipeline
from scimmr.construction.core.viz.graph_html import resolve_default_graph_path, write_interactive_html
from scimmr.construction.manual_ref_bundle import (
    export_manual_reference_assignment_bundle,
    import_manual_reference_review_results,
    pack_manual_reference_review_results,
)
from scimmr.construction.benchmark_subfigure_review import run_benchmark_subfigure_review_server
from scimmr.construction.manual_ref_review import run_manual_reference_review_server
from scimmr.construction.title_override_review import run_title_override_review_server
from scimmr.construction.core.viz.qa_html import write_multihop_qa_html
from scimmr.construction.core.viz.trajectory_review_html import write_trajectory_rubric_review_html
from scimmr.construction.prompts.registry import resolve_discipline
from scimmr.construction.shared.article_dir_names import build_article_dirname, extract_article_id_from_dirname
from scimmr.construction.shared.config import TEXT_MODEL
from scimmr.construction.shared.manual_reference_candidates import serialize_manual_reference_media_path
from scimmr.construction.shared.reference_nodes import resolve_reference_media_paths

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("scimmr.construction.cli")


@dataclass(frozen=True)
class BatchArticleTarget:
    article: str


@dataclass(frozen=True)
class ExtractInputTarget:
    discipline: str
    article: str
    content_list: Path


@dataclass(frozen=True)
class GraphInputTarget:
    discipline: str
    article: str
    graph_path: Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_output_root() -> Path:
    return _repo_root() / "data" / "output"


def _repo_root_from_output_root() -> Path:
    return _default_output_root().resolve().parents[1]


def _paper_inputs_root() -> Path:
    return _repo_root() / "data" / "paper_inputs"


def _default_batch_list_path() -> Path:
    return Path(__file__).resolve().parents[1] / "batch_articles.txt"


def _normalize_input_article_name(name: str) -> str:
    trimmed = extract_article_id_from_dirname(name).strip()
    if trimmed.endswith("_parsed"):
        return trimmed[:-7]
    return trimmed


def _infer_input_discipline_article(content_list: Path) -> tuple[str, str]:
    root = _paper_inputs_root().resolve()
    path = content_list.expanduser().resolve()
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"content-list must be under {root}, got {path}"
        ) from exc

    parts = rel.parts
    if len(parts) < 2:
        raise ValueError(f"content-list path is too shallow under paper_inputs: {path}")

    discipline = parts[0].strip()
    if not discipline:
        raise ValueError(f"cannot infer discipline from content-list path: {path}")

    if len(parts) >= 3 and parts[1] == "output_results":
        article = _normalize_input_article_name(parts[2])
    else:
        article = _normalize_input_article_name(parts[1])

    if not article:
        raise ValueError(f"cannot infer article from content-list path: {path}")

    return discipline, article


def _timestamp_dir_name(now: datetime | None = None) -> str:
    current = now or datetime.now()
    return current.strftime("%Y%m%d_%H%M%S")


def _stage_batch_root(stage: str, *, now: datetime | None = None) -> Path:
    normalized_stage = stage.strip()
    if normalized_stage not in {"graph", "qa"}:
        raise ValueError(f"unsupported output stage: {stage!r}")
    return _default_output_root() / normalized_stage / _timestamp_dir_name(now)


def _default_stage_output_dir(
    stage: str,
    discipline: str,
    article: str,
    *,
    now: datetime | None = None,
) -> Path:
    normalized_stage = stage.strip()
    normalized_discipline = str(discipline or "").strip()
    normalized_article = _normalize_input_article_name(article)
    if normalized_stage not in {"graph", "qa"}:
        raise ValueError(f"unsupported output stage: {stage!r}")
    if not normalized_discipline:
        raise ValueError("cannot build output directory for empty discipline")
    if not normalized_article:
        raise ValueError("cannot build output directory for empty article")
    article_dirname = build_article_dirname(
        normalized_discipline,
        normalized_article,
        repo_root=_repo_root_from_output_root(),
    )
    return _stage_batch_root(normalized_stage, now=now) / normalized_discipline / article_dirname


def _default_graph_batch_root(discipline: str, batch_name: str) -> Path:
    return _default_output_root() / "graph" / batch_name / resolve_discipline(discipline)


def _default_qa_batch_root(discipline: str, batch_name: str) -> Path:
    return _default_output_root() / "qa" / batch_name / resolve_discipline(discipline)


def _default_extract_output_dir(article: str, content_list: Path, *, now: datetime | None = None) -> Path:
    discipline, inferred_article = _infer_input_discipline_article(content_list)
    normalized_article = _normalize_input_article_name(article)
    if inferred_article != normalized_article:
        raise ValueError(
            f"--article {article!r} does not match article inferred from content-list path {inferred_article!r}"
        )
    return _default_stage_output_dir("graph", discipline, inferred_article, now=now)


def _read_graph_article_id(graph_path: Path) -> str:
    if graph_path.is_file():
        try:
            data = json.loads(graph_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if isinstance(data, dict):
            article = str(data.get("article_id") or "").strip()
            if article:
                return _normalize_input_article_name(article)
    return _normalize_input_article_name(graph_path.parent.name)


def _default_qa_output_dir(graph_path: Path, discipline: str, *, now: datetime | None = None) -> Path:
    article = _read_graph_article_id(graph_path)
    return _default_stage_output_dir("qa", discipline, article, now=now)


def _resolve_graph_batch_root(discipline: str, graph_batch: str) -> Path:
    batch = str(graph_batch or "").strip()
    if not batch:
        raise ValueError("please pass --graph-batch")
    batch_path = Path(batch).expanduser()
    if batch_path.is_absolute() or len(batch_path.parts) > 1:
        return batch_path.resolve()
    return _default_output_root() / "graph" / batch / resolve_discipline(discipline)


def _graph_batch_article_dir(discipline: str, graph_batch: str, article: str) -> Path:
    return _resolve_graph_batch_root(discipline, graph_batch) / _normalize_input_article_name(article)


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _stage_layout_parts(path: Path, stage: str) -> tuple[str, str, str] | None:
    resolved = path.expanduser().resolve()
    try:
        rel = resolved.relative_to((_default_output_root() / stage).resolve())
    except ValueError:
        return None
    if len(rel.parts) < 3:
        return None
    timestamp, discipline, article = rel.parts[:3]
    return timestamp, resolve_discipline(discipline), _normalize_input_article_name(article)


def _fallback_article_from_content_list(path: Path) -> str:
    if path.parent.name == "vlm":
        return _normalize_input_article_name(path.parent.parent.name)
    if path.parent.parent.name == "output_results" and path.parent.name.endswith("_parsed"):
        return _normalize_input_article_name(path.parent.name[:-7])
    if path.parent.name.endswith("_parsed"):
        return _normalize_input_article_name(path.parent.name[:-7])
    return _normalize_input_article_name(path.parent.name)


def _content_list_priority(path: Path) -> int:
    if path.name == "content_list_v2.json" and path.parent.name == "vlm":
        return 1
    if path.name.endswith("_content_list_v2.json"):
        return 2
    if path.parent.parent.name == "output_results":
        return 4
    if path.parent.name.endswith("_parsed"):
        return 3
    if path.name == "content_list_v2.json":
        return 0
    return 9


def _infer_extract_target_from_content_list(path: Path, *, discipline_hint: str = "") -> ExtractInputTarget | None:
    try:
        discipline, article = _infer_input_discipline_article(path)
    except ValueError:
        if not str(discipline_hint or "").strip():
            return None
        discipline = resolve_discipline(discipline_hint)
        article = _fallback_article_from_content_list(path)
    return ExtractInputTarget(
        discipline=resolve_discipline(discipline),
        article=article,
        content_list=path.expanduser().resolve(),
    )


def _infer_graph_identity(graph_path: Path) -> tuple[str, str]:
    data = _read_json_dict(graph_path)
    discipline = str(data.get("discipline") or "").strip()
    article = _normalize_input_article_name(str(data.get("article_id") or ""))
    layout = _stage_layout_parts(graph_path.parent, "graph")
    if not discipline and layout is not None:
        _, discipline, _ = layout
    if not article and layout is not None:
        _, _, article = layout
    if not article:
        article = _normalize_input_article_name(graph_path.parent.name)
    if not discipline:
        raise ValueError(f"cannot infer discipline for graph: {graph_path}")
    return resolve_discipline(discipline), article


def _discover_extract_targets(input_dir: Path, *, discipline_hint: str = "") -> list[ExtractInputTarget]:
    root = input_dir.expanduser().resolve()
    if not root.exists():
        raise ValueError(f"input-dir does not exist: {root}")
    if root.is_file():
        candidate_paths = [root] if root.name.endswith("content_list_v2.json") else []
    else:
        candidate_paths = [path for path in root.rglob("*content_list_v2.json") if path.is_file()]
    best_by_key: dict[tuple[str, str], tuple[int, ExtractInputTarget]] = {}
    for path in candidate_paths:
        target = _infer_extract_target_from_content_list(path, discipline_hint=discipline_hint)
        if target is None:
            continue
        key = (target.discipline, target.article)
        rank = _content_list_priority(target.content_list)
        current = best_by_key.get(key)
        if current is None or rank < current[0]:
            best_by_key[key] = (rank, target)
    targets = [item[1] for item in best_by_key.values()]
    return sorted(targets, key=lambda item: (item.discipline, item.article, str(item.content_list)))


def _discover_graph_targets(input_dir: Path) -> list[GraphInputTarget]:
    root = input_dir.expanduser().resolve()
    if not root.exists():
        raise ValueError(f"input-dir does not exist: {root}")
    if root.is_file():
        graph_paths = [root] if root.name == "argument_graph.json" else []
    else:
        graph_paths = [path for path in root.rglob("argument_graph.json") if path.is_file()]
    targets: list[GraphInputTarget] = []
    seen: set[Path] = set()
    for path in sorted(graph_paths):
        graph_path = path.resolve()
        if graph_path in seen or not graph_path.is_file():
            continue
        seen.add(graph_path)
        discipline, article = _infer_graph_identity(graph_path)
        targets.append(GraphInputTarget(discipline=discipline, article=article, graph_path=graph_path))
    return sorted(targets, key=lambda item: (item.discipline, item.article, str(item.graph_path)))
def _write_stage_summary(batch_root: Path, *, stage: str, items: list[dict[str, Any]]) -> None:
    batch_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "batch_root": str(batch_root.resolve()),
        "items": items,
    }
    (batch_root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _candidate_content_list_paths(root: Path, discipline: str, article: str) -> list[Path]:
    normalized_article = _normalize_input_article_name(article)
    article_dir = root / discipline / normalized_article
    parsed_dir = root / discipline / f"{normalized_article}_parsed"
    output_results_dir = root / discipline / "output_results" / f"{normalized_article}_parsed"
    return [
        article_dir / "content_list_v2.json",
        article_dir / "vlm" / "content_list_v2.json",
        article_dir / "vlm" / f"{normalized_article}_content_list_v2.json",
        parsed_dir / "content_list_v2.json",
        output_results_dir / "content_list_v2.json",
    ]


def _resolve_content_list(article: str, content_list_arg: str, discipline_arg: str) -> Path:
    if content_list_arg.strip():
        return Path(content_list_arg).expanduser().resolve()

    normalized_article = _normalize_input_article_name(article)
    root = _paper_inputs_root().resolve()
    if not root.is_dir():
        raise ValueError(f"paper_inputs root does not exist: {root}")

    if discipline_arg.strip():
        requested_disciplines = [discipline_arg.strip()]
    else:
        requested_disciplines = sorted(path.name for path in root.iterdir() if path.is_dir())

    existing: list[Path] = []
    for discipline in requested_disciplines:
        for candidate in _candidate_content_list_paths(root, discipline, normalized_article):
            if candidate.exists():
                resolved = candidate.resolve()
                if resolved not in existing:
                    existing.append(resolved)

    if not existing:
        scope = f"discipline {requested_disciplines[0]!r}" if len(requested_disciplines) == 1 else "paper_inputs"
        raise ValueError(
            f"cannot find content-list for article {normalized_article!r} under {scope}; "
            "please pass --content-list explicitly"
        )

    matches_by_target: dict[tuple[str, str], list[Path]] = {}
    for path in existing:
        key = _infer_input_discipline_article(path)
        matches_by_target.setdefault(key, []).append(path)

    if len(matches_by_target) > 1:
        matches_text = ", ".join(str(paths[0]) for paths in matches_by_target.values())
        raise ValueError(
            f"article {normalized_article!r} matches multiple content-list files; "
            f"please pass --discipline or --content-list explicitly: {matches_text}"
        )

    return existing[0]


def _resolve_extract_inputs(ns: argparse.Namespace) -> tuple[str, Path]:
    discipline_arg = str(getattr(ns, "discipline", "") or "").strip()
    if not discipline_arg:
        raise ValueError("please pass --discipline explicitly")
    input_dir_arg = str(getattr(ns, "input_dir", "") or "").strip()
    article_arg = str(getattr(ns, "article", "") or "").strip()
    if input_dir_arg:
        input_dir = Path(input_dir_arg).expanduser().resolve()
        content_list = input_dir / "content_list_v2.json"
        if not content_list.is_file():
            raise ValueError(f"input-dir does not contain content_list_v2.json: {input_dir}")
        _, inferred_article = _infer_input_discipline_article(content_list)
        if article_arg and _normalize_input_article_name(article_arg) != inferred_article:
            raise ValueError(
                f"--article {article_arg!r} does not match article inferred from input-dir {inferred_article!r}"
            )
        return inferred_article, content_list

    if not article_arg:
        raise ValueError("please pass --input-dir or --article")

    article = _normalize_input_article_name(article_arg)
    content_list = _resolve_content_list(article, ns.content_list, getattr(ns, "discipline", ""))
    return article, content_list


def _resolve_graph_path(graph_arg: str, input_dir_arg: str) -> Path:
    if str(graph_arg or "").strip():
        return Path(graph_arg).expanduser().resolve()
    if str(input_dir_arg or "").strip():
        graph_path = Path(input_dir_arg).expanduser().resolve() / "argument_graph.json"
        if graph_path.is_file():
            return graph_path
        raise ValueError(f"input-dir does not contain argument_graph.json: {graph_path.parent}")
    raise ValueError("please pass --input-dir or --graph")


def _resolve_qa_json_path(input_arg: str, input_dir_arg: str) -> Path:
    if str(input_arg or "").strip():
        return Path(input_arg).expanduser().resolve()
    if str(input_dir_arg or "").strip():
        input_dir = Path(input_dir_arg).expanduser().resolve()
        qa_json = input_dir / "multihop_qa_output.json"
        if qa_json.is_file():
            return qa_json
        candidate_jsons = sorted(input_dir.glob("candidate_*/multihop_qa_output.json"))
        if len(candidate_jsons) == 1:
            return candidate_jsons[0]
        if len(candidate_jsons) > 1:
            raise ValueError(
                f"input-dir contains multiple candidate outputs; please pass --input explicitly: {input_dir}"
            )
        raise ValueError(f"input-dir does not contain multihop_qa_output.json: {input_dir}")
    raise ValueError("please pass --input-dir or --input")


def _viz_layout_from_ns(ns: argparse.Namespace) -> str:
    if getattr(ns, "hierarchical", False):
        return "hierarchical"
    if getattr(ns, "physics", False):
        return "live"
    if getattr(ns, "compact", False):
        return "compact"
    return "layered"


def _resolve_batch_list_path(list_arg: str) -> Path:
    if str(list_arg or "").strip():
        return Path(list_arg).expanduser().resolve()
    return _default_batch_list_path().resolve()


def _parse_batch_target(raw_line: str, line_number: int) -> BatchArticleTarget | None:
    line = raw_line.split("#", 1)[0].strip()
    if not line:
        return None

    normalized = line.replace("\\", "/")
    parts = [part.strip() for part in normalized.split("/") if part.strip()]
    if len(parts) == 1:
        article = _normalize_input_article_name(parts[0])
        if not article:
            raise ValueError(f"invalid empty article name at line {line_number}")
        return BatchArticleTarget(article=article)

    raise ValueError(
        "invalid batch target at line "
        f"{line_number}: {raw_line.rstrip()!r}; expected 'article' only for single-discipline batch"
    )


def _load_batch_targets(list_path: Path) -> list[BatchArticleTarget]:
    if not list_path.is_file():
        raise ValueError(f"batch list file does not exist: {list_path}")

    targets: list[BatchArticleTarget] = []
    for line_number, raw_line in enumerate(list_path.read_text(encoding="utf-8").splitlines(), start=1):
        target = _parse_batch_target(raw_line, line_number)
        if target is not None:
            targets.append(target)

    if not targets:
        raise ValueError(f"batch list file has no runnable entries: {list_path}")
    return targets


def _load_graph_batch_targets(graph_batch_root: Path) -> list[BatchArticleTarget]:
    if not graph_batch_root.is_dir():
        raise ValueError(f"graph batch directory does not exist: {graph_batch_root}")

    targets = [
        BatchArticleTarget(article=_normalize_input_article_name(child.name))
        for child in sorted(graph_batch_root.iterdir(), key=lambda path: path.name)
        if child.is_dir() and (child / "argument_graph.json").is_file()
    ]
    if not targets:
        raise ValueError(f"graph batch contains no article argument_graph.json files: {graph_batch_root}")
    return targets


def _extract_model_arg(ns: argparse.Namespace) -> str | None:
    return (ns.model or "").strip() or None


def _extract_max_chars_arg(ns: argparse.Namespace) -> int | None:
    return int(ns.max_chars) if ns.max_chars > 0 else None


def _run_extract_job(
    article: str,
    content_list: Path,
    out_dir: Path,
    ns: argparse.Namespace,
    *,
    discipline: str,
) -> None:
    run_argument_extract(
        article_id=article,
        discipline=resolve_discipline(discipline),
        content_list_json=content_list,
        out_dir=out_dir,
        model=_extract_model_arg(ns),
        max_chars=_extract_max_chars_arg(ns),
        minimality_audit_llm=getattr(ns, "minimality_audit", False),
        stage1_prefer_structured=not getattr(ns, "stage1_plain_json", False),
        debug_artifacts=bool(getattr(ns, "debug_artifacts", False)),
    )


def _write_graph_html_for_dir(out_dir: Path, ns: argparse.Namespace, *, html_path: Path | None = None) -> Path:
    gpath = out_dir / "argument_graph.json"
    hpath = html_path or out_dir / "argument_graph.html"
    write_interactive_html(
        gpath,
        hpath,
        layout=_viz_layout_from_ns(ns),
        max_label=max(12, int(ns.max_label)),
    )
    return hpath


def _same_file(path_a: Path, path_b: Path) -> bool:
    try:
        return path_a.exists() and path_b.exists() and path_a.samefile(path_b)
    except OSError:
        return False


def _copy_reference_media_file(
    source_path: Path,
    *,
    target_media_dir: Path,
    copy_cache: dict[Path, Path],
) -> Path:
    resolved_source = source_path.expanduser().resolve()
    cached = copy_cache.get(resolved_source)
    if cached is not None:
        return cached
    target_media_dir.mkdir(parents=True, exist_ok=True)
    candidate = target_media_dir / resolved_source.name
    if candidate.exists() and not _same_file(candidate, resolved_source):
        stem = resolved_source.stem or "media"
        suffix = resolved_source.suffix
        index = 2
        while True:
            alt = target_media_dir / f"{stem}_{index}{suffix}"
            if not alt.exists() or _same_file(alt, resolved_source):
                candidate = alt
                break
            index += 1
    if not candidate.exists():
        shutil.copy2(resolved_source, candidate)
    resolved_candidate = candidate.resolve()
    copy_cache[resolved_source] = resolved_candidate
    return resolved_candidate


def _relpath_from_base(target_path: Path, *, base_dir: Path) -> str:
    return os.path.relpath(target_path.resolve(), start=base_dir.resolve()).replace("\\", "/")


def _localize_qa_reference_media(
    qa_payload: dict[str, object],
    *,
    graph_base_dir: Path,
    article_dir: Path,
    target_base_dir: Path,
    copy_cache: dict[Path, Path],
) -> dict[str, object]:
    subgraph = qa_payload.get("subgraph")
    if not isinstance(subgraph, dict):
        return dict(qa_payload)
    nodes = subgraph.get("nodes")
    if not isinstance(nodes, list):
        return dict(qa_payload)

    patched_nodes: list[object] = []
    target_media_dir = article_dir / "reference_media"
    for node in nodes:
        if not isinstance(node, dict):
            patched_nodes.append(node)
            continue
        node_type = str(node.get("type") or "").strip().lower()
        if node_type not in {"figure_ref", "table_ref"}:
            patched_nodes.append(dict(node))
            continue
        patch = dict(node)
        for key in ("media_path", "source_media_paths"):
            raw = node.get(key)
            if isinstance(raw, str) and raw.strip():
                resolved = resolve_reference_media_paths({key: raw}, base_dir=graph_base_dir)
                localized = [
                    _relpath_from_base(
                        _copy_reference_media_file(path, target_media_dir=target_media_dir, copy_cache=copy_cache),
                        base_dir=target_base_dir,
                    )
                    for path in resolved
                    if path.is_file()
                ]
                if localized:
                    patch[key] = localized[0]
            elif isinstance(raw, list):
                localized_list: list[str] = []
                seen: set[str] = set()
                for item in raw:
                    value = str(item).strip()
                    if not value:
                        continue
                    resolved = resolve_reference_media_paths({key: [value]}, base_dir=graph_base_dir)
                    for path in resolved:
                        if not path.is_file():
                            continue
                        localized = _relpath_from_base(
                            _copy_reference_media_file(path, target_media_dir=target_media_dir, copy_cache=copy_cache),
                            base_dir=target_base_dir,
                        )
                        if localized in seen:
                            continue
                        seen.add(localized)
                        localized_list.append(localized)
                if localized_list:
                    patch[key] = localized_list
        patched_nodes.append(patch)

    out = dict(qa_payload)
    out["subgraph"] = {**subgraph, "nodes": patched_nodes}
    return out


def _finalize_qa_output_paths(
    qa_payload: dict[str, object],
    *,
    graph_path: Path,
    output_json_path: Path,
    output_html_path: Path,
) -> dict[str, object]:
    out = dict(qa_payload)
    out["source_graph"] = _relpath_from_base(graph_path, base_dir=output_json_path.parent)
    out["output_json_path"] = _relpath_from_base(output_json_path, base_dir=output_json_path.parent)
    out["output_html_path"] = _relpath_from_base(output_html_path, base_dir=output_json_path.parent)
    return out


def _write_candidate_qa_outputs(
    result: dict[str, object],
    article_dir: Path,
    ns: argparse.Namespace,
    *,
    graph_base_dir: Path,
) -> list[dict[str, str]]:
    candidate_payloads = result.pop("question_candidates", None)
    candidates = candidate_payloads if isinstance(candidate_payloads, list) else []
    candidate_index: list[dict[str, str]] = []
    copy_cache: dict[Path, Path] = {}
    for idx, item in enumerate(candidates, start=1):
        if not isinstance(item, dict):
            continue
        candidate_id = str(item.get("candidate_id") or f"candidate_{idx:02d}").strip() or f"candidate_{idx:02d}"
        candidate_dir = article_dir / candidate_id
        candidate_json = candidate_dir / "multihop_qa_output.json"
        candidate_html = candidate_dir / "multihop_qa_output.html"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        item = _localize_qa_reference_media(
            item,
            graph_base_dir=graph_base_dir,
            article_dir=article_dir,
            target_base_dir=candidate_dir,
            copy_cache=copy_cache,
        )
        item = _finalize_qa_output_paths(
            item,
            graph_path=graph_base_dir / "argument_graph.json",
            output_json_path=candidate_json,
            output_html_path=candidate_html,
        )
        candidate_json.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
        write_multihop_qa_html(
            candidate_json,
            candidate_html,
            embed_assets=bool(getattr(ns, "embed_assets", False)),
        )
        candidate_index.append(
            {
                "candidate_id": candidate_id,
                "output_json_path": str(candidate_json.resolve()),
                "output_html_path": str(candidate_html.resolve()),
            }
        )
    return candidate_index


def _is_gate_only_code_audit_experiment(ns: argparse.Namespace) -> bool:
    return (
        str(getattr(ns, "qa_mode", "") or "").strip() == "mixed_code_audit"
        and (
            bool(getattr(ns, "code_audit_llm_gate", False))
            or bool(getattr(ns, "science_tool_gate", False))
        )
        and not bool(getattr(ns, "no_llm", False))
    )


def _write_code_audit_gate_report(result: dict[str, object], article_dir: Path) -> Path:
    report_path = article_dir / "code_audit_llm_gate_report.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def _write_science_tool_gate_report(result: dict[str, object], article_dir: Path) -> Path:
    report_path = article_dir / "science_tool_gate_report.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def _build_qa_json(
    graph_path: Path,
    ns: argparse.Namespace,
    *,
    discipline: str | None = None,
    out_path: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    if out_path is not None and out_dir is not None:
        raise ValueError("cannot pass both out_path and out_dir")
    effective_discipline = str(discipline or getattr(ns, "discipline", "") or "").strip()
    if not effective_discipline:
        effective_discipline, _ = _infer_graph_identity(graph_path)
    if out_path is not None:
        article_dir = out_path.parent if out_path.suffix.lower() == ".json" else out_path
    else:
        article_dir = out_dir or _default_qa_output_dir(graph_path, effective_discipline)
    refs = [x.strip() for x in ns.references.split(",") if x.strip()]
    qa_mode = str(getattr(ns, "qa_mode", "default") or "default")
    min_figures = max(1, int(ns.min_figures))
    n_rng = (min_figures, ns.max_figures)
    result = run_pipeline(
        graph_path,
        discipline=resolve_discipline(effective_discipline),
        figure_ids=refs if refs else None,
        n_figures=n_rng,
        skip_llm=ns.no_llm,
        skip_standard_answer=bool(getattr(ns, "skip_standard_answer", False)),
        model=_extract_model_arg(ns),
        micro_question_samples=max(1, int(ns.micro_question_samples)),
        qa_mode=qa_mode,
        code_audit_llm_gate=bool(getattr(ns, "code_audit_llm_gate", False)),
        code_audit_llm_max_candidates=max(0, int(getattr(ns, "code_audit_llm_max_candidates", 4))),
        science_tool_gate=bool(getattr(ns, "science_tool_gate", False)),
        science_tool_max_candidates=max(0, int(getattr(ns, "science_tool_max_candidates", 4))),
        science_tool_enable_web=bool(getattr(ns, "science_tool_enable_web", False)),
        science_tool_max_targets=max(1, int(getattr(ns, "science_tool_max_targets", 12))),
    )
    article_dir.mkdir(parents=True, exist_ok=True)
    candidate_index = _write_candidate_qa_outputs(result, article_dir, ns, graph_base_dir=graph_path.parent)
    if "code_audit_llm_gate" in result:
        _write_code_audit_gate_report(result, article_dir)
    if "science_tool_gate" in result:
        _write_science_tool_gate_report(result, article_dir)
    if candidate_index:
        return article_dir
    if _is_gate_only_code_audit_experiment(ns) and (
        "code_audit_llm_gate" in result or "science_tool_gate" in result
    ):
        return article_dir
    qa_json = out_path if out_path is not None and out_path.suffix.lower() == ".json" else article_dir / "multihop_qa_output.json"
    qa_html = qa_json.with_suffix(".html")
    single_payload = _localize_qa_reference_media(
        result,
        graph_base_dir=graph_path.parent,
        article_dir=article_dir,
        target_base_dir=qa_json.parent,
        copy_cache={},
    )
    single_payload = _finalize_qa_output_paths(
        single_payload,
        graph_path=graph_path,
        output_json_path=qa_json,
        output_html_path=qa_html,
    )
    qa_json.write_text(json.dumps(single_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_multihop_qa_html(
        qa_json,
        qa_html,
        embed_assets=bool(getattr(ns, "embed_assets", False)),
    )
    return article_dir


def _write_qa_html_for_json(qa_json_path: Path, ns: argparse.Namespace, *, out_path: Path | None = None) -> Path:
    html_path = out_path or qa_json_path.with_suffix(".html")
    write_multihop_qa_html(
        qa_json_path,
        html_path,
        embed_assets=bool(getattr(ns, "embed_assets", False)),
    )
    return html_path


def _run_extract_targets(
    targets: list[ExtractInputTarget],
    ns: argparse.Namespace,
    *,
    explicit_out: Path | None = None,
) -> int:
    if explicit_out is not None and len(targets) != 1:
        logger.error("extract: explicit --out only supports a single discovered article")
        return 1
    batch_now = datetime.now()
    batch_root = _stage_batch_root("graph", now=batch_now)
    failures: list[str] = []
    summary_items: list[dict[str, Any]] = []
    for target in targets:
        out_dir = explicit_out or _default_stage_output_dir("graph", target.discipline, target.article, now=batch_now)
        try:
            _run_extract_job(
                target.article,
                target.content_list,
                out_dir,
                ns,
                discipline=target.discipline,
            )
        except Exception:
            failures.append(f"{target.discipline}/{target.article}")
            logger.exception("extract failed | %s/%s", target.discipline, target.article)
            continue
        summary_items.append(
            {
                "discipline": target.discipline,
                "article": target.article,
                "input_content_list": str(target.content_list),
                "output_dir": str(out_dir.resolve()),
            }
        )
        logger.info("extract done | %s / argument_graph.json", out_dir)
    if len(targets) > 1:
        _write_stage_summary(batch_root, stage="graph", items=summary_items)
    if failures:
        logger.error("extract finished with failures | %s", ", ".join(failures))
        return 1
    return 0


def cmd_extract(ns: argparse.Namespace) -> int:
    input_dir_arg = str(getattr(ns, "input_dir", "") or "").strip()
    if input_dir_arg:
        try:
            targets = _discover_extract_targets(
                Path(input_dir_arg),
                discipline_hint=str(getattr(ns, "discipline", "") or ""),
            )
        except ValueError as exc:
            logger.error("extract: %s", exc)
            return 1
        if not targets:
            logger.error("extract: no content_list_v2.json found under %s", input_dir_arg)
            return 1
        explicit_out = Path(ns.out).expanduser().resolve() if ns.out else None
        return _run_extract_targets(targets, ns, explicit_out=explicit_out)
    try:
        article, content_list = _resolve_extract_inputs(ns)
    except ValueError as exc:
        logger.error("extract: %s", exc)
        return 1
    if ns.out:
        out = Path(ns.out).expanduser().resolve()
    else:
        try:
            out = _default_extract_output_dir(article, content_list)
        except ValueError as exc:
            logger.error("extract: %s", exc)
            return 1
    _run_extract_job(article, content_list, out, ns, discipline=resolve_discipline(str(ns.discipline)))
    logger.info("extract done | %s / argument_graph.json", out)
    return 0


def cmd_viz(ns: argparse.Namespace) -> int:
    if ns.input:
        gpath = Path(ns.input).expanduser().resolve()
    elif ns.out:
        gpath = resolve_default_graph_path(Path(ns.out).expanduser().resolve())
    else:
        logger.error("viz: 请指定 --input <argument_graph.json> 或 --out <输出目录>")
        return 1
    hpath = Path(ns.html).expanduser().resolve() if ns.html else gpath.parent / "argument_graph.html"
    write_interactive_html(gpath, hpath, layout=_viz_layout_from_ns(ns), max_label=max(12, int(ns.max_label)))
    logger.info("viz done | file://%s", hpath.resolve())
    return 0


def cmd_extract_viz(ns: argparse.Namespace) -> int:
    """先 extract 再 viz，一步完成建图与交互 HTML。"""
    try:
        article, content_list = _resolve_extract_inputs(ns)
    except ValueError as exc:
        logger.error("extract-viz: %s", exc)
        return 1
    if ns.out:
        out = Path(ns.out).expanduser().resolve()
    else:
        try:
            out = _default_extract_output_dir(article, content_list)
        except ValueError as exc:
            logger.error("extract-viz: %s", exc)
            return 1
    _run_extract_job(article, content_list, out, ns, discipline=resolve_discipline(str(ns.discipline)))
    hpath = Path(ns.html).expanduser().resolve() if ns.html else out / "argument_graph.html"
    gpath = out / "argument_graph.json"
    _write_graph_html_for_dir(out, ns, html_path=hpath)
    logger.info("extract-viz done | %s | file://%s", gpath, hpath.resolve())
    return 0


def cmd_qa_build(ns: argparse.Namespace) -> int:
    input_dir_arg = str(getattr(ns, "input_dir", "") or "").strip()
    if input_dir_arg and not str(getattr(ns, "graph", "") or "").strip():
        try:
            targets = _discover_graph_targets(Path(input_dir_arg))
        except ValueError as exc:
            logger.error("qa-build: %s", exc)
            return 1
        if not targets:
            logger.error("qa-build: no argument_graph.json found under %s", input_dir_arg)
            return 1
        explicit_out = Path(ns.out).expanduser().resolve() if ns.out else None
        if explicit_out is not None and len(targets) != 1:
            logger.error("qa-build: explicit --out only supports a single discovered article")
            return 1
        batch_now = datetime.now()
        batch_root = _stage_batch_root("qa", now=batch_now)
        failures: list[str] = []
        summary_items: list[dict[str, Any]] = []
        for target in targets:
            out_dir = explicit_out or _default_stage_output_dir("qa", target.discipline, target.article, now=batch_now)
            try:
                qa_dir = _build_qa_json(
                    target.graph_path,
                    ns,
                    discipline=target.discipline,
                    out_dir=out_dir,
                )
            except Exception:
                failures.append(f"{target.discipline}/{target.article}")
                logger.exception("qa-build failed | %s/%s", target.discipline, target.article)
                continue
            summary_items.append(
                {
                    "discipline": target.discipline,
                    "article": target.article,
                    "input_graph": str(target.graph_path),
                    "output_dir": str(qa_dir.resolve()),
                }
            )
            logger.info("qa-build done | %s", qa_dir)
        if len(targets) > 1:
            _write_stage_summary(batch_root, stage="qa", items=summary_items)
        if failures:
            logger.error("qa-build finished with failures | %s", ", ".join(failures))
            return 1
        return 0
    try:
        graph_path = _resolve_graph_path(getattr(ns, "graph", ""), getattr(ns, "input_dir", ""))
        out_path = Path(ns.out).expanduser().resolve() if ns.out else None
        if out_path is None:
            effective_discipline = str(getattr(ns, "discipline", "") or "").strip()
            if not effective_discipline:
                effective_discipline, _ = _infer_graph_identity(graph_path)
            out_dir = _default_qa_output_dir(graph_path, effective_discipline)
        else:
            out_dir = None
    except ValueError as exc:
        logger.error("qa-build: %s", exc)
        return 1
    out_path = _build_qa_json(
        graph_path,
        ns,
        out_path=out_path,
        out_dir=out_dir,
    )
    logger.info("qa-build done | %s", out_path)
    return 0
def cmd_qa_viz(ns: argparse.Namespace) -> int:
    try:
        src = _resolve_qa_json_path(getattr(ns, "input", ""), getattr(ns, "input_dir", ""))
    except ValueError as exc:
        logger.error("qa-viz: %s", exc)
        return 1
    out = _write_qa_html_for_json(src, ns, out_path=Path(ns.out).expanduser().resolve() if ns.out else None)
    logger.info("qa-viz done | file://%s", out.resolve())
    return 0


def cmd_qa_review_viz(ns: argparse.Namespace) -> int:
    try:
        src = _resolve_qa_json_path(getattr(ns, "input", ""), getattr(ns, "input_dir", ""))
    except ValueError as exc:
        logger.error("qa-review-viz: %s", exc)
        return 1
    out = (
        Path(ns.out).expanduser().resolve()
        if ns.out
        else src.parent / "trajectory_rubric_review.html"
    )
    write_trajectory_rubric_review_html(src, out)
    logger.info("qa-review-viz done | file://%s", out.resolve())
    return 0


def cmd_rewrite_manual_reference_paths(ns: argparse.Namespace) -> int:
    roots = [
        _paper_inputs_root() / str(discipline).strip()
        for discipline in (getattr(ns, "disciplines", None) or [])
        if str(discipline).strip()
    ]
    if not roots:
        logger.error("rewrite-manual-reference-paths: please pass at least one discipline")
        return 1

    changed_files = 0
    changed_paths = 0
    checked_files = 0
    for root in roots:
        if not root.is_dir():
            logger.warning("rewrite-manual-reference-paths skip missing root | %s", root)
            continue
        for candidate_json in sorted(root.glob("*/manual_reference_candidates/manual_reference_candidates.json")):
            checked_files += 1
            paper_dir = candidate_json.resolve().parents[1]
            raw = json.loads(candidate_json.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                logger.warning("rewrite-manual-reference-paths skip non-array json | %s", candidate_json)
                continue
            dirty = False
            for row in raw:
                if not isinstance(row, dict):
                    continue
                rewritten = [
                    serialize_manual_reference_media_path(paper_dir, path)
                    for path in row.get("source_media_paths") or []
                    if str(path).strip()
                ]
                old_paths = [str(path).strip() for path in row.get("source_media_paths") or [] if str(path).strip()]
                if rewritten != old_paths:
                    row["source_media_paths"] = rewritten
                    changed_paths += len(rewritten)
                    dirty = True
            if not dirty:
                continue
            candidate_json.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
            changed_files += 1
            logger.info("rewrite-manual-reference-paths updated | %s", candidate_json)

    logger.info(
        "rewrite-manual-reference-paths finished | checked_files=%d | changed_files=%d | changed_paths=%d",
        checked_files,
        changed_files,
        changed_paths,
    )
    return 0


def cmd_batch_graph(ns: argparse.Namespace) -> int:
    try:
        discipline = resolve_discipline(str(ns.discipline or ""))
        list_path = _resolve_batch_list_path(getattr(ns, "list", ""))
        targets = _load_batch_targets(list_path)
    except ValueError as exc:
        logger.error("batch-graph: %s", exc)
        return 1

    batch_now = datetime.now()
    batch_name = _timestamp_dir_name(batch_now)
    batch_root = _default_graph_batch_root(discipline, batch_name)
    total = len(targets)
    logger.info("batch-graph start | %s | items=%d", batch_root, total)

    for index, target in enumerate(targets, start=1):
        try:
            content_list = _resolve_content_list(target.article, "", discipline)
            _, article = _infer_input_discipline_article(content_list)
            out_dir = _default_extract_output_dir(target.article, content_list, now=batch_now)
            logger.info("batch-graph [%d/%d] | %s/%s", index, total, discipline, article)
            _run_extract_job(article, content_list, out_dir, ns, discipline=discipline)
            graph_html = _write_graph_html_for_dir(out_dir, ns)
        except Exception:
            logger.exception("batch-graph failed | item=%d | target=%s/%s", index, discipline, target.article)
            return 1

        logger.info(
            "batch-graph done [%d/%d] | %s | %s",
            index,
            total,
            out_dir / "argument_graph.json",
            graph_html,
        )

    logger.info("batch-graph finished | %s | items=%d", batch_root, total)
    return 0


def cmd_batch_qa(ns: argparse.Namespace) -> int:
    try:
        discipline = resolve_discipline(str(ns.discipline or ""))
        graph_batch = str(ns.graph_batch or "").strip()
        graph_batch_root = _resolve_graph_batch_root(discipline, graph_batch)
        targets = _load_graph_batch_targets(graph_batch_root)
    except ValueError as exc:
        logger.error("batch-qa: %s", exc)
        return 1

    batch_now = datetime.now()
    batch_name = _timestamp_dir_name(batch_now)
    batch_root = _default_qa_batch_root(discipline, batch_name)
    total = len(targets)
    logger.info("batch-qa start | %s | graph_batch=%s | items=%d", batch_root, graph_batch, total)

    failures: list[tuple[int, str]] = []
    for index, target in enumerate(targets, start=1):
        try:
            article = _normalize_input_article_name(target.article)
            graph_dir = graph_batch_root / article
            graph_path = graph_dir / "argument_graph.json"
            out_dir = batch_root / article
            logger.info("batch-qa [%d/%d] | %s/%s", index, total, discipline, article)
            qa_dir = _build_qa_json(graph_path, ns, discipline=discipline, out_dir=out_dir)
        except Exception:
            failures.append((index, target.article))
            logger.exception("batch-qa failed | item=%d | target=%s/%s", index, discipline, target.article)
            continue

        logger.info(
            "batch-qa done [%d/%d] | %s",
            index,
            total,
            qa_dir,
        )

    if failures:
        failed_text = ", ".join(f"{index}:{article}" for index, article in failures)
        logger.error(
            "batch-qa finished with failures | %s | items=%d | failed=%d | %s",
            batch_root,
            total,
            len(failures),
            failed_text,
        )
        return 1

    logger.info("batch-qa finished | %s | items=%d", batch_root, total)
    return 0


def cmd_audit_mix(ns: argparse.Namespace) -> int:
    argv: list[str] = []
    if ns.root:
        argv.extend(["--root", ns.root])
    if ns.verbose:
        argv.append("--verbose")
    if ns.pattern_b:
        argv.append("--pattern-b")
    return int(audit_mix_main(argv))


def cmd_manual_ref_review(ns: argparse.Namespace) -> int:
    root = Path(str(ns.root or "").strip()).expanduser().resolve()
    if not root.is_dir():
        logger.error("manual-ref-review: root does not exist or is not a directory: %s", root)
        return 1
    exclude_roots = [Path(str(path)).expanduser().resolve() for path in (ns.exclude_root or [])]
    missing_exclude_roots = [path for path in exclude_roots if not path.is_dir()]
    if missing_exclude_roots:
        logger.error(
            "manual-ref-review: exclude-root does not exist or is not a directory: %s",
            ", ".join(str(path) for path in missing_exclude_roots),
        )
        return 1
    try:
        run_manual_reference_review_server(
            root,
            host=str(ns.host),
            port=int(ns.port),
            shard_index=int(ns.shard_index),
            shard_count=int(ns.shard_count),
            exclude_roots=exclude_roots,
            prewarm_pages=bool(getattr(ns, "prewarm_pages", False)),
        )
    except Exception as exc:
        logger.error("manual-ref-review: %s", exc)
        return 1
    return 0


def cmd_title_override_review(ns: argparse.Namespace) -> int:
    csv_path = Path(str(ns.csv or "").strip()).expanduser().resolve()
    if not csv_path.is_file():
        logger.error("title-override-review: csv does not exist or is not a file: %s", csv_path)
        return 1
    try:
        run_title_override_review_server(
            csv_path,
            host=str(ns.host),
            port=int(ns.port),
        )
    except Exception as exc:
        logger.error("title-override-review: %s", exc)
        return 1
    return 0


def cmd_benchmark_subfigure_review(ns: argparse.Namespace) -> int:
    root = Path(str(ns.root or "").strip()).expanduser().resolve()
    if not root.is_dir():
        logger.error("benchmark-subfigure-review: root does not exist or is not a directory: %s", root)
        return 1
    annotations_raw = str(getattr(ns, "annotations", "") or "").strip()
    annotations_path = Path(annotations_raw).expanduser().resolve() if annotations_raw else None
    try:
        run_benchmark_subfigure_review_server(
            root,
            annotations_path=annotations_path,
            host=str(ns.host),
            port=int(ns.port),
        )
    except Exception as exc:
        logger.error("benchmark-subfigure-review: %s", exc)
        return 1
    return 0


def cmd_manual_ref_export_bundle(ns: argparse.Namespace) -> int:
    root = Path(str(ns.root or "").strip()).expanduser().resolve()
    if not root.is_dir():
        logger.error("manual-ref-export-bundle: root does not exist or is not a directory: %s", root)
        return 1
    out = Path(str(ns.out or "").strip()).expanduser().resolve()
    try:
        summary = export_manual_reference_assignment_bundle(
            root,
            out,
            shard_index=int(ns.shard_index),
            shard_count=int(ns.shard_count),
        )
    except Exception as exc:
        logger.error("manual-ref-export-bundle: %s", exc)
        return 1
    logger.info(
        "manual-ref-export-bundle done | bundle=%s | papers=%d | shard=%d/%d",
        summary["bundle_path"],
        summary["paper_count"],
        summary["shard_index"],
        summary["shard_count"],
    )
    return 0


def cmd_manual_ref_pack_results(ns: argparse.Namespace) -> int:
    root = Path(str(ns.root or "").strip()).expanduser().resolve()
    if not root.is_dir():
        logger.error("manual-ref-pack-results: root does not exist or is not a directory: %s", root)
        return 1
    out = Path(str(ns.out or "").strip()).expanduser().resolve()
    try:
        summary = pack_manual_reference_review_results(root, out)
    except Exception as exc:
        logger.error("manual-ref-pack-results: %s", exc)
        return 1
    logger.info(
        "manual-ref-pack-results done | bundle=%s | papers=%d",
        summary["bundle_path"],
        summary["paper_count"],
    )
    return 0


def cmd_manual_ref_import_results(ns: argparse.Namespace) -> int:
    root = Path(str(ns.root or "").strip()).expanduser().resolve()
    bundle = Path(str(ns.bundle or "").strip()).expanduser().resolve()
    if not root.is_dir():
        logger.error("manual-ref-import-results: root does not exist or is not a directory: %s", root)
        return 1
    if not bundle.is_file():
        logger.error("manual-ref-import-results: bundle does not exist or is not a file: %s", bundle)
        return 1
    try:
        summary = import_manual_reference_review_results(
            root,
            bundle,
            overwrite=bool(ns.overwrite),
        )
    except Exception as exc:
        logger.error("manual-ref-import-results: %s", exc)
        return 1
    logger.info(
        "manual-ref-import-results done | bundle=%s | imported=%d",
        summary["bundle_path"],
        summary["paper_count"],
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="scimmr.construction",
        description="scimmr.construction：负责建图、可视化与多跳 QA 构造",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser(
        "extract",
        help="读取 content_list JSON，调用文本模型写出 argument_graph.json",
    )
    pe.add_argument("--article", default="", help="文章 / 目录 id；传 --input-dir 时可省略")
    pe.add_argument(
        "--input-dir",
        default="",
        help="论文输入目录；支持 paper_inputs 根目录、学科目录或单篇文章目录，会自动递归发现 content_list_v2.json",
    )
    pe.add_argument(
        "--discipline",
        default="",
        help="所属学科；仅在输入路径无法自动推断时作为兜底",
    )
    pe.add_argument(
        "--content-list",
        default="",
        help="content_list_v2.json 路径；不传时会按 --discipline/--article 自动定位",
    )
    pe.add_argument(
        "--out",
        default="",
        help="输出目录（仅单篇输入时可显式覆盖；默认写到 data/output/graph/<timestamp>/<discipline>/<article>）",
    )
    pe.add_argument("--model", default="", help=f"覆盖 TEXT_MODEL（默认 {TEXT_MODEL}）")
    pe.add_argument(
        "--max-chars",
        type=int,
        default=120_000,
        metavar="N",
        help="正文拉平后最多保留字符数（0 表示不截断）",
    )
    pe.add_argument(
        "--minimality-audit",
        action="store_true",
        help="建图后再调用 LLM 逐边检验必要性，写出 argument_graph.minimality_audit.json",
    )
    pe.add_argument(
        "--stage1-plain-json",
        action="store_true",
        help="第一阶段跳过 structured output，直接走普通文本 JSON 生成与本地解析",
    )
    pe.add_argument(
        "--debug-artifacts",
        action="store_true",
        help="额外写出 extract_debug.json，保留建图调试用的中间输入/原始输出",
    )
    pe.set_defaults(func=cmd_extract)

    pev = sub.add_parser(
        "extract-viz",
        help="extract 后立即 viz：生成 argument_graph.json 与 argument_graph.html",
    )
    pev.add_argument("--article", default="", help="文章 / 目录 id；传 --input-dir 时可省略")
    pev.add_argument(
        "--input-dir",
        default="",
        help="论文输入目录；目录下需包含 content_list_v2.json",
    )
    pev.add_argument(
        "--discipline",
        required=True,
        help="所属学科；extract prompt 选择依据，必须显式传入",
    )
    pev.add_argument(
        "--content-list",
        default="",
        help="content_list_v2.json 路径；不传时会按 --discipline/--article 自动定位",
    )
    pev.add_argument(
        "--out",
        default="",
        help="输出目录（默认：data/output/graph/<timestamp>/<discipline>/<article>）",
    )
    pev.add_argument("--model", default="", help=f"覆盖 TEXT_MODEL（默认 {TEXT_MODEL}）")
    pev.add_argument(
        "--max-chars",
        type=int,
        default=120_000,
        metavar="N",
        help="正文拉平后最多保留字符数（0 表示不截断）",
    )
    pev.add_argument("--html", default="", help="输出 HTML 路径（默认 <out>/argument_graph.html）")
    pev.add_argument("--hierarchical", action="store_true", help="分层树布局（较紧间距）")
    pev.add_argument("--compact", action="store_true", help="力导向紧凑布局")
    pev.add_argument("--physics", action="store_true", help="力导向持续模拟")
    pev.add_argument("--max-label", type=int, default=42, help="节点标签最大显示长度")
    pev.add_argument(
        "--minimality-audit",
        action="store_true",
        help="建图后再调用 LLM 逐边检验必要性，写出 argument_graph.minimality_audit.json",
    )
    pev.add_argument(
        "--stage1-plain-json",
        action="store_true",
        help="第一阶段跳过 structured output，直接走普通文本 JSON 生成与本地解析",
    )
    pev.add_argument(
        "--debug-artifacts",
        action="store_true",
        help="额外写出 extract_debug.json，保留建图调试用的中间输入/原始输出",
    )
    pev.set_defaults(func=cmd_extract_viz)

    pv = sub.add_parser(
        "viz",
        help="将 argument_graph.json 渲染为 argument_graph.html（或指定路径）",
    )
    pv.add_argument(
        "--out",
        default="",
        help="含 argument_graph.json 的输出目录（与 --input 二选一）",
    )
    pv.add_argument(
        "--input",
        default="",
        help="直接指定 argument_graph.json 路径",
    )
    pv.add_argument("--html", default="", help="输出 HTML 路径（默认同目录 argument_graph.html）")
    pv.add_argument("--hierarchical", action="store_true", help="分层树布局（较紧间距）")
    pv.add_argument("--compact", action="store_true", help="力导向紧凑布局")
    pv.add_argument("--physics", action="store_true", help="力导向持续模拟")
    pv.add_argument("--max-label", type=int, default=42, help="节点标签最大显示长度")
    pv.set_defaults(func=cmd_viz)

    pq = sub.add_parser(
        "qa-build",
        help="从 argument_graph.json 构建多跳 QA JSON",
    )
    pq.add_argument("--input-dir", default="", help="graph 输入目录；支持 graph 根目录、时间批次、学科目录或单篇文章目录，自动递归发现 argument_graph.json")
    pq.add_argument("--graph", default="", help="argument_graph.json 路径")
    pq.add_argument("--discipline", default="", help="所属学科；仅在 graph 中无法自动推断时作为兜底")
    pq.add_argument(
        "--references",
        default="",
        help="逗号分隔的引用 id（支持 figure_ref_* 与 table_ref_*）",
    )
    pq.add_argument("--min-figures", type=int, default=2, metavar="N")
    pq.add_argument("--max-figures", type=int, default=4, metavar="N")
    pq.add_argument("--no-llm", action="store_true", help="不调用大模型，只输出子图与 gold_derivation")
    pq.add_argument(
        "--skip-standard-answer",
        action="store_true",
        help="仍生成 question/rubric/rewrite，但跳过 llm_standard_answer 与 trajectory 生成",
    )
    pq.add_argument("--model", default="", help="覆盖 TEXT_MODEL")
    pq.add_argument(
        "--micro-question-samples",
        type=int,
        default=3,
        metavar="N",
        help="每个 evidence 对话默认采样多少组局部小问题候选",
    )
    pq.add_argument(
        "--qa-mode",
        choices=["default", "code_audit", "mixed_code_audit"],
        default="default",
        help="QA 构造模式；default 普通多跳 QA；code_audit 全部生成代码审计题；mixed_code_audit 按候选自动分流",
    )
    pq.add_argument(
        "--code-audit-llm-gate",
        action="store_true",
        help="仅在 --qa-mode mixed_code_audit 下启用：只审主流程采样候选，先规则筛选，再用 LLM 判断是否适合 code-aware QA",
    )
    pq.add_argument(
        "--code-audit-llm-max-candidates",
        type=int,
        default=4,
        metavar="N",
        help="启用 --code-audit-llm-gate 时，每篇文章最多送入 LLM gate 的规则召回候选数；最终 code-aware QA 数不超过主流程采样数的一半",
    )
    pq.add_argument(
        "--science-tool-gate",
        action="store_true",
        help="仅在 --qa-mode mixed_code_audit 下启用：只保留需要真实科学工具执行的 code-aware QA 候选",
    )
    pq.add_argument(
        "--science-tool-max-candidates",
        type=int,
        default=4,
        metavar="N",
        help="启用 --science-tool-gate 时，每篇文章最多送入 science-tool gate 的规则召回候选数",
    )
    pq.add_argument(
        "--science-tool-enable-web",
        action="store_true",
        help="启用 science-tool gate 后允许 retrieval 阶段访问公开网络来源；默认只使用论文局部可解析输入",
    )
    pq.add_argument(
        "--science-tool-max-targets",
        type=int,
        default=12,
        metavar="N",
        help="每个 science-tool QA 候选最多抽取多少个工具输入 target",
    )
    pq.add_argument(
        "--out",
        default="",
        help="写入 QA 文章目录的路径（仅单篇输入时可显式覆盖；默认写到 data/output/qa/<timestamp>/<discipline>/<article>）",
    )
    pq.set_defaults(func=cmd_qa_build)

    pqv = sub.add_parser(
        "qa-viz",
        help="将 multihop_qa_output.json 渲染为 HTML",
    )
    pqv.add_argument("--input-dir", default="", help="QA 输出目录；目录下需包含 multihop_qa_output.json")
    pqv.add_argument("--input", default="", help="multihop_qa_output.json 路径")
    pqv.add_argument("--out", default="", help="输出 HTML 路径（默认与 JSON 同主文件名 .html）")
    pqv.add_argument(
        "--embed-assets",
        action="store_true",
        help="把 vis-network 脚本和题目相关图片内联进 HTML，便于单文件分享",
    )
    pqv.set_defaults(func=cmd_qa_viz)

    pqr = sub.add_parser(
        "qa-review-viz",
        help="将 multihop_qa_output.json 渲染为 gold 轨迹人工 rubric 评测 HTML",
    )
    pqr.add_argument("--input-dir", default="", help="QA 输出目录；目录下需包含 multihop_qa_output.json")
    pqr.add_argument("--input", default="", help="multihop_qa_output.json 路径")
    pqr.add_argument("--out", default="", help="输出 HTML 路径（默认同目录 trajectory_rubric_review.html）")
    pqr.set_defaults(func=cmd_qa_review_viz)

    prmp = sub.add_parser(
        "rewrite-manual-reference-paths",
        help="把 manual_reference_candidates.json 里的 source_media_paths 重写成相对论文目录的稳定路径",
    )
    prmp.add_argument(
        "--disciplines",
        nargs="+",
        required=True,
        help="要修复的学科目录名，例如 chemistry physics",
    )
    prmp.set_defaults(func=cmd_rewrite_manual_reference_paths)

    pbg = sub.add_parser(
        "batch-graph",
        help="按列表文件批量执行 extract + graph viz，并共用一个 graph 时间批次目录",
    )
    pbg.add_argument(
        "--list",
        default="",
        help="批量文章列表文件（默认：scimmr/construction/batch_articles.txt）；列表只接受 article",
    )
    pbg.add_argument("--discipline", required=True, help="所属学科；单学科批跑必须显式传入")
    pbg.add_argument("--model", default="", help=f"覆盖 TEXT_MODEL（默认 {TEXT_MODEL}）")
    pbg.add_argument(
        "--max-chars",
        type=int,
        default=120_000,
        metavar="N",
        help="正文拉平后最多保留字符数（0 表示不截断）",
    )
    pbg.add_argument(
        "--minimality-audit",
        action="store_true",
        help="建图后再调用 LLM 逐边检验必要性，写出 argument_graph.minimality_audit.json",
    )
    pbg.add_argument(
        "--stage1-plain-json",
        action="store_true",
        help="第一阶段跳过 structured output，直接走普通文本 JSON 生成与本地解析",
    )
    pbg.add_argument(
        "--debug-artifacts",
        action="store_true",
        help="额外写出 extract_debug.json，保留建图调试用的中间输入/原始输出",
    )
    pbg.add_argument("--hierarchical", action="store_true", help="分层树布局（较紧间距）")
    pbg.add_argument("--compact", action="store_true", help="力导向紧凑布局")
    pbg.add_argument("--physics", action="store_true", help="力导向持续模拟")
    pbg.add_argument("--max-label", type=int, default=42, help="节点标签最大显示长度")
    pbg.set_defaults(func=cmd_batch_graph)

    pbq = sub.add_parser(
        "batch-qa",
        help="扫描指定 graph 批次批量执行 qa-build + qa-viz，并共用一个 QA 时间批次目录",
    )
    pbq.add_argument("--discipline", required=True, help="所属学科；单学科批跑必须显式传入")
    pbq.add_argument(
        "--graph-batch",
        required=True,
        help="graph 批次时间戳或目录路径；时间戳会扫描 output/graph/<discipline>/<graph-batch>/*/argument_graph.json",
    )
    pbq.add_argument("--model", default="", help=f"覆盖 TEXT_MODEL（默认 {TEXT_MODEL}）")
    pbq.add_argument(
        "--references",
        default="",
        help="逗号分隔的引用 id（支持 figure_ref_* 与 table_ref_*）",
    )
    pbq.add_argument("--min-figures", type=int, default=2, metavar="N")
    pbq.add_argument("--max-figures", type=int, default=4, metavar="N")
    pbq.add_argument("--no-llm", action="store_true", help="不调用大模型，只输出子图与 gold_derivation")
    pbq.add_argument(
        "--micro-question-samples",
        type=int,
        default=3,
        metavar="N",
        help="每个 evidence 对话默认采样多少组局部小问题候选",
    )
    pbq.add_argument(
        "--qa-mode",
        choices=["default", "code_audit", "mixed_code_audit"],
        default="default",
        help="QA 构造模式；default 普通多跳 QA；code_audit 全部生成代码审计题；mixed_code_audit 按候选自动分流",
    )
    pbq.add_argument(
        "--code-audit-llm-gate",
        action="store_true",
        help="仅在 --qa-mode mixed_code_audit 下启用：只审主流程采样候选，先规则筛选，再用 LLM 判断是否适合 code-aware QA",
    )
    pbq.add_argument(
        "--code-audit-llm-max-candidates",
        type=int,
        default=4,
        metavar="N",
        help="启用 --code-audit-llm-gate 时，每篇文章最多送入 LLM gate 的规则召回候选数；最终 code-aware QA 数不超过主流程采样数的一半",
    )
    pbq.add_argument(
        "--science-tool-gate",
        action="store_true",
        help="仅在 --qa-mode mixed_code_audit 下启用：只保留需要真实科学工具执行的 code-aware QA 候选",
    )
    pbq.add_argument(
        "--science-tool-max-candidates",
        type=int,
        default=4,
        metavar="N",
        help="启用 --science-tool-gate 时，每篇文章最多送入 science-tool gate 的规则召回候选数",
    )
    pbq.add_argument(
        "--science-tool-enable-web",
        action="store_true",
        help="启用 science-tool gate 后允许 retrieval 阶段访问公开网络来源；默认只使用论文局部可解析输入",
    )
    pbq.add_argument(
        "--science-tool-max-targets",
        type=int,
        default=12,
        metavar="N",
        help="每个 science-tool QA 候选最多抽取多少个工具输入 target",
    )
    pbq.add_argument(
        "--embed-assets",
        action="store_true",
        help="把 vis-network 脚本和题目相关图片内联进 HTML，便于单文件分享",
    )
    pbq.set_defaults(func=cmd_batch_qa)

    pam = sub.add_parser(
        "audit-mix",
        help="扫描 argument_graph.json 中 claim 的混合支撑情况",
    )
    pam.add_argument("--root", default="", help="包含每篇文章输出子目录的根目录")
    pam.add_argument("--verbose", action="store_true", help="打印命中的详细 claim")
    pam.add_argument("--pattern-b", action="store_true", help="额外统计链式并行证据模式")
    pam.set_defaults(func=cmd_audit_mix)

    pmr = sub.add_parser(
        "manual-ref-review",
        help="启动本地网页服务，对论文 PDF 手工框选图表候选并粘贴 caption",
    )
    pmr.add_argument(
        "--root",
        required=True,
        help="学科目录根路径；会递归扫描其中包含 content_list_v2.json 和 *_origin.pdf/origin.pdf 的论文目录",
    )
    pmr.add_argument(
        "--exclude-root",
        action="append",
        default=[],
        help="排除另一个根目录下同名或同相对路径的论文；可重复传入",
    )
    pmr.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    pmr.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    pmr.add_argument(
        "--prewarm-pages",
        action="store_true",
        help="启动后后台预渲染 PDF 页到磁盘缓存，后续打开文章更快",
    )
    pmr.add_argument(
        "--shard-index",
        type=int,
        default=1,
        help="当前人工标注分片编号，1-based（默认 1）",
    )
    pmr.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="人工标注总分片数；大于 1 时页面只显示当前分片论文（默认 1）",
    )
    pmr.set_defaults(func=cmd_manual_ref_review)

    ptor = sub.add_parser(
        "title-override-review",
        help="启动本地网页服务，审阅 PDF 并直接编辑文章标题 override CSV",
    )
    ptor.add_argument(
        "--csv",
        required=True,
        help="标题 override CSV 路径，例如 data/output/evaluation/article_title_manual_overrides.csv",
    )
    ptor.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    ptor.add_argument("--port", type=int, default=8766, help="监听端口（默认 8766）")
    ptor.set_defaults(func=cmd_title_override_review)

    psfr = sub.add_parser(
        "benchmark-subfigure-review",
        help="启动本地网页服务，逐张标注 benchmark 图片里的子图数量",
    )
    psfr.add_argument(
        "--root",
        required=True,
        help="benchmark 根目录，例如 data/output/qa/benchmark",
    )
    psfr.add_argument(
        "--annotations",
        default="",
        help="标注结果 JSON 路径；默认写到 <root>/subfigure_annotations.json",
    )
    psfr.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    psfr.add_argument("--port", type=int, default=8767, help="监听端口（默认 8767）")
    psfr.set_defaults(func=cmd_benchmark_subfigure_review)

    pme = sub.add_parser(
        "manual-ref-export-bundle",
        help="把某个人工标注分片导出成 zip，分发给他人在自己机器上标注",
    )
    pme.add_argument(
        "--root",
        required=True,
        help="学科目录根路径；会递归扫描其中包含 content_list_v2.json 和 *_origin.pdf/origin.pdf 的论文目录",
    )
    pme.add_argument("--out", required=True, help="输出 zip 路径")
    pme.add_argument(
        "--shard-index",
        type=int,
        default=1,
        help="导出的分片编号，1-based（默认 1）",
    )
    pme.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="导出的总分片数；按论文目录相对路径排序后稳定均分（默认 1）",
    )
    pme.set_defaults(func=cmd_manual_ref_export_bundle)

    pmpr = sub.add_parser(
        "manual-ref-pack-results",
        help="在分发出去的标注目录里打包 manual_reference_candidates 结果，便于回传",
    )
    pmpr.add_argument(
        "--root",
        required=True,
        help="本地标注目录根路径；通常是解压后的学科根目录",
    )
    pmpr.add_argument("--out", required=True, help="输出结果 zip 路径")
    pmpr.set_defaults(func=cmd_manual_ref_pack_results)

    pmir = sub.add_parser(
        "manual-ref-import-results",
        help="把他人回传的人工标注结果 zip 导回原始论文目录",
    )
    pmir.add_argument(
        "--root",
        required=True,
        help="原始学科目录根路径；会按论文相对路径把结果导回各自目录",
    )
    pmir.add_argument("--bundle", required=True, help="回传结果 zip 路径")
    pmir.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖 root 下已存在的 manual_reference_candidates 目录",
    )
    pmir.set_defaults(func=cmd_manual_ref_import_results)

    ns = p.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    sys.exit(main())
