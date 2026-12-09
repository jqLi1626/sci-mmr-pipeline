#!/usr/bin/env python3
"""Localize graph/QA output paths and media references so bundles are self-contained."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scimmr.construction.shared.reference_nodes import resolve_reference_media_paths

_TARGET_JSON_NAMES = {"argument_graph.json", "multihop_qa_output.json"}
_REFERENCE_TYPES = {"figure_ref", "table_ref"}
_QA_JSON_NAME = "multihop_qa_output.json"
_GRAPH_JSON_NAME = "argument_graph.json"


@dataclass
class MigrationStats:
    scanned_files: int = 0
    changed_files: int = 0
    written_files: int = 0
    localized_values: int = 0
    copied_files: int = 0
    unresolved_values: int = 0
    unresolved_examples: list[str] = field(default_factory=list)


def _same_file(path_a: Path, path_b: Path) -> bool:
    try:
        return path_a.exists() and path_b.exists() and path_a.samefile(path_b)
    except OSError:
        return False


def _article_dir_for_json(json_path: Path) -> Path:
    if json_path.name == "argument_graph.json":
        return json_path.parent
    parent = json_path.parent
    if parent.name.startswith("candidate_"):
        if parent.parent.name == "candidates":
            return parent.parent.parent
        return parent.parent
    return parent


def _iter_target_json_paths(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("**/*.json") if path.name in _TARGET_JSON_NAMES)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _paper_inputs_root() -> Path:
    return _repo_root() / "data" / "paper_inputs"


def _normalize_input_article_name(name: str) -> str:
    trimmed = str(name or "").strip()
    if trimmed.endswith("_parsed"):
        return trimmed[:-7]
    return trimmed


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


def _copy_media_file(
    source_path: Path,
    *,
    target_media_dir: Path,
    copy_cache: dict[Path, Path],
    stats: MigrationStats,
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
        stats.copied_files += 1
    resolved_candidate = candidate.resolve()
    copy_cache[resolved_source] = resolved_candidate
    return resolved_candidate


def _relpath_from_base(target_path: Path, *, base_dir: Path) -> str:
    return os.path.relpath(target_path.resolve(), start=base_dir.resolve()).replace("\\", "/")


def _legacy_absolute_path_candidates(path: Path) -> list[Path]:
    try:
        idx = path.parts.index("paper_inputs")
    except ValueError:
        return []
    root = Path(*path.parts[: idx + 1])
    tail = list(path.parts[idx + 1 :])
    if not tail:
        return []
    candidates: list[Path] = []
    discipline = tail[0]
    if discipline.endswith("_candidate") and len(tail) >= 2:
        candidates.append(root / discipline[: -len("_candidate")] / Path(*tail[1:]))
    if len(tail) >= 3 and tail[1] == "output_results":
        candidates.append(root / tail[0] / Path(*tail[2:]))
    if discipline == "02_parsed_docs" and len(tail) >= 2 and root.is_dir():
        article = tail[1]
        rest = tail[2:]
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name != "02_parsed_docs":
                candidates.append(child / article / Path(*rest))
    if discipline == "other" and len(tail) >= 2 and root.is_dir():
        article = tail[1]
        rest = tail[2:]
        for child in sorted(root.iterdir()):
            if child.is_dir():
                candidates.append(child / article / Path(*rest))
    deduped: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(resolved)
    return deduped


def _resolve_existing_path(raw: str, *, json_dir: Path, article_dir: Path) -> Path | None:
    raw_path = Path(raw).expanduser()
    if raw_path.is_absolute():
        for candidate in [raw_path, *_legacy_absolute_path_candidates(raw_path)]:
            if candidate.exists():
                return candidate.resolve()
        return None
    for base_dir in (json_dir, article_dir):
        candidate = (base_dir / raw_path).resolve()
        if candidate.exists():
            return candidate
    return None


def _resolve_content_list_path(
    raw: str,
    *,
    json_dir: Path,
    article_dir: Path,
    data: dict[str, Any],
) -> Path | None:
    resolved = _resolve_existing_path(raw, json_dir=json_dir, article_dir=article_dir)
    if resolved is not None:
        return resolved
    root = _paper_inputs_root()
    if not root.is_dir():
        return None
    article = _normalize_input_article_name(str(data.get("article_id") or article_dir.name))
    discipline_hint = str(data.get("discipline") or "").strip()
    if discipline_hint:
        disciplines = [discipline_hint]
    else:
        disciplines = sorted(path.name for path in root.iterdir() if path.is_dir())
    for discipline in disciplines:
        for candidate in _candidate_content_list_paths(root, discipline, article):
            if candidate.is_file():
                return candidate.resolve()
    return None


def _output_root_for_path(path: Path) -> Path | None:
    for candidate in [path.resolve(), *path.resolve().parents]:
        if candidate.name == "output":
            return candidate
    return None


def _resolve_source_graph_path(
    raw: str,
    *,
    json_path: Path,
    json_dir: Path,
    article_dir: Path,
    data: dict[str, Any],
) -> Path | None:
    resolved = _resolve_existing_path(raw, json_dir=json_dir, article_dir=article_dir)
    if resolved is not None:
        return resolved
    sibling = article_dir / _GRAPH_JSON_NAME
    if sibling.is_file():
        return sibling.resolve()
    output_root = _output_root_for_path(json_path)
    if output_root is None:
        return None
    article = _normalize_input_article_name(str(data.get("article_id") or article_dir.name))
    discipline = str(data.get("discipline") or "").strip()
    graph_root = output_root / "graph"
    if not graph_root.is_dir():
        return None
    if discipline:
        search_roots = [graph_root / discipline]
    else:
        search_roots = sorted(path for path in graph_root.iterdir() if path.is_dir())
    for search_root in search_roots:
        if not search_root.is_dir():
            continue
        direct = search_root / article / _GRAPH_JSON_NAME
        if direct.is_file():
            return direct.resolve()
        matches = sorted(search_root.glob(f"**/{article}/{_GRAPH_JSON_NAME}"))
        for match in matches:
            if match.is_file():
                return match.resolve()
    fallback_matches = sorted(output_root.glob(f"**/{article}/{_GRAPH_JSON_NAME}"))
    for match in fallback_matches:
        if match.is_file() and "qa" not in match.parts:
            return match.resolve()
    return None


def _resolve_existing_media_paths(raw: str, *, json_dir: Path, article_dir: Path) -> list[Path]:
    raw_path = Path(raw).expanduser()
    if raw_path.is_absolute():
        for candidate in [raw_path, *_legacy_absolute_path_candidates(raw_path)]:
            if candidate.is_file():
                return [candidate.resolve()]
        return []
    for base_dir in (json_dir, article_dir):
        resolved = resolve_reference_media_paths({"media_path": raw}, base_dir=base_dir)
        existing = [path for path in resolved if path.is_file()]
        if existing:
            return existing
    return []


def _localize_node(
    node: dict[str, Any],
    *,
    json_dir: Path,
    article_dir: Path,
    json_path: Path,
    copy_cache: dict[Path, Path],
    stats: MigrationStats,
) -> tuple[dict[str, Any], bool]:
    patch = dict(node)
    changed = False
    target_media_dir = article_dir / "reference_media"
    for key in ("media_path", "source_media_paths"):
        raw = node.get(key)
        if isinstance(raw, str) and raw.strip():
            resolved = _resolve_existing_media_paths(raw.strip(), json_dir=json_dir, article_dir=article_dir)
            if not resolved:
                stats.unresolved_values += 1
                if len(stats.unresolved_examples) < 100:
                    stats.unresolved_examples.append(f"{json_path}:{key}:{raw.strip()}")
                continue
            localized = _relpath_from_base(
                _copy_media_file(resolved[0], target_media_dir=target_media_dir, copy_cache=copy_cache, stats=stats),
                base_dir=json_dir,
            )
            if localized != raw:
                patch[key] = localized
                changed = True
                stats.localized_values += 1
        elif isinstance(raw, list):
            localized_values: list[str] = []
            seen: set[str] = set()
            missing = False
            for item in raw:
                value = str(item).strip()
                if not value:
                    continue
                resolved = _resolve_existing_media_paths(value, json_dir=json_dir, article_dir=article_dir)
                if not resolved:
                    stats.unresolved_values += 1
                    if len(stats.unresolved_examples) < 100:
                        stats.unresolved_examples.append(f"{json_path}:{key}:{value}")
                    missing = True
                    continue
                localized = _relpath_from_base(
                    _copy_media_file(resolved[0], target_media_dir=target_media_dir, copy_cache=copy_cache, stats=stats),
                    base_dir=json_dir,
                )
                if localized in seen:
                    continue
                seen.add(localized)
                localized_values.append(localized)
            if localized_values and localized_values != raw:
                patch[key] = localized_values
                changed = True
                stats.localized_values += len(localized_values)
            elif missing:
                changed = changed or False
    return patch, changed


def _localize_node_list(
    nodes: list[Any],
    *,
    json_dir: Path,
    article_dir: Path,
    json_path: Path,
    copy_cache: dict[Path, Path],
    stats: MigrationStats,
) -> tuple[list[Any], bool]:
    patched_nodes: list[Any] = []
    changed = False
    for node in nodes:
        if not isinstance(node, dict):
            patched_nodes.append(node)
            continue
        node_type = str(node.get("type") or "").strip().lower()
        if node_type not in _REFERENCE_TYPES:
            patched_nodes.append(dict(node))
            continue
        patched, node_changed = _localize_node(
            node,
            json_dir=json_dir,
            article_dir=article_dir,
            json_path=json_path,
            copy_cache=copy_cache,
            stats=stats,
        )
        patched_nodes.append(patched)
        changed = changed or node_changed
    return patched_nodes, changed


def _localize_nested_path_keys(
    value: Any,
    *,
    json_path: Path,
    json_dir: Path,
    article_dir: Path,
    data: dict[str, Any],
    stats: MigrationStats,
) -> tuple[Any, bool]:
    if isinstance(value, list):
        patched_items: list[Any] = []
        changed = False
        for item in value:
            patched_item, item_changed = _localize_nested_path_keys(
                item,
                json_path=json_path,
                json_dir=json_dir,
                article_dir=article_dir,
                data=data,
                stats=stats,
            )
            patched_items.append(patched_item)
            changed = changed or item_changed
        return patched_items, changed
    if not isinstance(value, dict):
        return value, False

    out = dict(value)
    changed = False
    for key, raw in value.items():
        if isinstance(raw, str) and raw.strip():
            resolved: Path | None = None
            if key == "source_graph":
                resolved = _resolve_source_graph_path(
                    raw.strip(),
                    json_path=json_path,
                    json_dir=json_dir,
                    article_dir=article_dir,
                    data=data,
                )
            elif key == "source_retrieval_artifact":
                resolved = _resolve_existing_path(raw.strip(), json_dir=json_dir, article_dir=article_dir)
                if resolved is None:
                    resolved = _resolve_source_graph_path(
                        raw.strip(),
                        json_path=json_path,
                        json_dir=json_dir,
                        article_dir=article_dir,
                        data=data,
                    )
            elif key == "markdown_path_used":
                resolved = _resolve_existing_path(raw.strip(), json_dir=json_dir, article_dir=article_dir)
            if resolved is not None:
                localized = _relpath_from_base(resolved, base_dir=json_dir)
                if localized != raw:
                    out[key] = localized
                    changed = True
                    stats.localized_values += 1
                    continue
        patched_child, child_changed = _localize_nested_path_keys(
            raw,
            json_path=json_path,
            json_dir=json_dir,
            article_dir=article_dir,
            data=data,
            stats=stats,
        )
        if child_changed:
            out[key] = patched_child
            changed = True
    return out, changed


def _localize_payload(data: dict[str, Any], *, json_path: Path, stats: MigrationStats) -> tuple[dict[str, Any], bool]:
    json_dir = json_path.parent
    article_dir = _article_dir_for_json(json_path)
    copy_cache: dict[Path, Path] = {}
    out = dict(data)
    changed = False

    raw_content_list_path = str(out.get("content_list_path") or "").strip()
    if raw_content_list_path:
        resolved_content_list = _resolve_content_list_path(
            raw_content_list_path,
            json_dir=json_dir,
            article_dir=article_dir,
            data=out,
        )
        if resolved_content_list is not None:
            localized_content_list = _relpath_from_base(resolved_content_list, base_dir=json_dir)
            if localized_content_list != raw_content_list_path:
                out["content_list_path"] = localized_content_list
                changed = True
                stats.localized_values += 1
        else:
            out["content_list_path"] = ""
            changed = True
            stats.localized_values += 1

    if json_path.name == _QA_JSON_NAME:
        raw_source_graph = str(out.get("source_graph") or "").strip()
        if raw_source_graph:
            resolved_source_graph = _resolve_source_graph_path(
                raw_source_graph,
                json_path=json_path,
                json_dir=json_dir,
                article_dir=article_dir,
                data=out,
            )
            if resolved_source_graph is not None:
                localized_source_graph = _relpath_from_base(resolved_source_graph, base_dir=json_dir)
                if localized_source_graph != raw_source_graph:
                    out["source_graph"] = localized_source_graph
                    changed = True
                    stats.localized_values += 1
        localized_json_path = _relpath_from_base(json_path, base_dir=json_dir)
        if str(out.get("output_json_path") or "").strip() != localized_json_path:
            out["output_json_path"] = localized_json_path
            changed = True
            stats.localized_values += 1
        localized_html_path = _relpath_from_base(json_path.with_suffix(".html"), base_dir=json_dir)
        if str(out.get("output_html_path") or "").strip() != localized_html_path:
            out["output_html_path"] = localized_html_path
            changed = True
            stats.localized_values += 1

    nodes = out.get("nodes")
    if isinstance(nodes, list):
        patched_nodes, nodes_changed = _localize_node_list(
            nodes,
            json_dir=json_dir,
            article_dir=article_dir,
            json_path=json_path,
            copy_cache=copy_cache,
            stats=stats,
        )
        if nodes_changed:
            out["nodes"] = patched_nodes
            changed = True

    subgraph = out.get("subgraph")
    if isinstance(subgraph, dict) and isinstance(subgraph.get("nodes"), list):
        patched_nodes, nodes_changed = _localize_node_list(
            list(subgraph.get("nodes") or []),
            json_dir=json_dir,
            article_dir=article_dir,
            json_path=json_path,
            copy_cache=copy_cache,
            stats=stats,
        )
        if nodes_changed:
            out["subgraph"] = {**subgraph, "nodes": patched_nodes}
            changed = True

    candidates = out.get("question_candidates")
    if isinstance(candidates, list):
        patched_candidates: list[Any] = []
        candidates_changed = False
        for candidate in candidates:
            if not isinstance(candidate, dict):
                patched_candidates.append(candidate)
                continue
            subgraph = candidate.get("subgraph")
            if not isinstance(subgraph, dict) or not isinstance(subgraph.get("nodes"), list):
                patched_candidates.append(dict(candidate))
                continue
            patched_nodes, nodes_changed = _localize_node_list(
                list(subgraph.get("nodes") or []),
                json_dir=json_dir,
                article_dir=article_dir,
                json_path=json_path,
                copy_cache=copy_cache,
                stats=stats,
            )
            patched_candidate = dict(candidate)
            if nodes_changed:
                patched_candidate["subgraph"] = {**subgraph, "nodes": patched_nodes}
                candidates_changed = True

            candidate_id = str(candidate.get("candidate_id") or "").strip()
            if candidate_id:
                candidate_root = article_dir / "candidates" if (article_dir / "candidates").is_dir() else article_dir
                candidate_json_path = candidate_root / candidate_id / _QA_JSON_NAME
                candidate_html_path = candidate_json_path.with_suffix(".html")
                localized_candidate_json_path = _relpath_from_base(candidate_json_path, base_dir=json_dir)
                localized_candidate_html_path = _relpath_from_base(candidate_html_path, base_dir=json_dir)
                if str(patched_candidate.get("output_json_path") or "").strip() != localized_candidate_json_path:
                    patched_candidate["output_json_path"] = localized_candidate_json_path
                    candidates_changed = True
                    stats.localized_values += 1
                if str(patched_candidate.get("output_html_path") or "").strip() != localized_candidate_html_path:
                    patched_candidate["output_html_path"] = localized_candidate_html_path
                    candidates_changed = True
                    stats.localized_values += 1
            raw_candidate_source_graph = str(candidate.get("source_graph") or "").strip()
            if raw_candidate_source_graph:
                resolved_candidate_source_graph = _resolve_source_graph_path(
                    raw_candidate_source_graph,
                    json_path=json_path,
                    json_dir=json_dir,
                    article_dir=article_dir,
                    data=patched_candidate,
                )
                if resolved_candidate_source_graph is not None:
                    localized_candidate_source_graph = _relpath_from_base(
                        resolved_candidate_source_graph,
                        base_dir=json_dir,
                    )
                    if localized_candidate_source_graph != raw_candidate_source_graph:
                        patched_candidate["source_graph"] = localized_candidate_source_graph
                        candidates_changed = True
                        stats.localized_values += 1
            patched_candidates.append(patched_candidate)
        if candidates_changed:
            out["question_candidates"] = patched_candidates
            changed = True

    out, nested_changed = _localize_nested_path_keys(
        out,
        json_path=json_path,
        json_dir=json_dir,
        article_dir=article_dir,
        data=out,
        stats=stats,
    )
    changed = changed or nested_changed

    return out, changed


def migrate_roots(roots: list[Path], *, write: bool) -> MigrationStats:
    stats = MigrationStats()
    for root in roots:
        for json_path in _iter_target_json_paths(root):
            stats.scanned_files += 1
            data = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            patched, changed = _localize_payload(data, json_path=json_path, stats=stats)
            if not changed:
                continue
            stats.changed_files += 1
            if write:
                json_path.write_text(json.dumps(patched, ensure_ascii=False, indent=2), encoding="utf-8")
                stats.written_files += 1
    return stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots",
        nargs="*",
        default=["data/output"],
        help="directories to scan for argument_graph.json and multihop_qa_output.json",
    )
    parser.add_argument("--write", action="store_true", help="persist changes instead of dry-run")
    return parser.parse_args()


def main() -> int:
    ns = _parse_args()
    roots = [Path(raw).expanduser().resolve() for raw in ns.roots]
    stats = migrate_roots(roots, write=bool(ns.write))
    mode = "write" if ns.write else "dry-run"
    print(
        json.dumps(
            {
                "mode": mode,
                "roots": [str(root) for root in roots],
                "scanned_files": stats.scanned_files,
                "changed_files": stats.changed_files,
                "written_files": stats.written_files,
                "localized_values": stats.localized_values,
                "copied_files": stats.copied_files,
                "unresolved_values": stats.unresolved_values,
                "unresolved_examples": stats.unresolved_examples,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if stats.unresolved_values == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
