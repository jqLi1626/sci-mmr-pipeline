"""Export auditable original-paper locations for the current Bench-235 subgraphs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

from scimmr.construction.shared.article_dir_names import extract_article_id_from_dirname
from scimmr.construction.shared.manual_reference_candidates import resolve_manual_reference_media_path


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SAMPLE_LIST = REPO_ROOT / "data/output/bench_list/sci_mmr_235_sample_list.csv"
DEFAULT_SOURCE_MAPPING = (
    REPO_ROOT
    / "data/output/evaluation/source_mapping"
    / "sci_mmr_235_canonical_source_mapping.csv"
)
DEFAULT_TAXONOMY = REPO_ROOT / "data/output/evaluation/full_corpus_article_taxonomy_online.csv"
DEFAULT_PAPER_ROOT = REPO_ROOT / "data/paper_inputs"
DEFAULT_GRAPH_ROOT = REPO_ROOT / "data/output/graph"
DEFAULT_QA_ROOT = REPO_ROOT / "data/output/qa"
DEFAULT_OUTPUT = REPO_ROOT / "data/output/bench_list/sci_mmr_235_subgraph_source_locations.json"

REFERENCE_TYPES = {"figure_ref", "table_ref"}
DISCIPLINES = {"biology", "chemistry", "computer", "physics"}
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from",
    "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "these", "this", "those", "to", "using", "was", "were", "which", "with",
}


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        cleaned = _normalize_space(data)
        if cleaned:
            self.parts.append(cleaned)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _normalize_space(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _normalize_text(text: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return _normalize_space(re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE))


def _normalize_caption_body(text: Any) -> str:
    cleaned = _normalize_space(text)
    cleaned = re.sub(r"^\d+\s+(?=(?:fig(?:ure)?|table)\b)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^(?:(?:extended\s+data|supplementary)\s+)?(?:fig(?:ure)?|table)\s*"
        r"(?:s?\d+[a-z]?)?\s*[:.)-]?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return _normalize_text(cleaned)


def _tokens(text: Any) -> list[str]:
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    raw = re.findall(r"[^\W_]+(?:[-./][^\W_]+)*", normalized, flags=re.UNICODE)
    return [
        token
        for token in raw
        if token not in STOPWORDS and (len(token) > 1 or token.isdigit() or re.fullmatch(r"[ivx]+", token))
    ]


def _path_for_output(path: Path | None) -> str | None:
    if path is None:
        return None
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _candidate_repo_relocations(path: Path) -> Iterable[Path]:
    parts = list(path.parts)
    for marker in ("data", "history"):
        if marker in parts:
            index = parts.index(marker)
            yield REPO_ROOT.joinpath(*parts[index:])


def _resolve_recorded_path(raw_path: Any, *, base_dir: Path | None = None) -> Path | None:
    text = str(raw_path or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
        candidates.extend(_candidate_repo_relocations(path))
    else:
        if base_dir is not None:
            candidates.append(base_dir / path)
        candidates.append(REPO_ROOT / path)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    return None


def _sample_tuple(row: dict[str, str]) -> tuple[str, str, str]:
    return row["discipline"], row["article"], row["candidate_id"]


def load_benchmark_rows(path: Path, *, expected_count: int = 235) -> list[dict[str, str]]:
    rows = _read_csv(path)
    keys = [row.get("key", "") for row in rows]
    if len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} benchmark rows, found {len(rows)} in {path}")
    if len(keys) != len(set(keys)) or any(not key for key in keys):
        raise ValueError(f"benchmark keys must be present and unique in {path}")
    return rows


def load_source_mapping(path: Path) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in _read_csv(path):
        key = str(row.get("key") or "").strip()
        if key:
            grouped[key].append(row)
    return grouped


def build_active_qa_index(
    qa_root: Path,
    wanted: set[tuple[str, str, str]],
) -> dict[tuple[str, str, str], list[Path]]:
    index: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    if not qa_root.is_dir():
        return index
    for path in qa_root.rglob("multihop_qa_output.json"):
        candidate_id = path.parent.name
        article_id = extract_article_id_from_dirname(path.parent.parent.name)
        discipline = next((part for part in path.parts if part in DISCIPLINES), "")
        key = (discipline, article_id, candidate_id)
        if key not in wanted:
            try:
                payload = _read_json(path)
                key = (
                    str(payload.get("discipline") or discipline),
                    str(payload.get("article_id") or article_id),
                    str(payload.get("candidate_id") or candidate_id),
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        if key in wanted:
            index[key].append(path.resolve())
    for paths in index.values():
        paths.sort(key=lambda item: ("/benchmark/" not in item.as_posix(), item.as_posix()))
    return index


def _qa_matches(payload: Any, row: dict[str, str]) -> bool:
    return bool(
        isinstance(payload, dict)
        and str(payload.get("article_id") or "") == row["article"]
        and str(payload.get("candidate_id") or "") == row["candidate_id"]
    )


def resolve_qa(
    row: dict[str, str],
    mapping_rows: list[dict[str, str]],
    active_index: dict[tuple[str, str, str], list[Path]],
) -> tuple[Path | None, dict[str, Any] | None, str]:
    def priority(item: dict[str, str]) -> tuple[int, int, str]:
        model = str(item.get("model") or "")
        model_rank = 0 if model == "gpt-5.5" else (1 if model.startswith("gpt") else 2)
        mode_rank = 0 if str(item.get("mode") or "") == "direct" else 1
        return model_rank, mode_rank, model

    seen_runs: set[Path] = set()
    for mapping_row in sorted(mapping_rows, key=priority):
        for run_field in ("canonical_run", "source_run"):
            run_path = _resolve_recorded_path(mapping_row.get(run_field))
            if run_path is None or run_path in seen_runs:
                continue
            seen_runs.add(run_path)
            try:
                run_record = _read_json(run_path)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
            qa_path = _resolve_recorded_path(run_record.get("qa_json"), base_dir=run_path.parent)
            if qa_path is None:
                continue
            try:
                payload = _read_json(qa_path)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
            if _qa_matches(payload, row):
                return qa_path, payload, f"{run_field}_recorded_qa_json"

    for qa_path in active_index.get(_sample_tuple(row), []):
        try:
            payload = _read_json(qa_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if _qa_matches(payload, row):
            return qa_path, payload, "active_qa_index_fallback"
    return None, None, "unresolved"


def build_graph_index(
    graph_root: Path,
    wanted: set[tuple[str, str]],
) -> dict[tuple[str, str], list[Path]]:
    index: dict[tuple[str, str], list[Path]] = defaultdict(list)
    if not graph_root.is_dir():
        return index
    for path in graph_root.rglob("argument_graph.json"):
        discipline = next((part for part in path.parts if part in DISCIPLINES), "")
        article_id = extract_article_id_from_dirname(path.parent.name)
        key = (discipline, article_id)
        if key not in wanted:
            try:
                payload = _read_json(path)
                key = (str(payload.get("discipline") or discipline), str(payload.get("article_id") or article_id))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        if key in wanted:
            index[key].append(path.resolve())
    for paths in index.values():
        paths.sort(key=lambda item: item.as_posix(), reverse=True)
    return index


def resolve_graph(
    qa_path: Path | None,
    qa_payload: dict[str, Any] | None,
    row: dict[str, str],
    graph_index: dict[tuple[str, str], list[Path]],
) -> tuple[Path | None, dict[str, Any] | None, str, str | None]:
    recorded = str((qa_payload or {}).get("source_graph") or "").strip() or None
    recorded_path = _resolve_recorded_path(recorded, base_dir=qa_path.parent if qa_path else None)
    if recorded_path is not None:
        try:
            return recorded_path, _read_json(recorded_path), "recorded_source_graph", recorded
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    for path in graph_index.get((row["discipline"], row["article"]), []):
        try:
            payload = _read_json(path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if str(payload.get("article_id") or row["article"]) == row["article"]:
            return path, payload, "active_graph_by_article_id_fallback", recorded
    return None, None, "unresolved", recorded


def load_taxonomy(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.is_file():
        return {}
    return {
        (row.get("discipline", ""), row.get("article_id", "")): row
        for row in _read_csv(path)
        if row.get("discipline") and row.get("article_id")
    }


def _paper_aliases(content_path: Path, paper_root: Path) -> set[str]:
    try:
        relative = content_path.relative_to(paper_root)
    except ValueError:
        return set()
    if len(relative.parts) < 2:
        return set()
    dirname = relative.parts[1]
    aliases = {dirname, extract_article_id_from_dirname(dirname)}
    if dirname.endswith("_parsed"):
        aliases.add(dirname[: -len("_parsed")])
    stem = content_path.name
    if stem.endswith("_content_list_v2.json"):
        aliases.add(stem[: -len("_content_list_v2.json")])
    return {alias for alias in aliases if alias}


def build_paper_index(paper_root: Path) -> dict[tuple[str, str], list[Path]]:
    index: dict[tuple[str, str], list[Path]] = defaultdict(list)
    if not paper_root.is_dir():
        return index
    for path in paper_root.rglob("*content_list_v2.json"):
        try:
            relative = path.relative_to(paper_root)
        except ValueError:
            continue
        if len(relative.parts) < 2 or relative.parts[0] not in DISCIPLINES:
            continue
        for alias in _paper_aliases(path, paper_root):
            index[(relative.parts[0], alias)].append(path.resolve())
    for paths in index.values():
        paths.sort(key=_content_path_rank, reverse=True)
    return index


def _content_path_rank(path: Path) -> tuple[int, int, int, str]:
    manual = path.parent / "manual_reference_candidates/manual_reference_candidates.json"
    exact_name = path.name == "content_list_v2.json"
    shallow = "vlm" not in path.parts
    return int(manual.is_file()), int(exact_name), int(shallow), path.as_posix()


def _nearby_content_lists(directory: Path | None) -> list[Path]:
    if directory is None or not directory.is_dir():
        return []
    candidates = list(directory.glob("*content_list_v2.json"))
    vlm = directory / "vlm"
    if vlm.is_dir():
        candidates.extend(vlm.glob("*content_list_v2.json"))
    return [path.resolve() for path in candidates if path.is_file()]


def _paper_dir_for_content(content_path: Path, paper_root: Path) -> Path:
    try:
        relative = content_path.relative_to(paper_root)
    except ValueError:
        return content_path.parent
    if len(relative.parts) >= 2:
        return paper_root / relative.parts[0] / relative.parts[1]
    return content_path.parent


def _first_existing(paths: Iterable[Path]) -> Path | None:
    return next((path.resolve() for path in paths if path.is_file()), None)


def locate_paper(
    row: dict[str, str],
    taxonomy_row: dict[str, str] | None,
    graph_path: Path | None,
    graph_payload: dict[str, Any] | None,
    paper_index: dict[tuple[str, str], list[Path]],
    paper_root: Path,
) -> dict[str, Path | str | None]:
    candidates: list[tuple[int, Path, str]] = []
    graph_content = _resolve_recorded_path(
        (graph_payload or {}).get("content_list_path"),
        base_dir=graph_path.parent if graph_path else None,
    )
    if graph_content:
        candidates.append((100, graph_content, "graph_content_list_path"))

    taxonomy_markdown = _resolve_recorded_path((taxonomy_row or {}).get("source_markdown_path"))
    for content_path in _nearby_content_lists(taxonomy_markdown.parent if taxonomy_markdown else None):
        candidates.append((90, content_path, "taxonomy_source_directory"))
    for content_path in paper_index.get((row["discipline"], row["article"]), []):
        candidates.append((80, content_path, "paper_input_article_index"))

    deduplicated: dict[Path, tuple[int, str]] = {}
    for priority, content_path, method in candidates:
        current = deduplicated.get(content_path)
        if current is None or priority > current[0]:
            deduplicated[content_path] = (priority, method)
    ranked = sorted(
        deduplicated.items(),
        key=lambda item: (item[1][0], _content_path_rank(item[0])),
        reverse=True,
    )
    content_path = ranked[0][0] if ranked else None
    method = ranked[0][1][1] if ranked else "unresolved"
    if content_path is None:
        return {
            "paper_dir": None,
            "content_list": None,
            "markdown": taxonomy_markdown,
            "pdf": None,
            "method": method,
        }

    paper_dir = _paper_dir_for_content(content_path, paper_root)
    markdown = taxonomy_markdown or _first_existing(sorted(paper_dir.glob("*.md")))
    pdf_search_dirs = [content_path.parent]
    if paper_dir != content_path.parent:
        pdf_search_dirs.append(paper_dir)
    pdf_candidates: list[Path] = []
    for directory in pdf_search_dirs:
        pdf_candidates.extend(sorted(directory.glob("*_origin.pdf")))
        pdf_candidates.extend(sorted(directory.glob("origin.pdf")))
        pdf_candidates.extend(sorted(directory.glob("*.pdf")))
    pdf = _first_existing(pdf_candidates)
    return {
        "paper_dir": paper_dir.resolve(),
        "content_list": content_path.resolve(),
        "markdown": markdown,
        "pdf": pdf,
        "method": method,
    }


def load_manual_candidates(content_path: Path | None) -> tuple[list[dict[str, Any]], Path | None]:
    if content_path is None:
        return [], None
    path = content_path.parent / "manual_reference_candidates/manual_reference_candidates.json"
    if not path.is_file():
        return [], path
    raw = _read_json(path)
    return ([dict(item) for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []), path


def _node_media_values(node: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for source in (node, node.get("attributes") if isinstance(node.get("attributes"), dict) else {}):
        for key in ("media_path", "image_path"):
            value = source.get(key)
            if value:
                values.append(str(value))
        for key in ("source_media_paths", "media_paths"):
            raw = source.get(key)
            if isinstance(raw, list):
                values.extend(str(item) for item in raw if item)
    return values


def _candidate_media_paths(candidate: dict[str, Any], content_path: Path) -> list[Path]:
    paper_artifact_dir = content_path.parent
    paths: list[Path] = []
    for raw in candidate.get("source_media_paths") or []:
        resolved = resolve_manual_reference_media_path(paper_artifact_dir, raw)
        if resolved.is_file():
            paths.append(resolved)
    media_dir = paper_artifact_dir / "manual_reference_candidates/media"
    candidate_id = str(candidate.get("candidate_id") or "")
    if media_dir.is_dir() and candidate_id:
        paths.extend(path.resolve() for path in media_dir.glob(f"{candidate_id}.*") if path.is_file())
    return list(dict.fromkeys(paths))


def _sha256(path: Path, cache: dict[Path, str]) -> str:
    if path not in cache:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        cache[path] = digest.hexdigest()
    return cache[path]


def _token_f1(left: Any, right: Any) -> float:
    left_tokens, right_tokens = set(_tokens(left)), set(_tokens(right))
    if not left_tokens or not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens)
    precision = overlap / len(right_tokens)
    recall = overlap / len(left_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _reference_score(node: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, str]:
    node_caption = str(node.get("caption_text") or node.get("label") or "")
    candidate_caption = str(candidate.get("caption_text") or "")
    full_left, full_right = _normalize_text(node_caption), _normalize_text(candidate_caption)
    body_left, body_right = _normalize_caption_body(node_caption), _normalize_caption_body(candidate_caption)
    if full_left and full_left == full_right:
        return 1.0, "exact_caption"
    if body_left and body_left == body_right:
        return 0.96, "exact_caption_body_with_label_drift"
    token_score = _token_f1(body_left, body_right)
    sequence_score = SequenceMatcher(None, body_left, body_right).ratio() if body_left and body_right else 0.0
    node_citation = str(node.get("citation_hint") or (node.get("attributes") or {}).get("citation") or "")
    candidate_citation = str(candidate.get("citation_hint") or "")
    citation_score = float(bool(_normalize_text(node_citation)) and _normalize_text(node_citation) == _normalize_text(candidate_citation))
    type_score = float(str(node.get("type") or "") == str(candidate.get("ref_type") or ""))
    score = 0.62 * token_score + 0.23 * sequence_score + 0.10 * citation_score + 0.05 * type_score
    return score, "caption_citation_similarity"


def _manual_location(candidate: dict[str, Any], content_path: Path) -> dict[str, Any]:
    media_paths = _candidate_media_paths(candidate, content_path)
    pages = [int(value) for value in candidate.get("source_pages") or [] if str(value).isdigit() and int(value) > 0]
    page_index = int(candidate.get("page_index") or 0)
    if not pages and page_index > 0:
        pages = [page_index]
    return {
        "pdf_pages": pages,
        "primary_pdf_page": pages[0] if pages else None,
        "source_block_index_0_based": candidate.get("source_block_index"),
        "source_bboxes": candidate.get("source_bboxes") or [],
        "doc_order": candidate.get("doc_order"),
        "media_paths": [_path_for_output(path) for path in media_paths],
    }


def match_reference_node(
    node: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    qa_path: Path,
    content_path: Path,
    hash_cache: dict[Path, str] | None = None,
) -> dict[str, Any]:
    hash_cache = hash_cache if hash_cache is not None else {}
    node_media_raw = _node_media_values(node)
    node_media_paths = [
        resolved
        for raw in node_media_raw
        if (resolved := _resolve_recorded_path(raw, base_dir=qa_path.parent)) is not None
    ]
    media_candidate_ids: set[str] = set()
    for raw in node_media_raw:
        match = re.search(r"(manual_cand_\d+)", Path(raw).stem, flags=re.IGNORECASE)
        if match:
            media_candidate_ids.add(match.group(1).casefold())

    direct_id_matches = [
        candidate
        for candidate in candidates
        if str(candidate.get("candidate_id") or "").casefold() in media_candidate_ids
    ]
    candidate_pool = direct_id_matches if direct_id_matches else candidates
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for candidate in candidate_pool:
        candidate_id = str(candidate.get("candidate_id") or "")
        if candidate_id.casefold() in media_candidate_ids:
            scored.append((1.0, "candidate_id_from_media_path", candidate))
            continue
        candidate_media = _candidate_media_paths(candidate, content_path)
        hash_match = any(
            _sha256(left, hash_cache) == _sha256(right, hash_cache)
            for left in node_media_paths
            for right in candidate_media
        )
        if hash_match:
            scored.append((1.0, "media_sha256", candidate))
            continue
        score, method = _reference_score(node, candidate)
        if str(node.get("type") or "") != str(candidate.get("ref_type") or ""):
            score *= 0.65
        scored.append((score, method, candidate))
    scored.sort(key=lambda item: (item[0], -int(item[2].get("doc_order") or 10**9)), reverse=True)

    best = scored[0] if scored else None
    if best is None or best[0] < 0.34:
        status, confidence = "unresolved", "none"
    elif best[1] in {"candidate_id_from_media_path", "media_sha256", "exact_caption"}:
        status, confidence = "exact", "high"
    else:
        status = "approximate"
        margin = best[0] - (scored[1][0] if len(scored) > 1 else 0.0)
        confidence = "high" if best[0] >= 0.78 and margin >= 0.08 else ("medium" if best[0] >= 0.55 else "low")

    matched_candidate = best[2] if best and status != "unresolved" else None
    alternatives = [
        {
            "manual_candidate_id": str(candidate.get("candidate_id") or ""),
            "score": round(score, 4),
            "method": method,
            "citation_hint": candidate.get("citation_hint"),
            "primary_pdf_page": (candidate.get("source_pages") or [candidate.get("page_index") or None])[0],
        }
        for score, method, candidate in scored[:3]
        if matched_candidate is None or candidate is not matched_candidate
    ]
    return {
        "node_id": node.get("id"),
        "node_type": node.get("type"),
        "label": node.get("label"),
        "citation": node.get("citation_hint") or (node.get("attributes") or {}).get("citation"),
        "caption_text": node.get("caption_text"),
        "match": {
            "status": status,
            "confidence": confidence,
            "method": best[1] if best else "no_manual_candidates",
            "score": round(best[0], 4) if best else 0.0,
        },
        "manual_candidate_id": matched_candidate.get("candidate_id") if matched_candidate else None,
        "manual_ref_type": matched_candidate.get("ref_type") if matched_candidate else None,
        "manual_citation_hint": matched_candidate.get("citation_hint") if matched_candidate else None,
        "manual_caption_text": matched_candidate.get("caption_text") if matched_candidate else None,
        "location": _manual_location(matched_candidate, content_path) if matched_candidate else None,
        "alternatives": alternatives if confidence != "high" else [],
    }


def _inline_text(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    return "".join(str(item.get("content") or "") for item in value if isinstance(item, dict))


def _html_text(value: Any) -> str:
    parser = _TextHTMLParser()
    try:
        parser.feed(html.unescape(str(value or "")))
    except (ValueError, TypeError):
        return ""
    return _normalize_space(" ".join(parser.parts))


def _block_text(block: dict[str, Any]) -> str:
    block_type = str(block.get("type") or "").lower()
    content = block.get("content") if isinstance(block.get("content"), dict) else {}
    if block_type == "title":
        return _normalize_space(_inline_text(content.get("title_content")))
    if block_type == "paragraph":
        return _normalize_space(_inline_text(content.get("paragraph_content")))
    if block_type == "list":
        return _normalize_space(
            " ".join(
                _inline_text(item.get("item_content"))
                for item in content.get("list_items") or []
                if isinstance(item, dict)
            )
        )
    if block_type == "equation_interline":
        return _normalize_space(content.get("math_content"))
    if block_type == "table":
        caption = _inline_text(content.get("table_caption"))
        return _normalize_space(f"{caption} {_html_text(content.get('html'))}")
    if block_type in {"image", "figure"}:
        caption = content.get("image_caption") or content.get("figure_caption") or []
        return _normalize_space(_inline_text(caption))
    return ""


def build_content_blocks(content_path: Path) -> list[dict[str, Any]]:
    raw = _read_json(content_path)
    if not isinstance(raw, list):
        raise ValueError(f"expected top-level list in {content_path}")
    blocks: list[dict[str, Any]] = []
    section_title: str | None = None
    for page_index, raw_page in enumerate(raw, start=1):
        page = raw_page if isinstance(raw_page, list) else [raw_page]
        for block_index, block in enumerate(page):
            if not isinstance(block, dict):
                continue
            text = _block_text(block)
            block_type = str(block.get("type") or "")
            if block_type.lower() == "title" and text:
                section_title = text
            if not text:
                continue
            blocks.append(
                {
                    "pdf_page": page_index,
                    "source_block_index_0_based": block_index,
                    "block_type": block_type,
                    "bbox": block.get("bbox"),
                    "section_title": section_title,
                    "text": text,
                }
            )
    return blocks


def _sentences(text: str) -> list[str]:
    pieces = [_normalize_space(piece) for piece in re.split(r"(?<=[.!?])\s+|\n+", text)]
    return [piece for piece in pieces if piece]


def build_text_search_index(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    token_sets = [set(_tokens(block["text"])) for block in blocks]
    return {
        "token_sets": token_sets,
        "document_frequency": Counter(token for tokens in token_sets for token in tokens),
        "normalized_texts": [_normalize_text(block["text"]) for block in blocks],
    }


def _best_sequence_similarity(query: str, text: str, query_tokens: set[str]) -> float:
    candidates: list[str] = []
    for sentence in _sentences(text):
        normalized = _normalize_text(sentence)
        if len(normalized) <= 1800:
            candidates.append(normalized)
            continue
        anchors = sorted((token for token in query_tokens if len(token) >= 4), key=len, reverse=True)
        positions = [normalized.find(token) for token in anchors[:8]]
        positions = [position for position in positions if position >= 0]
        if positions:
            for position in positions[:3]:
                start = max(0, position - 500)
                candidates.append(normalized[start : start + 1800])
        else:
            candidates.append(normalized[:1800])
    return max((SequenceMatcher(None, query, candidate).ratio() for candidate in candidates[:16]), default=0.0)


def _text_location(block: dict[str, Any], *, excerpt_chars: int = 1400) -> dict[str, Any]:
    text = str(block.get("text") or "")
    return {
        "pdf_page": block.get("pdf_page"),
        "source_block_index_0_based": block.get("source_block_index_0_based"),
        "block_type": block.get("block_type"),
        "bbox": block.get("bbox"),
        "section_title": block.get("section_title"),
        "text_excerpt": text[:excerpt_chars],
        "text_truncated": len(text) > excerpt_chars,
    }


def match_text_node(
    node: dict[str, Any],
    blocks: list[dict[str, Any]],
    *,
    search_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query = _normalize_space(node.get("original_label") or node.get("label"))
    query_tokens = _tokens(query)
    if not query or not query_tokens or not blocks:
        return {
            "node_id": node.get("id"),
            "node_type": node.get("type"),
            "label": node.get("label"),
            "query_text": query,
            "match": {"status": "unresolved", "confidence": "none", "method": "no_searchable_text", "score": 0.0},
            "location": None,
            "alternatives": [],
        }

    search_index = search_index or build_text_search_index(blocks)
    document_tokens = search_index["token_sets"]
    document_frequency = search_index["document_frequency"]
    normalized_texts = search_index["normalized_texts"]
    document_count = len(blocks)
    idf = {
        token: math.log((document_count + 1) / (document_frequency.get(token, 0) + 1)) + 1.0
        for token in set(query_tokens)
    }
    query_set = set(query_tokens)
    query_weight = sum(idf[token] for token in query_set) or 1.0
    query_numbers = {token for token in query_set if any(char.isdigit() for char in token)}
    normalized_query = _normalize_text(query)
    lexical_rows: list[dict[str, Any]] = []
    for index, (block, block_tokens, normalized_block) in enumerate(zip(blocks, document_tokens, normalized_texts)):
        overlap = query_set & block_tokens
        coverage = sum(idf[token] for token in overlap) / query_weight
        precision = len(overlap) / min(max(len(block_tokens), 1), max(len(query_set) * 3, 1))
        lexical_f1 = 2 * coverage * precision / (coverage + precision) if coverage + precision else 0.0
        pre_score = 0.79 * coverage + 0.21 * lexical_f1
        if query_numbers:
            number_recall = len(query_numbers & block_tokens) / len(query_numbers)
            pre_score = 0.90 * pre_score + 0.10 * number_recall
        method = "weighted_token_sentence_similarity"
        exact = len(normalized_query) >= 24 and normalized_query in normalized_block
        lexical_rows.append(
            {
                "index": index,
                "block": block,
                "coverage": coverage,
                "lexical_f1": lexical_f1,
                "number_recall": len(query_numbers & block_tokens) / len(query_numbers) if query_numbers else None,
                "pre_score": 1.0 if exact else pre_score,
                "method": "normalized_exact_substring" if exact else method,
            }
        )

    rerank_indexes = {
        item["index"]
        for item in sorted(lexical_rows, key=lambda item: item["pre_score"], reverse=True)[:4]
    }
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for item in lexical_rows:
        if item["method"] == "normalized_exact_substring":
            score = 1.0
        else:
            sequence = (
                _best_sequence_similarity(normalized_query, item["block"]["text"], query_set)
                if item["index"] in rerank_indexes
                else 0.0
            )
            score = 0.67 * item["coverage"] + 0.18 * item["lexical_f1"] + 0.15 * sequence
            if item["number_recall"] is not None:
                score = 0.90 * score + 0.10 * item["number_recall"]
        scored.append((score, item["method"], item["block"]))
    scored.sort(key=lambda item: (item[0], -int(item[2]["pdf_page"]), -int(item[2]["source_block_index_0_based"])), reverse=True)

    best = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    margin = best[0] - runner_up
    if best[1] == "normalized_exact_substring":
        status, confidence = "exact", "high"
    elif best[0] < 0.26:
        status, confidence = "unresolved", "none"
    else:
        status = "approximate"
        confidence = "high" if best[0] >= 0.58 and margin >= 0.05 else ("medium" if best[0] >= 0.40 else "low")
    location = _text_location(best[2]) if status != "unresolved" else None
    alternative_rows = scored[:3] if status == "unresolved" else [
        item for item in scored if item[2] is not best[2]
    ][:3]
    alternatives = [
        {
            "score": round(score, 4),
            **_text_location(block, excerpt_chars=320),
        }
        for score, _method, block in alternative_rows
    ]
    return {
        "node_id": node.get("id"),
        "node_type": node.get("type"),
        "label": node.get("label"),
        "query_text": query,
        "match": {
            "status": status,
            "confidence": confidence,
            "method": best[1],
            "score": round(best[0], 4),
            "runner_up_margin": round(margin, 4),
        },
        "location": location,
        "alternatives": alternatives if confidence != "high" else [],
    }


def _sample_record(
    row: dict[str, str],
    *,
    mapping_rows: list[dict[str, str]],
    active_qa_index: dict[tuple[str, str, str], list[Path]],
    graph_index: dict[tuple[str, str], list[Path]],
    taxonomy: dict[tuple[str, str], dict[str, str]],
    paper_index: dict[tuple[str, str], list[Path]],
    paper_root: Path,
    hash_cache: dict[Path, str],
) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    qa_path, qa_payload, qa_method = resolve_qa(row, mapping_rows, active_qa_index)
    if qa_path is None or qa_payload is None:
        errors.append({"code": "qa_unresolved", "message": "No verified QA artifact was found."})
    graph_path, graph_payload, graph_method, recorded_graph = resolve_graph(
        qa_path, qa_payload, row, graph_index
    )
    if graph_path is None:
        errors.append({"code": "graph_unresolved", "message": "No source or same-article active graph was found."})

    paper = locate_paper(
        row,
        taxonomy.get((row["discipline"], row["article"])),
        graph_path,
        graph_payload,
        paper_index,
        paper_root,
    )
    content_path = paper["content_list"] if isinstance(paper["content_list"], Path) else None
    if content_path is None:
        errors.append({"code": "paper_content_unresolved", "message": "No original content_list_v2.json was found."})
    if paper["pdf"] is None:
        errors.append({"code": "source_pdf_unresolved", "message": "No source PDF was found beside the paper input."})

    nodes = ((qa_payload or {}).get("subgraph") or {}).get("nodes") or []
    nodes = [dict(node) for node in nodes if isinstance(node, dict)]
    reference_nodes = [node for node in nodes if str(node.get("type") or "") in REFERENCE_TYPES]
    text_nodes = [node for node in nodes if str(node.get("type") or "") not in REFERENCE_TYPES]
    reference_locations: list[dict[str, Any]] = []
    text_locations: list[dict[str, Any]] = []
    manual_candidates: list[dict[str, Any]] = []
    manual_path: Path | None = None
    blocks: list[dict[str, Any]] = []
    if content_path is not None:
        try:
            manual_candidates, manual_path = load_manual_candidates(content_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            errors.append({"code": "manual_candidates_invalid", "message": str(exc)})
        try:
            blocks = build_content_blocks(content_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            errors.append({"code": "content_list_invalid", "message": str(exc)})

    if reference_nodes and not manual_candidates:
        errors.append({"code": "manual_candidates_unresolved", "message": "Reference nodes exist but no manual candidates were available."})
    if qa_path is not None and content_path is not None:
        reference_locations = [
            match_reference_node(
                node,
                manual_candidates,
                qa_path=qa_path,
                content_path=content_path,
                hash_cache=hash_cache,
            )
            for node in reference_nodes
        ]
    else:
        reference_locations = [
            {
                "node_id": node.get("id"),
                "node_type": node.get("type"),
                "label": node.get("label"),
                "match": {"status": "unresolved", "confidence": "none", "method": "missing_qa_or_paper", "score": 0.0},
                "location": None,
                "alternatives": [],
            }
            for node in reference_nodes
        ]
    search_index = build_text_search_index(blocks) if blocks else None
    text_locations = [match_text_node(node, blocks, search_index=search_index) for node in text_nodes]

    source_pages = sorted(
        {
            int(page)
            for item in reference_locations + text_locations
            if item.get("location")
            for page in (
                item["location"].get("pdf_pages")
                or [item["location"].get("pdf_page") or item["location"].get("primary_pdf_page")]
            )
            if page
        }
    )
    source_sections = list(
        dict.fromkeys(
            item["location"].get("section_title")
            for item in text_locations
            if item.get("location") and item["location"].get("section_title")
        )
    )
    edges = ((qa_payload or {}).get("subgraph") or {}).get("edges") or []
    return {
        "key": row["key"],
        "discipline": row["discipline"],
        "article_id": row["article"],
        "candidate_id": row["candidate_id"],
        "primary_subfield": row.get("primary_subfield"),
        "fine_subfield": row.get("fine_subfield"),
        "provenance": {
            "qa_json_path": _path_for_output(qa_path),
            "qa_resolution_method": qa_method,
            "recorded_source_graph": recorded_graph,
            "resolved_source_graph_path": _path_for_output(graph_path),
            "graph_resolution_method": graph_method,
            "paper_resolution_method": paper["method"],
            "paper_dir": _path_for_output(paper["paper_dir"] if isinstance(paper["paper_dir"], Path) else None),
            "content_list_path": _path_for_output(content_path),
            "manual_reference_candidates_path": _path_for_output(manual_path if manual_path and manual_path.is_file() else None),
            "markdown_path": _path_for_output(paper["markdown"] if isinstance(paper["markdown"], Path) else None),
            "pdf_path": _path_for_output(paper["pdf"] if isinstance(paper["pdf"], Path) else None),
        },
        "subgraph": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "reference_node_count": len(reference_nodes),
            "text_node_count": len(text_nodes),
            "focal_claim_id": (qa_payload or {}).get("focal_claim_id")
            or (((qa_payload or {}).get("subgraph") or {}).get("subgraph_meta") or {}).get("focal_claim_id"),
        },
        "source_pages": source_pages,
        "source_sections": source_sections,
        "reference_locations": reference_locations,
        "text_node_locations": text_locations,
        "errors": errors,
    }


def _summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    reference_status = Counter(
        item["match"]["status"] for sample in samples for item in sample["reference_locations"]
    )
    reference_confidence = Counter(
        item["match"]["confidence"] for sample in samples for item in sample["reference_locations"]
    )
    text_status = Counter(
        item["match"]["status"] for sample in samples for item in sample["text_node_locations"]
    )
    text_confidence = Counter(
        item["match"]["confidence"] for sample in samples for item in sample["text_node_locations"]
    )
    error_counts = Counter(error["code"] for sample in samples for error in sample["errors"])
    fully_located = sum(
        all(item["match"]["status"] != "unresolved" for item in sample["reference_locations"] + sample["text_node_locations"])
        and bool(sample["provenance"]["content_list_path"])
        for sample in samples
    )
    return {
        "sample_count": len(samples),
        "discipline_counts": dict(Counter(sample["discipline"] for sample in samples)),
        "qa_resolved_samples": sum(bool(sample["provenance"]["qa_json_path"]) for sample in samples),
        "graph_resolved_samples": sum(bool(sample["provenance"]["resolved_source_graph_path"]) for sample in samples),
        "paper_content_resolved_samples": sum(bool(sample["provenance"]["content_list_path"]) for sample in samples),
        "source_pdf_resolved_samples": sum(bool(sample["provenance"]["pdf_path"]) for sample in samples),
        "fully_located_samples": fully_located,
        "reference_node_count": sum(reference_status.values()),
        "reference_status_counts": dict(reference_status),
        "reference_confidence_counts": dict(reference_confidence),
        "text_node_count": sum(text_status.values()),
        "text_status_counts": dict(text_status),
        "text_confidence_counts": dict(text_confidence),
        "error_counts": dict(error_counts),
    }


def build_export(
    *,
    sample_list: Path = DEFAULT_SAMPLE_LIST,
    source_mapping: Path = DEFAULT_SOURCE_MAPPING,
    taxonomy_path: Path = DEFAULT_TAXONOMY,
    paper_root: Path = DEFAULT_PAPER_ROOT,
    graph_root: Path = DEFAULT_GRAPH_ROOT,
    qa_root: Path = DEFAULT_QA_ROOT,
) -> dict[str, Any]:
    rows = load_benchmark_rows(sample_list)
    wanted_qa = {_sample_tuple(row) for row in rows}
    wanted_papers = {(row["discipline"], row["article"]) for row in rows}
    mappings = load_source_mapping(source_mapping)
    active_qa_index = build_active_qa_index(qa_root, wanted_qa)
    graph_index = build_graph_index(graph_root, wanted_papers)
    taxonomy = load_taxonomy(taxonomy_path)
    paper_index = build_paper_index(paper_root)
    hash_cache: dict[Path, str] = {}
    samples = [
        _sample_record(
            row,
            mapping_rows=mappings.get(row["key"], []),
            active_qa_index=active_qa_index,
            graph_index=graph_index,
            taxonomy=taxonomy,
            paper_index=paper_index,
            paper_root=paper_root,
            hash_cache=hash_cache,
        )
        for row in rows
    ]
    if len(samples) != 235 or len({sample["key"] for sample in samples}) != 235:
        raise RuntimeError("export must contain exactly 235 unique samples")
    return {
        "schema_version": "bench235_subgraph_source_locations_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "sample_list_path": _path_for_output(sample_list),
            "source_mapping_path": _path_for_output(source_mapping),
            "sample_count": 235,
        },
        "methodology": {
            "scope": "Each QA subgraph node is traced to the strongest recoverable location in its original paper input.",
            "reference_nodes": "Manual reference candidates provide exact page/block/bbox metadata. Matching prefers candidate IDs or media hashes, then captions/citations.",
            "text_nodes": "Claim/evidence nodes are matched deterministically against parsed article blocks using exact normalized substrings or weighted lexical/sentence similarity.",
            "status_meaning": {
                "exact": "Direct metadata/hash/full-caption identity, or normalized source text contains the complete node query.",
                "approximate": "Best deterministic semantic/lexical match above threshold; confidence and alternatives are retained.",
                "unresolved": "Available evidence was insufficient; no location is asserted.",
            },
            "page_numbering": "pdf_page and primary_pdf_page are 1-based; source_block_index_0_based is 0-based within that parsed page.",
            "graph_fallback_warning": "An active same-article graph may be newer than the preserved QA graph. It is used only for provenance/paper lookup, never to replace QA subgraph nodes.",
            "llm_used": False,
        },
        "summary": _summary(samples),
        "samples": samples,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-list", type=Path, default=DEFAULT_SAMPLE_LIST)
    parser.add_argument("--source-mapping", type=Path, default=DEFAULT_SOURCE_MAPPING)
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument("--paper-root", type=Path, default=DEFAULT_PAPER_ROOT)
    parser.add_argument("--graph-root", type=Path, default=DEFAULT_GRAPH_ROOT)
    parser.add_argument("--qa-root", type=Path, default=DEFAULT_QA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = build_export(
        sample_list=args.sample_list,
        source_mapping=args.source_mapping,
        taxonomy_path=args.taxonomy,
        paper_root=args.paper_root,
        graph_root=args.graph_root,
        qa_root=args.qa_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": _path_for_output(args.output), "summary": payload["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
