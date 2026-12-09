"""Shared helpers for title-aware article directory names."""

from __future__ import annotations

import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

ARTICLE_DIR_ID_MARKER = "__article_id__"
_SAFE_DIR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PLACEHOLDER_CODE_RE = re.compile(r"^[a-z][ _-]*\d{3,}$", re.IGNORECASE)
_BAD_TITLE_VALUES = {"abstract", "untitled"}
_MAX_ARTICLE_DIRNAME_LEN = 180


def _normalize_key_part(text: str) -> str:
    return str(text or "").strip().lower()


def _normalize_for_comparison(text: str) -> str:
    lowered = str(text or "").strip().lower()
    return re.sub(r"[\s_-]+", "", lowered)


def _evaluation_dir(repo_root: Path) -> Path:
    return repo_root / "data" / "output" / "evaluation"


def _title_override_csv_path(repo_root: Path) -> Path:
    return _evaluation_dir(repo_root) / "article_title_manual_overrides.csv"


def _taxonomy_csv_path(repo_root: Path) -> Path:
    eval_dir = _evaluation_dir(repo_root)
    online = eval_dir / "full_corpus_article_taxonomy_online.csv"
    if online.is_file():
        return online
    return eval_dir / "full_corpus_article_taxonomy.csv"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {str(key or ""): str(value or "") for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


@lru_cache(maxsize=8)
def _load_title_maps(repo_root_str: str) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    repo_root = Path(repo_root_str)
    override_map: dict[tuple[str, str], str] = {}
    taxonomy_map: dict[tuple[str, str], str] = {}
    for row in _read_csv_rows(_title_override_csv_path(repo_root)):
        key = (_normalize_key_part(row.get("discipline", "")), _normalize_key_part(row.get("article_id", "")))
        if not key[0] or not key[1]:
            continue
        override_map[key] = str(row.get("override_title") or "").strip()
    for row in _read_csv_rows(_taxonomy_csv_path(repo_root)):
        key = (_normalize_key_part(row.get("discipline", "")), _normalize_key_part(row.get("article_id", "")))
        if not key[0] or not key[1]:
            continue
        taxonomy_map[key] = str(row.get("title") or "").strip()
    return override_map, taxonomy_map


def _is_usable_title(title: str, *, article_id: str) -> bool:
    cleaned = str(title or "").strip()
    if not cleaned:
        return False
    lowered = cleaned.casefold()
    if lowered in _BAD_TITLE_VALUES:
        return False
    if _PLACEHOLDER_CODE_RE.fullmatch(cleaned):
        return False
    if _normalize_for_comparison(cleaned) == _normalize_for_comparison(article_id):
        return False
    return True


def resolve_article_title(discipline: str, article_id: str, *, repo_root: Path) -> str | None:
    article = str(article_id or "").strip()
    if not article:
        return None
    key = (_normalize_key_part(discipline), _normalize_key_part(article))
    override_map, taxonomy_map = _load_title_maps(str(repo_root.resolve()))
    override_title = override_map.get(key, "")
    if _is_usable_title(override_title, article_id=article):
        return override_title
    taxonomy_title = taxonomy_map.get(key, "")
    if _is_usable_title(taxonomy_title, article_id=article):
        return taxonomy_title
    return None


def sanitize_article_title_for_dir(title: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(title or ""))
    without_marks = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    ascii_text = without_marks.encode("ascii", "ignore").decode("ascii")
    cleaned = _SAFE_DIR_RE.sub("_", ascii_text).strip("._-")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned


def build_article_dirname(discipline: str, article_id: str, *, repo_root: Path) -> str:
    article = str(article_id or "").strip()
    if not article:
        raise ValueError("empty article_id")
    title = resolve_article_title(discipline, article, repo_root=repo_root)
    if not title:
        return article
    title_component = sanitize_article_title_for_dir(title)
    if not title_component:
        return article
    article_slug = sanitize_article_title_for_dir(article)
    if article_slug and title_component.casefold() == article_slug.casefold():
        return article
    prefix_budget = _MAX_ARTICLE_DIRNAME_LEN - len(ARTICLE_DIR_ID_MARKER) - len(article)
    if prefix_budget <= 0:
        return article
    if len(title_component) > prefix_budget:
        title_component = title_component[:prefix_budget].rstrip("._-")
    if not title_component:
        return article
    return f"{title_component}{ARTICLE_DIR_ID_MARKER}{article}"


def extract_article_id_from_dirname(dirname: str) -> str:
    text = str(dirname or "").strip()
    if ARTICLE_DIR_ID_MARKER not in text:
        return text
    return text.split(ARTICLE_DIR_ID_MARKER, 1)[1].strip()


__all__ = [
    "ARTICLE_DIR_ID_MARKER",
    "build_article_dirname",
    "extract_article_id_from_dirname",
    "resolve_article_title",
    "sanitize_article_title_for_dir",
]
