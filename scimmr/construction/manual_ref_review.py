"""Local Flask app for manual reference-candidate review."""

from __future__ import annotations

import io
import json
import logging
import hashlib
import tempfile
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, request, send_file
from PIL import Image

from scimmr.construction.shared.content_list import load_content_list
from scimmr.construction.shared.manual_reference_candidates import (
    extract_citation_hint,
    find_origin_pdf,
    infer_ref_type_from_citation_hint,
    infer_source_block_index,
    load_manual_reference_candidates,
    manual_reference_json_path,
    manual_reference_media_dir,
    resolve_manual_reference_media_path,
    review_state_payload,
    save_review_state,
    serialize_manual_reference_media_path,
)

logger = logging.getLogger(__name__)
PAGE_RENDER_CACHE_DIR = Path("tmp/manual_ref_review_page_cache")


def _fitz_module() -> Any:
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise RuntimeError("manual-ref-review requires PyMuPDF; please install PyMuPDF first") from exc
    return fitz


def _paper_title(pages: list[list[dict[str, Any]]], fallback: str) -> str:
    for page in pages:
        for block in page:
            if str(block.get("type") or "").strip().lower() != "title":
                continue
            content = block.get("content") or {}
            parts = content.get("title_content") or []
            text = "".join(str(item.get("content") or "") for item in parts if isinstance(item, dict)).strip()
            if text:
                return text
    return fallback


@dataclass(frozen=True)
class ReviewPaper:
    paper_id: str
    paper_dir: Path
    content_list_path: Path
    pdf_path: Path
    title: str
    page_count: int


def _validate_shard(*, shard_index: int, shard_count: int) -> None:
    if shard_count < 1:
        raise ValueError("shard-count must be >= 1")
    if shard_index < 1 or shard_index > shard_count:
        raise ValueError("shard-index must be between 1 and shard-count")


def _paper_ids_for_shard(paper_ids: list[str], *, shard_index: int, shard_count: int) -> list[str]:
    _validate_shard(shard_index=shard_index, shard_count=shard_count)
    ordered = sorted(paper_ids)
    base_size, remainder = divmod(len(ordered), shard_count)
    start = (shard_index - 1) * base_size + min(shard_index - 1, remainder)
    size = base_size + (1 if shard_index <= remainder else 0)
    return ordered[start:start + size]


class ManualReferenceReviewService:
    def __init__(
        self,
        root: Path,
        *,
        shard_index: int = 1,
        shard_count: int = 1,
        exclude_roots: list[Path] | None = None,
    ) -> None:
        self.root = root.expanduser().resolve()
        self.shard_index = int(shard_index)
        self.shard_count = int(shard_count)
        self.exclude_roots = [path.expanduser().resolve() for path in (exclude_roots or [])]
        self._prewarm_thread: threading.Thread | None = None
        _validate_shard(shard_index=self.shard_index, shard_count=self.shard_count)
        papers = self._scan_papers()
        excluded_ids = self._scan_excluded_paper_ids()
        if excluded_ids:
            papers = {paper_id: paper for paper_id, paper in papers.items() if paper_id not in excluded_ids}
        if self.shard_count > 1:
            selected_ids = set(
                _paper_ids_for_shard(
                    list(papers),
                    shard_index=self.shard_index,
                    shard_count=self.shard_count,
                )
            )
            papers = {paper_id: paper for paper_id, paper in papers.items() if paper_id in selected_ids}
        self.papers = papers
        if not self.papers:
            raise ValueError(f"no reviewable papers found under {self.root} for shard {self.shard_index}/{self.shard_count}")

    def _paper_paths_available(self, paper: ReviewPaper) -> bool:
        return (
            paper.paper_dir.is_dir()
            and paper.content_list_path.is_file()
            and paper.pdf_path.is_file()
        )

    def _drop_missing_paper(self, paper_id: str) -> None:
        removed = self.papers.pop(paper_id, None)
        if removed is not None:
            logger.info("manual-ref-review drop missing paper | root=%s | paper_id=%s", self.root, paper_id)

    def available_papers(self) -> list[ReviewPaper]:
        available: list[ReviewPaper] = []
        missing_ids: list[str] = []
        for paper_id, paper in self.papers.items():
            if self._paper_paths_available(paper):
                available.append(paper)
                continue
            missing_ids.append(paper_id)
        for paper_id in missing_ids:
            self._drop_missing_paper(paper_id)
        return available

    def start_page_prewarm(self) -> None:
        if self._prewarm_thread is not None and self._prewarm_thread.is_alive():
            return

        def worker() -> None:
            papers = sorted(self.available_papers(), key=lambda paper: paper.paper_id)
            total_pages = sum(paper.page_count for paper in papers)
            rendered_pages = 0
            logger.info("manual-ref-review prewarm start | root=%s | papers=%d | pages=%d", self.root, len(papers), total_pages)
            for paper in papers:
                for page_index in range(1, paper.page_count + 1):
                    try:
                        _render_page(str(paper.pdf_path), page_index)
                    except Exception:
                        logger.exception("manual-ref-review prewarm failed | paper=%s | page=%d", paper.paper_id, page_index)
                        continue
                    rendered_pages += 1
                logger.info(
                    "manual-ref-review prewarm progress | root=%s | pages=%d/%d | last_paper=%s",
                    self.root,
                    rendered_pages,
                    total_pages,
                    paper.paper_id,
                )
            logger.info("manual-ref-review prewarm done | root=%s | pages=%d", self.root, rendered_pages)

        self._prewarm_thread = threading.Thread(target=worker, name=f"manual-ref-prewarm-{self.root.name}", daemon=True)
        self._prewarm_thread.start()

    def _scan_excluded_paper_ids(self) -> set[str]:
        excluded: set[str] = set()
        for exclude_root in self.exclude_roots:
            if not exclude_root.is_dir():
                continue
            for child in exclude_root.iterdir():
                if child.is_dir():
                    excluded.add(child.name)
            for content_list_path in sorted(exclude_root.glob("**/content_list_v2.json")):
                paper_dir = content_list_path.resolve().parent
                try:
                    excluded.add(str(paper_dir.relative_to(exclude_root)))
                except ValueError:
                    continue
        return excluded

    def _scan_papers(self) -> dict[str, ReviewPaper]:
        fitz = _fitz_module()
        papers: dict[str, ReviewPaper] = {}
        for content_list_path in sorted(self.root.glob("**/content_list_v2.json")):
            paper_dir = content_list_path.resolve().parent
            pdf_path = find_origin_pdf(paper_dir)
            if pdf_path is None:
                continue
            pages = load_content_list(content_list_path)
            with fitz.open(pdf_path) as doc:
                page_count = len(doc)
            paper_id = str(paper_dir.relative_to(self.root))
            papers[paper_id] = ReviewPaper(
                paper_id=paper_id,
                paper_dir=paper_dir,
                content_list_path=content_list_path.resolve(),
                pdf_path=pdf_path,
                title=_paper_title(pages, fallback=paper_dir.name),
                page_count=page_count,
            )
        return papers

    def require_paper(self, paper_id: str) -> ReviewPaper:
        paper = self.papers.get(paper_id)
        if paper is None:
            raise KeyError(paper_id)
        if not self._paper_paths_available(paper):
            self._drop_missing_paper(paper_id)
            raise KeyError(paper_id)
        return paper

    def paper_pages(self, paper: ReviewPaper) -> list[list[dict[str, Any]]]:
        return load_content_list(paper.content_list_path)

    def paper_candidates(self, paper: ReviewPaper) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pages = self.paper_pages(paper)
        loaded = load_manual_reference_candidates(paper.content_list_path, pages=pages)
        if loaded is None:
            return [], []
        return loaded


def _render_cache_path(pdf_path: str, page_index: int, zoom: float) -> Path:
    resolved = Path(pdf_path).resolve()
    stat = resolved.stat()
    key = hashlib.sha1(f"{resolved}|{stat.st_mtime_ns}|{page_index}|{zoom}".encode("utf-8")).hexdigest()
    return PAGE_RENDER_CACHE_DIR / f"{key}.json"


def _pack_render_payload(png: bytes, image_width: int, image_height: int, page_width: float, page_height: float) -> bytes:
    header = {
        "image_width": int(image_width),
        "image_height": int(image_height),
        "page_width": float(page_width),
        "page_height": float(page_height),
        "png_size": len(png),
    }
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return len(raw_header).to_bytes(4, "big") + raw_header + png


def _unpack_render_payload(raw: bytes) -> tuple[bytes, int, int, float, float]:
    header_size = int.from_bytes(raw[:4], "big")
    header = json.loads(raw[4:4 + header_size].decode("utf-8"))
    png = raw[4 + header_size:]
    return (
        png,
        int(header["image_width"]),
        int(header["image_height"]),
        float(header["page_width"]),
        float(header["page_height"]),
    )


@lru_cache(maxsize=128)
def _render_page(pdf_path: str, page_index: int, zoom: float = 2.6) -> tuple[bytes, int, int, float, float]:
    cache_path = _render_cache_path(pdf_path, page_index, zoom)
    if cache_path.is_file():
        return _unpack_render_payload(cache_path.read_bytes())
    fitz = _fitz_module()
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(page_index - 1)
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        png = pix.tobytes("png")
        rect = page.rect
        payload = (png, int(pix.width), int(pix.height), float(rect.width), float(rect.height))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(_pack_render_payload(*payload))
    return payload


@lru_cache(maxsize=256)
def _page_text_overlay(pdf_path: str, page_index: int) -> dict[str, Any]:
    fitz = _fitz_module()
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(page_index - 1)
        raw_words = page.get_text("words", sort=True)
        rect = page.rect
    spans: list[dict[str, Any]] = []
    words: list[tuple[float, float, float, float, str, int, int, int]] = []
    for raw_word in raw_words or []:
        if not isinstance(raw_word, (list, tuple)) or len(raw_word) < 8:
            continue
        try:
            left, top, right, bottom = [float(value) for value in raw_word[:4]]
            text = str(raw_word[4] or "")
            block_no = int(raw_word[5])
            line_no = int(raw_word[6])
            word_no = int(raw_word[7])
        except (TypeError, ValueError):
            continue
        if not text.strip():
            continue
        words.append((left, top, right, bottom, text, block_no, line_no, word_no))
    words.sort(key=lambda item: (item[5], item[6], item[7], item[1], item[0]))
    for index, (left, top, right, bottom, text, block_no, line_no, _word_no) in enumerate(words):
        next_word = words[index + 1] if index + 1 < len(words) else None
        separator = ""
        if next_word is not None:
            separator = "\n" if next_word[5] != block_no else " "
        spans.append(
            {
                "text": text + separator,
                "left": left,
                "top": top,
                "width": max(0.1, right - left),
                "height": max(0.1, bottom - top),
                "font_size": max(1.0, bottom - top),
            }
        )
    return {
        "page_width": float(rect.width),
        "page_height": float(rect.height),
        "spans": spans,
    }


def _paper_payload(service: ManualReferenceReviewService, paper: ReviewPaper) -> dict[str, Any]:
    candidates, warnings = service.paper_candidates(paper)
    state = review_state_payload(paper.content_list_path)
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "paper_dir": str(paper.paper_dir),
        "page_count": paper.page_count,
        "completed": bool(state.get("completed")),
        "candidate_count": len(candidates),
        "warning_count": len(warnings),
    }


def _candidate_lookup(candidates: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("candidate_id") or "").strip(): row
        for row in candidates
        if str(row.get("candidate_id") or "").strip()
    }


def _next_candidate_id(candidates: list[dict[str, Any]]) -> str:
    seen = [
        int(candidate_id.rsplit("_", 1)[-1])
        for candidate_id in _candidate_lookup(candidates)
        if candidate_id.rsplit("_", 1)[-1].isdigit()
    ]
    next_index = (max(seen) + 1) if seen else 1
    return f"manual_cand_{next_index:03d}"


def _coerce_render_bbox(raw: Any, *, image_width: int, image_height: int) -> list[float]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("render_bbox must be a 4-element array")
    left, top, right, bottom = [float(value) for value in raw]
    left = max(0.0, min(left, float(image_width)))
    top = max(0.0, min(top, float(image_height)))
    right = max(left + 1.0, min(right, float(image_width)))
    bottom = max(top + 1.0, min(bottom, float(image_height)))
    return [left, top, right, bottom]


def _pdf_bbox_from_render_bbox(
    render_bbox: list[float],
    *,
    image_width: int,
    image_height: int,
    page_width: float,
    page_height: float,
) -> list[float]:
    scale_x = page_width / float(image_width)
    scale_y = page_height / float(image_height)
    return [
        round(render_bbox[0] * scale_x, 2),
        round(render_bbox[1] * scale_y, 2),
        round(render_bbox[2] * scale_x, 2),
        round(render_bbox[3] * scale_y, 2),
    ]


def _write_crop_image(
    paper: ReviewPaper,
    *,
    candidate_id: str,
    rendered_png: bytes,
    render_bbox: list[float],
) -> str:
    media_dir = manual_reference_media_dir(paper.content_list_path)
    media_dir.mkdir(parents=True, exist_ok=True)
    out_path = media_dir / f"{candidate_id}.png"
    image = Image.open(io.BytesIO(rendered_png))
    crop = image.crop(tuple(int(round(value)) for value in render_bbox))
    crop.save(out_path, format="PNG")
    return str(out_path.resolve())


def _crop_image_bytes(rendered_png: bytes, render_bbox: list[float]) -> bytes:
    image = Image.open(io.BytesIO(rendered_png))
    crop = image.crop(tuple(int(round(value)) for value in render_bbox))
    out = io.BytesIO()
    crop.save(out, format="PNG")
    out.seek(0)
    return out.getvalue()


def _persist_candidates(paper: ReviewPaper, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload = []
    for index, row in enumerate(sorted(candidates, key=lambda item: int(item.get("doc_order") or 10**9)), start=1):
        patch = dict(row)
        patch["doc_order"] = index
        patch["source_media_paths"] = [
            serialize_manual_reference_media_path(paper.paper_dir, path)
            for path in patch.get("source_media_paths") or []
            if str(path).strip()
        ]
        payload.append(patch)
    path = manual_reference_json_path(paper.content_list_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _paper_detail_payload(service: ManualReferenceReviewService, paper: ReviewPaper) -> dict[str, Any]:
    candidates, warnings = service.paper_candidates(paper)
    state = review_state_payload(paper.content_list_path)
    return {
        **_paper_payload(service, paper),
        "candidates": candidates,
        "warnings": warnings,
        "manual_reference_json_path": str(manual_reference_json_path(paper.content_list_path)),
        "completed": bool(state.get("completed")),
    }


def create_manual_reference_review_app(
    root: Path,
    *,
    shard_index: int = 1,
    shard_count: int = 1,
    exclude_roots: list[Path] | None = None,
    prewarm_pages: bool = False,
) -> Flask:
    service = ManualReferenceReviewService(
        root,
        shard_index=shard_index,
        shard_count=shard_count,
        exclude_roots=exclude_roots,
    )
    if prewarm_pages:
        service.start_page_prewarm()
    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        return Response(_INDEX_HTML, mimetype="text/html")

    @app.get("/api/papers")
    def api_papers() -> Response:
        papers: list[dict[str, Any]] = []
        for paper in service.available_papers():
            try:
                papers.append(_paper_payload(service, paper))
            except FileNotFoundError:
                service._drop_missing_paper(paper.paper_id)
                logger.warning("manual-ref-review skip missing paper during list | root=%s | paper_id=%s", service.root, paper.paper_id)
        papers.sort(key=lambda item: item["paper_id"])
        return jsonify({
            "root": str(service.root),
            "shard_index": service.shard_index,
            "shard_count": service.shard_count,
            "exclude_roots": [str(path) for path in service.exclude_roots],
            "papers": papers,
        })

    @app.get("/api/papers/<path:paper_id>")
    def api_paper_detail(paper_id: str) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        return jsonify(_paper_detail_payload(service, paper))

    @app.get("/api/papers/<path:paper_id>/pages/<int:page_index>/image")
    def api_paper_page_image(paper_id: str, page_index: int) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        if page_index <= 0 or page_index > paper.page_count:
            abort(404)
        png, _, _, _, _ = _render_page(str(paper.pdf_path), page_index)
        response = send_file(io.BytesIO(png), mimetype="image/png", download_name=f"{paper.paper_id}_{page_index}.png")
        response.cache_control.public = True
        response.cache_control.max_age = 3600
        return response

    @app.get("/api/papers/<path:paper_id>/pages/<int:page_index>/info")
    def api_paper_page_info(paper_id: str, page_index: int) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        if page_index <= 0 or page_index > paper.page_count:
            abort(404)
        _png, image_width, image_height, page_width, page_height = _render_page(str(paper.pdf_path), page_index)
        return jsonify(
            {
                "image_width": image_width,
                "image_height": image_height,
                "page_width": page_width,
                "page_height": page_height,
            }
        )

    @app.get("/api/papers/<path:paper_id>/pages/<int:page_index>/text")
    def api_paper_page_text(paper_id: str, page_index: int) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        if page_index <= 0 or page_index > paper.page_count:
            abort(404)
        return jsonify(_page_text_overlay(str(paper.pdf_path), page_index))

    @app.get("/api/papers/<path:paper_id>/candidates/<candidate_id>/media")
    def api_candidate_media(paper_id: str, candidate_id: str) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        candidates, _warnings = service.paper_candidates(paper)
        candidate = _candidate_lookup(candidates).get(candidate_id)
        if candidate is None:
            abort(404)
        paths = [
            resolve_manual_reference_media_path(paper.paper_dir, path)
            for path in candidate.get("source_media_paths") or []
            if str(path).strip()
        ]
        if paths and paths[0].is_file():
            return send_file(paths[0], mimetype="image/png")
        page_index = int(candidate.get("page_index") or 0)
        source_bboxes = candidate.get("source_bboxes") or []
        pdf_bbox = source_bboxes[0] if source_bboxes and isinstance(source_bboxes[0], list) else None
        if page_index <= 0 or page_index > paper.page_count or not pdf_bbox:
            abort(404)
        rendered_png, image_width, image_height, page_width, page_height = _render_page(str(paper.pdf_path), page_index)
        render_bbox = [
            float(pdf_bbox[0]) * image_width / page_width,
            float(pdf_bbox[1]) * image_height / page_height,
            float(pdf_bbox[2]) * image_width / page_width,
            float(pdf_bbox[3]) * image_height / page_height,
        ]
        png = _crop_image_bytes(rendered_png, render_bbox)
        return send_file(io.BytesIO(png), mimetype="image/png", download_name=f"{candidate_id}.png")

    @app.post("/api/papers/<path:paper_id>/completed")
    def api_completed(paper_id: str) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        payload = request.get_json(force=True, silent=False) or {}
        state = save_review_state(paper.content_list_path, completed=bool(payload.get("completed")))
        return jsonify(state)

    @app.post("/api/papers/<path:paper_id>/candidates")
    def api_create_candidate(paper_id: str) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        payload = request.get_json(force=True, silent=False) or {}
        page_index = int(payload.get("page_index") or 0)
        if page_index <= 0 or page_index > paper.page_count:
            abort(400, "invalid page_index")
        rendered_png, image_width, image_height, page_width, page_height = _render_page(str(paper.pdf_path), page_index)
        render_bbox = _coerce_render_bbox(payload.get("render_bbox"), image_width=image_width, image_height=image_height)
        pdf_bbox = _pdf_bbox_from_render_bbox(
            render_bbox,
            image_width=image_width,
            image_height=image_height,
            page_width=page_width,
            page_height=page_height,
        )
        caption_text = str(payload.get("caption_text") or "").strip()
        citation_hint = extract_citation_hint(caption_text)
        ref_type = infer_ref_type_from_citation_hint(citation_hint, fallback=str(payload.get("ref_type") or "figure_ref"))
        candidates, _warnings = service.paper_candidates(paper)
        candidate_id = _next_candidate_id(candidates)
        media_path = _write_crop_image(
            paper,
            candidate_id=candidate_id,
            rendered_png=rendered_png,
            render_bbox=render_bbox,
        )
        pages = service.paper_pages(paper)
        source_block_index = infer_source_block_index(pages, page_index=page_index, selected_bbox=pdf_bbox)
        candidates.append(
            {
                "candidate_id": candidate_id,
                "ref_type": ref_type,
                "citation_hint": citation_hint,
                "caption_text": caption_text or None,
                "page_index": page_index,
                "source_block_index": source_block_index,
                "source_pages": [page_index],
                "source_media_paths": [media_path],
                "source_bboxes": [pdf_bbox],
                "doc_order": len(candidates) + 1,
                "note": None,
            }
        )
        _persist_candidates(paper, candidates)
        return jsonify(_paper_detail_payload(service, paper))

    @app.put("/api/papers/<path:paper_id>/candidates/<candidate_id>")
    def api_update_candidate(paper_id: str, candidate_id: str) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        payload = request.get_json(force=True, silent=False) or {}
        candidates, _warnings = service.paper_candidates(paper)
        candidate = _candidate_lookup(candidates).get(candidate_id)
        if candidate is None:
            abort(404)
        page_index = int(payload.get("page_index") or candidate.get("page_index") or 0)
        if page_index <= 0 or page_index > paper.page_count:
            abort(400, "invalid page_index")
        caption_text = str(payload.get("caption_text") or candidate.get("caption_text") or "").strip()
        citation_hint = extract_citation_hint(caption_text)
        ref_type = infer_ref_type_from_citation_hint(
            citation_hint,
            fallback=str(candidate.get("ref_type") or payload.get("ref_type") or "figure_ref"),
        )
        render_bbox_raw = payload.get("render_bbox")
        if render_bbox_raw is not None:
            rendered_png, image_width, image_height, page_width, page_height = _render_page(str(paper.pdf_path), page_index)
            render_bbox = _coerce_render_bbox(render_bbox_raw, image_width=image_width, image_height=image_height)
            pdf_bbox = _pdf_bbox_from_render_bbox(
                render_bbox,
                image_width=image_width,
                image_height=image_height,
                page_width=page_width,
                page_height=page_height,
            )
            media_path = _write_crop_image(
                paper,
                candidate_id=candidate_id,
                rendered_png=rendered_png,
                render_bbox=render_bbox,
            )
            candidate["source_media_paths"] = [media_path]
            candidate["source_bboxes"] = [pdf_bbox]
        pages = service.paper_pages(paper)
        bbox = (candidate.get("source_bboxes") or [None])[0]
        candidate["page_index"] = page_index
        candidate["ref_type"] = ref_type
        candidate["caption_text"] = caption_text or None
        candidate["citation_hint"] = citation_hint
        candidate["source_pages"] = [page_index]
        candidate["source_block_index"] = infer_source_block_index(
            pages,
            page_index=page_index,
            selected_bbox=bbox if isinstance(bbox, list) else None,
        )
        _persist_candidates(paper, candidates)
        return jsonify(_paper_detail_payload(service, paper))

    @app.delete("/api/papers/<path:paper_id>/candidates/<candidate_id>")
    def api_delete_candidate(paper_id: str, candidate_id: str) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        candidates, _warnings = service.paper_candidates(paper)
        remaining: list[dict[str, Any]] = []
        deleted_paths: list[Path] = []
        for row in candidates:
            if str(row.get("candidate_id") or "").strip() == candidate_id:
                deleted_paths.extend(
                    resolve_manual_reference_media_path(paper.paper_dir, path)
                    for path in row.get("source_media_paths") or []
                    if str(path).strip()
                )
                continue
            remaining.append(row)
        for path in deleted_paths:
            if path.is_file():
                path.unlink()
        _persist_candidates(paper, remaining)
        return jsonify(_paper_detail_payload(service, paper))

    @app.post("/api/papers/<path:paper_id>/reorder")
    def api_reorder_candidates(paper_id: str) -> Response:
        try:
            paper = service.require_paper(paper_id)
        except KeyError:
            abort(404)
        payload = request.get_json(force=True, silent=False) or {}
        order = [str(candidate_id).strip() for candidate_id in payload.get("candidate_ids") or [] if str(candidate_id).strip()]
        candidates, _warnings = service.paper_candidates(paper)
        by_id = _candidate_lookup(candidates)
        ordered: list[dict[str, Any]] = []
        for candidate_id in order:
            candidate = by_id.pop(candidate_id, None)
            if candidate is not None:
                ordered.append(candidate)
        ordered.extend(by_id.values())
        for index, row in enumerate(ordered, start=1):
            row["doc_order"] = index
        _persist_candidates(paper, ordered)
        return jsonify(_paper_detail_payload(service, paper))

    return app


def run_manual_reference_review_server(
    root: Path,
    *,
    host: str,
    port: int,
    shard_index: int = 1,
    shard_count: int = 1,
    exclude_roots: list[Path] | None = None,
    prewarm_pages: bool = False,
) -> None:
    app = create_manual_reference_review_app(
        root,
        shard_index=shard_index,
        shard_count=shard_count,
        exclude_roots=exclude_roots,
        prewarm_pages=prewarm_pages,
    )
    logger.info(
        "manual-ref-review start | root=%s | shard=%d/%d | exclude_roots=%s | prewarm_pages=%s | http://%s:%d",
        Path(root).resolve(),
        shard_index,
        shard_count,
        [str(path) for path in (exclude_roots or [])],
        bool(prewarm_pages),
        host,
        port,
    )
    app.run(host=host, port=port, debug=False)


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Manual Reference Review</title>
  <style>
    :root {
      --bg: #efe7db;
      --panel: #fffaf2;
      --panel-strong: #fffdf9;
      --ink: #261f18;
      --muted: #6d6558;
      --line: #d9cfbe;
      --accent: #9a3d22;
      --accent-soft: #f8e3d5;
      --success: #4f7f34;
      --success-soft: #edf6e7;
      --viewer: #d8d4cd;
    }
    * { box-sizing: border-box; }
    html, body {
      height: 100%;
    }
    body {
      margin: 0;
      color: var(--ink);
      font: 14px/1.45 "Helvetica Neue", Helvetica, Arial, sans-serif;
      background:
        radial-gradient(circle at top left, #fff6e3 0, transparent 30%),
        linear-gradient(180deg, #efe8dd 0%, var(--bg) 100%);
    }
    button, textarea, input {
      font: inherit;
    }
    button {
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 10px;
      padding: 8px 12px;
      cursor: pointer;
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }
    .app {
      height: 100vh;
      display: grid;
      grid-template-columns: 320px minmax(0, 1fr) 460px;
      overflow: hidden;
    }
    .sidebar-left,
    .sidebar-right,
    .viewer-column {
      min-height: 0;
    }
    .sidebar-left,
    .sidebar-right {
      background: rgba(255, 250, 242, 0.92);
      backdrop-filter: blur(6px);
      overflow: auto;
      padding: 18px;
      scrollbar-gutter: stable;
    }
    .sidebar-left {
      border-right: 1px solid var(--line);
    }
    .sidebar-right {
      border-left: 1px solid var(--line);
      overflow: auto;
      display: flex;
      flex-direction: column;
      min-height: 0;
      min-width: 0;
    }
    .viewer-column {
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      background: linear-gradient(180deg, rgba(255,250,242,0.55), rgba(255,250,242,0.15));
    }
    .modebar {
      padding: 8px 12px;
      border-bottom: 1px solid rgba(217, 207, 190, 0.65);
      display: flex;
      justify-content: center;
    }
    .sidebar-left h1,
    .sidebar-right h2,
    .sidebar-right h3 {
      margin: 0;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.85);
    }
    .mode-toggle {
      display: inline-flex;
      border: 1px solid var(--line);
      border-radius: 999px;
      overflow: hidden;
      background: rgba(255, 255, 255, 0.85);
    }
    .mode-toggle button {
      border: 0;
      border-radius: 0;
      background: transparent;
      padding: 8px 14px;
    }
    .mode-toggle button.active {
      background: var(--accent);
      color: #fff;
    }
    .viewer-scroll {
      overflow-y: auto;
      padding: 10px 8px 20px;
      background: var(--viewer);
    }
    .pdf-stack {
      width: 100%;
      margin: 0 auto;
      display: grid;
      gap: 10px;
    }
    .pdf-page {
      position: relative;
      padding: 0;
      border-radius: 8px;
      background: transparent;
    }
    .pdf-page.selected {
      box-shadow:
        inset 0 0 0 2px rgba(154, 61, 34, 0.45),
        0 0 0 4px rgba(154, 61, 34, 0.12);
    }
    .pdf-page-shell {
      position: relative;
      width: fit-content;
      max-width: 100%;
      margin: 0 auto;
      background: white;
      border-radius: 6px;
      box-shadow: 0 18px 36px rgba(0, 0, 0, 0.16);
      overflow: hidden;
    }
    .page-image {
      display: block;
      width: auto;
      max-width: 100%;
      height: auto;
      margin: 0 auto;
      user-select: none;
      -webkit-user-drag: none;
      touch-action: none;
      cursor: crosshair;
    }
    .pdf-page-shell.text-mode .page-image {
      cursor: text;
    }
    .text-layer {
      position: absolute;
      inset: 0;
      overflow: hidden;
      pointer-events: none;
      user-select: none;
    }
    .pdf-page-shell.text-mode .text-layer {
      pointer-events: auto;
      user-select: text;
      cursor: text;
    }
    .text-span {
      position: absolute;
      white-space: pre;
      line-height: 1.15;
      color: transparent;
      transform-origin: 0 0;
      user-select: text;
      overflow: visible;
      padding-right: 0.65em;
    }
    .text-span::selection {
      color: transparent;
      background: rgba(76, 130, 255, 0.35);
    }
    .selection-box {
      position: absolute;
      display: none;
      border: 2px solid var(--accent);
      background: rgba(154, 61, 34, 0.16);
      box-shadow: 0 0 0 1px rgba(255,255,255,0.92) inset;
      pointer-events: none;
    }
    .selection-box.active {
      display: block;
    }
    .sidebar-left h1 {
      font-size: 22px;
    }
    .root-label {
      margin-top: 6px;
      color: var(--muted);
      word-break: break-word;
    }
    .paper-list {
      margin-top: 14px;
      display: grid;
      gap: 10px;
      padding-right: 6px;
      padding-bottom: 18px;
    }
    .paper-item {
      display: block;
      width: 100%;
      min-width: 0;
      text-align: left;
      padding: 12px 14px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: var(--panel);
      box-shadow: 0 8px 18px rgba(36, 31, 24, 0.05);
    }
    .paper-item.completed {
      border-color: var(--success);
      background: var(--success-soft);
      box-shadow: 0 0 0 1px rgba(79, 127, 52, 0.08), 0 8px 18px rgba(36, 31, 24, 0.05);
    }
    .paper-item.active {
      border-color: var(--accent);
      background: var(--accent-soft);
    }
    .paper-item.active.completed {
      border-color: var(--success);
      background: var(--success-soft);
    }
    .paper-item .muted {
      margin-top: 4px;
      display: block;
      color: var(--muted);
    }
    .right-stack {
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-height: 0;
      height: 100%;
    }
    .panel-card {
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 16px;
      background: var(--panel-strong);
      box-shadow: 0 8px 18px rgba(36, 31, 24, 0.05);
      min-width: 0;
    }
    .panel-card h3,
    .panel-card h2 {
      margin: 0 0 8px;
    }
    .current-panel {
      display: none;
    }
    .edit-panel {
      flex: 1 1 0;
      min-height: 0;
      overflow: auto;
    }
    .history-panel {
      flex: 1 1 0;
      display: flex;
      flex-direction: column;
      min-height: 0;
      overflow: hidden;
    }
    .preview-box {
      height: 180px;
      border: 1px dashed var(--line);
      border-radius: 12px;
      background: #fff;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .preview-box img {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: contain;
      background: white;
    }
    .preview-placeholder {
      padding: 14px;
      text-align: center;
      color: var(--muted);
      max-width: 100%;
      word-break: break-word;
    }
    .field {
      display: grid;
      gap: 6px;
      margin-bottom: 12px;
    }
    textarea {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fff;
    }
    textarea {
      min-height: 72px;
      padding: 10px 12px;
      resize: vertical;
    }
    .ref-type-toggle {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .ref-type-toggle button {
      border-color: var(--line);
      background: #fff;
    }
    .ref-type-toggle button.active {
      border-color: var(--accent);
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 700;
    }
    .actions-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .selection-meta {
      margin-top: 10px;
      color: var(--muted);
      font-size: 13px;
      word-break: break-word;
    }
    .history-list {
      display: grid;
      gap: 12px;
      min-height: 120px;
      height: 100%;
      flex: 1 1 auto;
      overflow: auto;
      overflow-x: hidden;
      padding-right: 6px;
      align-content: start;
    }
    .history-list > .muted {
      min-height: 96px;
      padding: 18px;
      border: 1px dashed var(--line);
      border-radius: 12px;
      background: #fff;
      display: flex;
      align-items: center;
      justify-content: center;
      text-align: center;
    }
    .history-item {
      padding: 10px;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: #fff;
      display: grid;
      gap: 8px;
      min-width: 0;
    }
    .history-item.active {
      border-color: var(--accent);
      background: #fff8f3;
    }
    .history-thumb {
      width: 100%;
      height: 220px;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fff;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .history-item img {
      display: block;
      width: 100%;
      height: 100%;
      background: white;
      object-fit: contain;
    }
    .history-caption {
      max-height: 3.1em;
      overflow: hidden;
      color: var(--muted);
    }
    .history-actions {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .muted {
      color: var(--muted);
    }
    .warning {
      color: var(--accent);
      font-weight: 700;
    }
    .missing-sequence-warning {
      margin-top: 8px;
      color: #b42318;
      font-weight: 700;
      min-height: 1.4em;
    }
    @media (max-width: 1480px) {
      .app {
        grid-template-columns: 280px minmax(0, 1fr) 420px;
      }
    }
    @media (max-width: 1160px) {
      .app {
        grid-template-columns: 1fr;
        height: auto;
        overflow: visible;
      }
      .sidebar-left,
      .sidebar-right,
      .viewer-column {
        overflow: visible;
      }
      .viewer-scroll {
        max-height: none;
      }
      .history-list {
        max-height: none;
      }
      .right-stack {
        height: auto;
      }
      .edit-panel,
      .history-panel {
        flex: 0 0 auto;
      }
      .history-panel {
        min-height: 240px;
      }
    }
    @media (max-height: 820px) and (min-width: 1161px) {
      .right-stack {
        height: 100%;
      }
      .edit-panel,
      .history-panel {
        flex: 1 1 0;
      }
    }
  </style>
</head>
<body>
  <main class="app">
    <aside class="sidebar-left">
      <h1>Manual Ref Review</h1>
      <div id="root-label" class="root-label"></div>
      <div id="paper-list" class="paper-list"></div>
    </aside>

    <section class="viewer-column">
      <div class="modebar">
        <div class="mode-toggle">
          <button id="mode-box" class="active" type="button">Box Select</button>
          <button id="mode-text" type="button">Text Select</button>
        </div>
      </div>
      <div class="viewer-scroll" id="viewer-scroll">
        <div class="pdf-stack" id="pages-stack"></div>
      </div>
    </section>

    <aside class="sidebar-right">
      <div class="right-stack">
        <section class="panel-card current-panel">
          <h2>Current Region</h2>
          <div class="preview-box" id="selection-preview-box">
            <div class="preview-placeholder">Draw a box on the PDF to preview the current selection here.</div>
          </div>
          <div id="selection-meta" class="selection-meta">No active selection.</div>
        </section>

        <section class="panel-card edit-panel">
          <h3>Edit Candidate</h3>
          <label class="status-pill" style="margin-bottom: 12px;"><input id="completed-toggle" type="checkbox"> Mark Completed</label>
          <div class="field">
            <div>Reference Type (auto)</div>
            <input id="ref-type" type="hidden" value="figure_ref">
            <div class="ref-type-toggle">
              <button id="ref-type-figure" class="active" type="button" data-ref-type="figure_ref" disabled>figure_ref</button>
              <button id="ref-type-table" type="button" data-ref-type="table_ref" disabled>table_ref</button>
            </div>
          </div>
          <div class="field">
            <label for="caption-text">Caption Text</label>
            <textarea id="caption-text" placeholder="Paste caption text from PDF"></textarea>
          </div>
          <div id="citation-hint-preview" class="muted">(citation hint will be parsed on save)</div>
          <div id="missing-sequence-warning" class="missing-sequence-warning"></div>
          <div class="actions-row" style="margin-top: 12px;">
            <button id="save-candidate" class="primary">Save Candidate</button>
            <button id="clear-editor">Clear</button>
          </div>
        </section>

        <section class="panel-card history-panel">
          <h3>Saved Regions</h3>
          <div id="candidate-list" class="history-list"></div>
        </section>
      </div>
    </aside>
  </main>

  <script>
    const state = {
      papers: [],
      currentPaperId: "",
      paperDetail: null,
      currentPage: 1,
      selection: null,
      editingCandidateId: "",
      selectionPreviewUrl: "",
      interactionMode: "box",
      pageInfo: {},
      loadedPages: new Set(),
      loadedTextPages: new Set(),
    };

    const paperListEl = document.getElementById("paper-list");
    const rootLabelEl = document.getElementById("root-label");
    const completedToggleEl = document.getElementById("completed-toggle");
    const pagesStackEl = document.getElementById("pages-stack");
    const viewerScrollEl = document.getElementById("viewer-scroll");
    const modeBoxEl = document.getElementById("mode-box");
    const modeTextEl = document.getElementById("mode-text");
    const refTypeEl = document.getElementById("ref-type");
    const refTypeFigureEl = document.getElementById("ref-type-figure");
    const refTypeTableEl = document.getElementById("ref-type-table");
    const captionTextEl = document.getElementById("caption-text");
    const citationHintPreviewEl = document.getElementById("citation-hint-preview");
    const missingSequenceWarningEl = document.getElementById("missing-sequence-warning");
    const candidateListEl = document.getElementById("candidate-list");
    const selectionPreviewBoxEl = document.getElementById("selection-preview-box");
    const selectionMetaEl = document.getElementById("selection-meta");

    let pageObserver = null;
    let renderCycle = 0;

    function parsedCitation(text) {
      const raw = String(text || "").trim();
      if (!raw) return null;
      const matches = [];
      const extTableMatch = /\\bextended\\s+data\\s+table\\s*([0-9]+[a-z]?)/ig.exec(raw);
      if (extTableMatch) matches.push({ index: extTableMatch.index, hint: "Extended Data Table " + extTableMatch[1], refType: "table_ref" });
      const tableMatch = /\\btable\\s*([0-9]+[a-z]?)/ig.exec(raw);
      if (tableMatch) {
        const prefix = raw.slice(Math.max(0, tableMatch.index - 20), tableMatch.index);
        if (!/extended\\s+data\\s+$/i.test(prefix)) {
          matches.push({ index: tableMatch.index, hint: "Table " + tableMatch[1], refType: "table_ref" });
        }
      }
      const extMatch = /\\bextended\\s+data\\s+(?:figure|fig\\.)\\s*([0-9]+[a-z]?)/ig.exec(raw);
      if (extMatch) matches.push({ index: extMatch.index, hint: "Extended Data Figure " + extMatch[1], refType: "figure_ref" });
      const figRe = /\\b(?:figure|fig\\.)\\s*([0-9]+[a-z]?)/ig;
      let figMatch = figRe.exec(raw);
      while (figMatch) {
        const prefix = raw.slice(Math.max(0, figMatch.index - 20), figMatch.index);
        if (!/extended\\s+data\\s+$/i.test(prefix)) {
          matches.push({ index: figMatch.index, hint: "Figure " + figMatch[1], refType: "figure_ref" });
          break;
        }
        figMatch = figRe.exec(raw);
      }
      if (!matches.length) return null;
      matches.sort((a, b) => a.index - b.index);
      return matches[0];
    }

    function syncRefTypeFromCaption(fallbackRefType = "figure_ref") {
      const parsed = parsedCitation(captionTextEl.value);
      setRefType(parsed ? parsed.refType : fallbackRefType);
    }

    function citationHintPreview(text) {
      const parsed = parsedCitation(text);
      if (!String(text || "").trim()) return "(citation hint will be parsed on save)";
      return parsed ? "citation_hint => " + parsed.hint : "warning: citation hint could not be parsed";
    }

    function parseSequenceHint(rawHint) {
      const hint = String(rawHint || "").trim();
      let match = /^Extended Data Table\\s+([0-9]+)([a-z]?)$/i.exec(hint);
      if (match) {
        return {
          group: "Extended Data Table",
          number: Number(match[1]),
          suffix: String(match[2] || "").toLowerCase(),
        };
      }
      match = /^Table\\s+([0-9]+)([a-z]?)$/i.exec(hint);
      if (match) {
        return {
          group: "Table",
          number: Number(match[1]),
          suffix: String(match[2] || "").toLowerCase(),
        };
      }
      match = /^Extended Data Figure\\s+([0-9]+)([a-z]?)$/i.exec(hint);
      if (match) {
        return {
          group: "Extended Data Figure",
          number: Number(match[1]),
          suffix: String(match[2] || "").toLowerCase(),
        };
      }
      match = /^Figure\\s+([0-9]+)([a-z]?)$/i.exec(hint);
      if (match) {
        return {
          group: "Figure",
          number: Number(match[1]),
          suffix: String(match[2] || "").toLowerCase(),
        };
      }
      return null;
    }

    function currentDraftSequenceInfo() {
      const parsed = parsedCitation(captionTextEl.value);
      return parsed ? parseSequenceHint(parsed.hint) : null;
    }

    function sequenceEntriesWithCurrentDraft() {
      const detail = state.paperDetail;
      const entries = [];
      if (!detail) return entries;
      const draftInfo = currentDraftSequenceInfo();
      for (const row of detail.candidates || []) {
        if (state.editingCandidateId && row.candidate_id === state.editingCandidateId) {
          if (draftInfo) {
            entries.push(draftInfo);
          } else {
            const originalInfo = parseSequenceHint(row.citation_hint);
            if (originalInfo) entries.push(originalInfo);
          }
          continue;
        }
        const info = parseSequenceHint(row.citation_hint);
        if (info) entries.push(info);
      }
      if (draftInfo && !state.editingCandidateId) {
        entries.push(draftInfo);
      }
      return entries;
    }

    function missingSequenceLabels() {
      const grouped = new Map();
      for (const entry of sequenceEntriesWithCurrentDraft()) {
        if (!entry || !Number.isFinite(entry.number) || entry.number <= 0) continue;
        if (!grouped.has(entry.group)) {
          grouped.set(entry.group, new Set());
        }
        grouped.get(entry.group).add(entry.number);
      }
      const missing = [];
      for (const [group, seenNumbers] of grouped.entries()) {
        const numbers = Array.from(seenNumbers).sort((a, b) => a - b);
        if (!numbers.length) continue;
        const maxNumber = numbers[numbers.length - 1];
        for (let value = 1; value <= maxNumber; value += 1) {
          if (!seenNumbers.has(value)) {
            missing.push(group + " " + value);
          }
        }
      }
      return missing;
    }

    function renderMissingSequenceWarning() {
      const missing = missingSequenceLabels();
      if (!missing.length) {
        missingSequenceWarningEl.textContent = "";
        return;
      }
      missingSequenceWarningEl.textContent = "Missing items: " + missing.join(", ");
    }

    function setRefType(refType) {
      refTypeEl.value = refType === "table_ref" ? "table_ref" : "figure_ref";
      refTypeFigureEl.classList.toggle("active", refTypeEl.value === "figure_ref");
      refTypeTableEl.classList.toggle("active", refTypeEl.value === "table_ref");
      citationHintPreviewEl.textContent = citationHintPreview(captionTextEl.value);
      renderMissingSequenceWarning();
    }

    function clearSelectionOverlays() {
      document.querySelectorAll(".selection-box").forEach((node) => {
        node.classList.remove("active");
      });
      document.querySelectorAll(".pdf-page").forEach((node) => {
        node.classList.remove("selected");
      });
    }

    function renderSelectionOverlay(selection) {
      clearSelectionOverlays();
      if (!selection) return;
      const box = document.querySelector('.selection-box[data-page-index="' + selection.pageIndex + '"]');
      const page = document.querySelector('.pdf-page[data-page-index="' + selection.pageIndex + '"]');
      if (!box || !page) return;
      box.style.left = selection.left + "px";
      box.style.top = selection.top + "px";
      box.style.width = selection.width + "px";
      box.style.height = selection.height + "px";
      box.classList.add("active");
      page.classList.add("selected");
    }

    function setInteractionMode(mode) {
      state.interactionMode = mode === "text" ? "text" : "box";
      modeBoxEl.classList.toggle("active", state.interactionMode === "box");
      modeTextEl.classList.toggle("active", state.interactionMode === "text");
      document.querySelectorAll(".pdf-page-shell").forEach((node) => {
        node.classList.toggle("text-mode", state.interactionMode === "text");
      });
      if (state.interactionMode === "text") {
        renderTextLayer(state.currentPage);
      }
    }

    function resizeFitPageImages() {
      const availableHeight = Math.max(240, viewerScrollEl.clientHeight - 20);
      const availableWidth = Math.max(240, viewerScrollEl.clientWidth - 16);
      document.querySelectorAll(".page-image").forEach((imageEl) => {
        imageEl.style.maxHeight = availableHeight + "px";
        imageEl.style.maxWidth = availableWidth + "px";
      });
      syncPageShellSizes();
    }

    function syncPageShellSizes() {
      document.querySelectorAll(".page-image").forEach((imageEl) => {
        const shell = imageEl.closest(".pdf-page-shell");
        if (!shell || !imageEl.clientWidth || !imageEl.clientHeight) return;
        shell.style.width = imageEl.clientWidth + "px";
        shell.style.height = imageEl.clientHeight + "px";
      });
    }

    function loadPageImage(pageIndex, options = {}) {
      const force = options.force === true;
      if (!state.currentPaperId || (!force && state.loadedPages.has(pageIndex))) return;
      const imageEl = document.querySelector('.page-image[data-page-index="' + pageIndex + '"]');
      if (!imageEl) return;
      state.loadedPages.add(pageIndex);
      imageEl.loading = "eager";
      imageEl.src = "/api/papers/" + encodeURIComponent(state.currentPaperId) + "/pages/" + pageIndex + "/image";
    }

    function loadAllPageImages() {
      const detail = state.paperDetail;
      if (!detail || !state.currentPaperId) return;
      for (let pageIndex = 1; pageIndex <= detail.page_count; pageIndex += 1) {
        loadPageImage(pageIndex, { force: true });
      }
    }

    function refreshPdfGeometry() {
      resizeFitPageImages();
      setTimeout(() => {
        renderTextLayer(state.currentPage);
        renderSelectionOverlay(state.selection);
        updateSelectionPreview();
      }, 0);
    }

    function updateSelectionPreview() {
      if (!state.selection) {
        state.selectionPreviewUrl = "";
        selectionPreviewBoxEl.innerHTML = "<div class='preview-placeholder'>Draw a box on the PDF to preview the current selection here.</div>";
        selectionMetaEl.textContent = "No active selection.";
        return;
      }
      const imageEl = document.querySelector('.page-image[data-page-index="' + state.selection.pageIndex + '"]');
      if (!imageEl || !imageEl.naturalWidth || !imageEl.naturalHeight) {
        selectionMetaEl.textContent = "Selection exists, waiting for page image to finish loading.";
        return;
      }
      const scaleX = imageEl.naturalWidth / imageEl.clientWidth;
      const scaleY = imageEl.naturalHeight / imageEl.clientHeight;
      const sx = Math.max(0, Math.round(state.selection.left * scaleX));
      const sy = Math.max(0, Math.round(state.selection.top * scaleY));
      const sw = Math.max(1, Math.round(state.selection.width * scaleX));
      const sh = Math.max(1, Math.round(state.selection.height * scaleY));
      const canvas = document.createElement("canvas");
      const longestEdge = Math.max(sw, sh);
      const targetScale = longestEdge > 320 ? 320 / longestEdge : 1;
      canvas.width = Math.max(1, Math.round(sw * targetScale));
      canvas.height = Math.max(1, Math.round(sh * targetScale));
      const ctx = canvas.getContext("2d");
      ctx.drawImage(imageEl, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
      state.selectionPreviewUrl = canvas.toDataURL("image/png");
      selectionPreviewBoxEl.innerHTML = "<img alt='Selection preview' src='" + state.selectionPreviewUrl + "'>";
      selectionMetaEl.textContent =
        "Page " + state.selection.pageIndex +
        " | x=" + Math.round(state.selection.left) +
        " y=" + Math.round(state.selection.top) +
        " w=" + Math.round(state.selection.width) +
        " h=" + Math.round(state.selection.height);
    }

    function setSelection(selection, options = {}) {
      const refreshPreview = options.refreshPreview !== false;
      state.selection = selection;
      if (!selection) {
        clearSelectionOverlays();
        if (refreshPreview) updateSelectionPreview();
        return;
      }
      renderSelectionOverlay(selection);
      if (refreshPreview) updateSelectionPreview();
    }

    function renderPaperList() {
      paperListEl.innerHTML = "";
      for (const paper of state.papers) {
        const button = document.createElement("button");
        button.className = "paper-item" + (paper.completed ? " completed" : "") + (paper.paper_id === state.currentPaperId ? " active" : "");
        button.innerHTML =
          "<strong>" + paper.paper_id + "</strong>" +
          "<span class='muted'>" + paper.candidate_count + " candidates" + (paper.completed ? " | completed" : "") + "</span>";
        button.addEventListener("click", () => loadPaper(paper.paper_id));
        paperListEl.appendChild(button);
      }
    }

    function renderCandidateList() {
      const detail = state.paperDetail;
      candidateListEl.innerHTML = "";
      if (!detail || !detail.candidates.length) {
        candidateListEl.innerHTML = "<div class='muted'>No saved regions yet.</div>";
        return;
      }
      for (const row of detail.candidates) {
        const card = document.createElement("article");
        card.className = "history-item" + (state.editingCandidateId === row.candidate_id ? " active" : "");
        const warning = row.citation_hint ? "" : "<div class='warning'>Missing citation_hint</div>";
        card.innerHTML =
          "<div><strong>" + row.candidate_id + "</strong> <span class='muted'>" + row.ref_type + "</span></div>" +
          "<div class='muted'>page " + row.page_index + " | doc_order " + row.doc_order + "</div>" +
          "<div class='history-thumb'><img alt='saved region' src='/api/papers/" + encodeURIComponent(state.currentPaperId) + "/candidates/" + row.candidate_id + "/media?t=" + Date.now() + "'></div>" +
          warning +
          "<div>" + (row.citation_hint || "(no citation hint)") + "</div>" +
          "<div class='history-caption'>" + (row.caption_text || "") + "</div>";

        const actions = document.createElement("div");
        actions.className = "history-actions";

        const editBtn = document.createElement("button");
        editBtn.textContent = "Edit";
        editBtn.addEventListener("click", () => startEditingCandidate(row));

        const upBtn = document.createElement("button");
        upBtn.textContent = "Up";
        upBtn.addEventListener("click", () => reorderCandidate(row.candidate_id, -1));

        const downBtn = document.createElement("button");
        downBtn.textContent = "Down";
        downBtn.addEventListener("click", () => reorderCandidate(row.candidate_id, 1));

        const deleteBtn = document.createElement("button");
        deleteBtn.textContent = "Delete";
        deleteBtn.addEventListener("click", async () => {
          const response = await fetch("/api/papers/" + encodeURIComponent(state.currentPaperId) + "/candidates/" + row.candidate_id, {
            method: "DELETE",
          });
          applyPaperDetail(await response.json(), { refreshPages: false });
        });

        actions.append(editBtn, upBtn, downBtn, deleteBtn);
        card.appendChild(actions);
        candidateListEl.appendChild(card);
      }
    }

    function renderPaperDetail(options = {}) {
      const detail = state.paperDetail;
      if (!detail) return;
      const refreshPages = options.refreshPages !== false;
      completedToggleEl.checked = !!detail.completed;
      renderCandidateList();
      renderMissingSequenceWarning();
      if (refreshPages) renderPages();
    }

    async function reorderCandidate(candidateId, delta) {
      const candidates = [...(state.paperDetail ? state.paperDetail.candidates : [])];
      const index = candidates.findIndex((row) => row.candidate_id === candidateId);
      if (index < 0) return;
      const nextIndex = index + delta;
      if (nextIndex < 0 || nextIndex >= candidates.length) return;
      const [row] = candidates.splice(index, 1);
      candidates.splice(nextIndex, 0, row);
      const response = await fetch("/api/papers/" + encodeURIComponent(state.currentPaperId) + "/reorder", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({candidate_ids: candidates.map((item) => item.candidate_id)}),
      });
      applyPaperDetail(await response.json(), { refreshPages: false });
    }

    async function loadPapers() {
      const response = await fetch("/api/papers");
      const payload = await response.json();
      const shardCount = Number(payload.shard_count || 1);
      const shardLabel = shardCount > 1 ? " | shard " + payload.shard_index + "/" + shardCount : "";
      rootLabelEl.textContent = payload.root + shardLabel;
      state.papers = payload.papers || [];
      renderPaperList();
      if (!state.currentPaperId && state.papers.length) {
        await loadPaper(state.papers[0].paper_id);
      }
    }

    async function loadPaper(paperId) {
      state.currentPaperId = paperId;
      state.currentPage = 1;
      state.selection = null;
      state.selectionPreviewUrl = "";
      state.editingCandidateId = "";
      state.pageInfo = {};
      state.loadedPages = new Set();
      state.loadedTextPages = new Set();
      captionTextEl.value = "";
      syncRefTypeFromCaption();
      await refreshCurrentPaper();
    }

    async function refreshCurrentPaper() {
      if (!state.currentPaperId) return;
      const response = await fetch("/api/papers/" + encodeURIComponent(state.currentPaperId));
      applyPaperDetail(await response.json(), { refreshPages: true });
    }

    function applyPaperDetail(detail, options = {}) {
      state.paperDetail = detail;
      if (state.currentPage > state.paperDetail.page_count) state.currentPage = state.paperDetail.page_count;
      state.papers = state.papers.map((paper) => {
        if (paper.paper_id !== detail.paper_id) return paper;
        return {
          ...paper,
          completed: !!detail.completed,
          candidate_count: detail.candidates.length,
          warning_count: detail.warnings.length,
        };
      });
      renderPaperList();
      renderPaperDetail(options);
    }

    function selectionToRenderBBox() {
      if (!state.selection) return null;
      const imageEl = document.querySelector('.page-image[data-page-index="' + state.selection.pageIndex + '"]');
      if (!imageEl || !imageEl.naturalWidth || !imageEl.naturalHeight) return null;
      const scaleX = imageEl.naturalWidth / imageEl.clientWidth;
      const scaleY = imageEl.naturalHeight / imageEl.clientHeight;
      return [
        Math.round(state.selection.left * scaleX),
        Math.round(state.selection.top * scaleY),
        Math.round((state.selection.left + state.selection.width) * scaleX),
        Math.round((state.selection.top + state.selection.height) * scaleY),
      ];
    }

    async function saveCandidate() {
      if (!state.currentPaperId) return;
      const renderBBox = selectionToRenderBBox();
      if (!renderBBox) {
        alert("Please draw a selection first.");
        return;
      }
      const payload = {
        page_index: state.selection.pageIndex,
        ref_type: refTypeEl.value,
        caption_text: captionTextEl.value,
        render_bbox: renderBBox,
      };
      const method = state.editingCandidateId ? "PUT" : "POST";
      const suffix = state.editingCandidateId ? "/candidates/" + state.editingCandidateId : "/candidates";
      const response = await fetch("/api/papers/" + encodeURIComponent(state.currentPaperId) + suffix, {
        method,
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
      });
      state.selection = null;
      state.selectionPreviewUrl = "";
      state.editingCandidateId = "";
      captionTextEl.value = "";
      syncRefTypeFromCaption();
      applyPaperDetail(await response.json(), { refreshPages: false });
      setSelection(null);
      setInteractionMode("box");
    }

    function pointerPosition(event, imageEl) {
      const rect = imageEl.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(event.clientX - rect.left, rect.width)),
        y: Math.max(0, Math.min(event.clientY - rect.top, rect.height)),
      };
    }

    function attachSelectionHandlers(imageEl, pageIndex) {
      let drag = null;

      imageEl.addEventListener("dragstart", (event) => {
        event.preventDefault();
      });

      imageEl.addEventListener("pointerdown", (event) => {
        if (state.interactionMode !== "box") return;
        if (event.button !== 0) return;
        event.preventDefault();
        const start = pointerPosition(event, imageEl);
        drag = { start, pointerId: event.pointerId };
        imageEl.setPointerCapture(event.pointerId);
        setSelection({
          pageIndex,
          left: start.x,
          top: start.y,
          width: 1,
          height: 1,
        }, { refreshPreview: false });
      });

      imageEl.addEventListener("pointermove", (event) => {
        if (state.interactionMode !== "box") return;
        if (!drag) return;
        event.preventDefault();
        const current = pointerPosition(event, imageEl);
        const left = Math.min(drag.start.x, current.x);
        const top = Math.min(drag.start.y, current.y);
        const width = Math.max(1, Math.abs(current.x - drag.start.x));
        const height = Math.max(1, Math.abs(current.y - drag.start.y));
        setSelection({
          pageIndex,
          left,
          top,
          width,
          height,
        }, { refreshPreview: false });
      });

      function finishSelection(event) {
        if (state.interactionMode !== "box") return;
        if (!drag) return;
        event.preventDefault();
        const current = pointerPosition(event, imageEl);
        const left = Math.min(drag.start.x, current.x);
        const top = Math.min(drag.start.y, current.y);
        const width = Math.max(1, Math.abs(current.x - drag.start.x));
        const height = Math.max(1, Math.abs(current.y - drag.start.y));
        drag = null;
        setSelection({
          pageIndex,
          left,
          top,
          width,
          height,
        });
        setInteractionMode("text");
      }

      imageEl.addEventListener("pointerup", finishSelection);
      imageEl.addEventListener("lostpointercapture", (event) => {
        if (drag) {
          finishSelection(event);
        }
      });
    }

    function scrollToPage(pageIndex) {
      const page = document.querySelector('.pdf-page[data-page-index="' + pageIndex + '"]');
      if (page) {
        page.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }

    function startEditingCandidate(row) {
      state.editingCandidateId = row.candidate_id;
      state.currentPage = row.page_index;
      captionTextEl.value = row.caption_text || "";
      syncRefTypeFromCaption(row.ref_type || "figure_ref");
      loadPageImage(row.page_index);
      scrollToPage(row.page_index);
      focusCandidateSelection(row);
      renderCandidateList();
    }

    async function ensurePageInfo(pageIndex) {
      if (state.pageInfo[pageIndex]) {
        return state.pageInfo[pageIndex];
      }
      const response = await fetch("/api/papers/" + encodeURIComponent(state.currentPaperId) + "/pages/" + pageIndex + "/info");
      const payload = await response.json();
      state.pageInfo[pageIndex] = payload;
      return payload;
    }

    async function focusCandidateSelection(row, remaining = 20) {
      const imageEl = document.querySelector('.page-image[data-page-index="' + row.page_index + '"]');
      const bbox = (row.source_bboxes || [])[0];
      if (!imageEl || !bbox) return;
      if (!imageEl.naturalWidth || !imageEl.naturalHeight) {
        if (remaining > 0) {
          setTimeout(() => focusCandidateSelection(row, remaining - 1), 80);
        }
        return;
      }
      const pageInfo = await ensurePageInfo(row.page_index);
      const pageWidth = Number(pageInfo.page_width || 1);
      const pageHeight = Number(pageInfo.page_height || 1);
      setSelection({
        pageIndex: row.page_index,
        left: bbox[0] * imageEl.clientWidth / pageWidth,
        top: bbox[1] * imageEl.clientHeight / pageHeight,
        width: (bbox[2] - bbox[0]) * imageEl.clientWidth / pageWidth,
        height: (bbox[3] - bbox[1]) * imageEl.clientHeight / pageHeight,
      });
    }

    async function renderPages() {
      const detail = state.paperDetail;
      if (!detail || !state.currentPaperId) return;
      const cycle = ++renderCycle;
      pagesStackEl.innerHTML = "";
      if (pageObserver) {
        pageObserver.disconnect();
      }
      pageObserver = new IntersectionObserver((entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
        if (!visible) return;
        state.currentPage = Number(visible.target.dataset.pageIndex || "1");
        if (state.interactionMode === "text") {
          renderTextLayer(state.currentPage);
        }
      }, { root: viewerScrollEl, threshold: [0.35, 0.6, 0.9] });

      state.loadedPages = new Set();
      state.loadedTextPages = new Set();
      for (let pageIndex = 1; pageIndex <= detail.page_count; pageIndex += 1) {
        const page = document.createElement("article");
        page.className = "pdf-page";
        page.dataset.pageIndex = String(pageIndex);
        page.innerHTML =
          "<div class='pdf-page-shell'>" +
          "<img class='page-image' data-page-index='" + pageIndex + "' alt='PDF page " + pageIndex + "' draggable='false'>" +
          "<div class='text-layer' data-page-index='" + pageIndex + "'></div>" +
          "<div class='selection-box' data-page-index='" + pageIndex + "'></div>" +
          "</div>";
        pagesStackEl.appendChild(page);
        pageObserver.observe(page);
        const imageEl = page.querySelector(".page-image");
        attachSelectionHandlers(imageEl, pageIndex);
        imageEl.addEventListener("load", () => {
          if (cycle !== renderCycle) return;
          resizeFitPageImages();
          syncPageShellSizes();
          if (state.interactionMode === "text" && state.currentPage === pageIndex) {
            renderTextLayer(pageIndex);
          }
          if (state.selection && state.selection.pageIndex === pageIndex) {
            renderSelectionOverlay(state.selection);
            updateSelectionPreview();
          }
        });
      }
      setInteractionMode(state.interactionMode);
      refreshPdfGeometry();
      renderSelectionOverlay(state.selection);
      updateSelectionPreview();
      loadAllPageImages();
    }

    async function renderTextLayer(pageIndex) {
      if (!state.currentPaperId) return;
      const imageEl = document.querySelector('.page-image[data-page-index="' + pageIndex + '"]');
      const textLayerEl = document.querySelector('.text-layer[data-page-index="' + pageIndex + '"]');
      if (!imageEl || !textLayerEl || !imageEl.clientWidth || !imageEl.clientHeight) return;
      if (state.loadedTextPages.has(pageIndex)) return;
      state.loadedTextPages.add(pageIndex);
      const response = await fetch("/api/papers/" + encodeURIComponent(state.currentPaperId) + "/pages/" + pageIndex + "/text");
      const payload = await response.json();
      const pageWidth = Number(payload.page_width || 1);
      const pageHeight = Number(payload.page_height || 1);
      const scaleX = imageEl.clientWidth / pageWidth;
      const scaleY = imageEl.clientHeight / pageHeight;
      textLayerEl.innerHTML = "";
      for (const span of payload.spans || []) {
        const node = document.createElement("span");
        node.className = "text-span";
        node.textContent = span.text || "";
        node.style.left = (Number(span.left || 0) * scaleX) + "px";
        node.style.top = (Number(span.top || 0) * scaleY) + "px";
        node.style.width = (Number(span.width || 0) * scaleX + 8) + "px";
        node.style.height = (Number(span.height || 0) * scaleY + 2) + "px";
        node.style.fontSize = (Number(span.font_size || 0) * scaleY) + "px";
        textLayerEl.appendChild(node);
      }
    }

    function selectedTextSpans() {
      const selection = window.getSelection();
      if (!selection || selection.rangeCount === 0 || selection.isCollapsed) return [];
      const selected = [];
      for (const node of document.querySelectorAll(".text-span")) {
        for (let index = 0; index < selection.rangeCount; index += 1) {
          const range = selection.getRangeAt(index);
          if (range.intersectsNode(node)) {
            selected.push(node);
            break;
          }
        }
      }
      return selected;
    }

    document.addEventListener("copy", (event) => {
      if (state.interactionMode !== "text") return;
      const spans = selectedTextSpans();
      if (!spans.length) return;
      const copiedText = spans.map((node) => node.textContent || "").join("").trim();
      if (!copiedText) return;
      event.clipboardData.setData("text/plain", copiedText);
      event.preventDefault();
    });

    document.getElementById("save-candidate").addEventListener("click", saveCandidate);
    document.getElementById("clear-editor").addEventListener("click", () => {
      state.selection = null;
      state.selectionPreviewUrl = "";
      state.editingCandidateId = "";
      captionTextEl.value = "";
      syncRefTypeFromCaption();
      renderCandidateList();
      setSelection(null);
    });
    completedToggleEl.addEventListener("change", async () => {
      if (!state.currentPaperId) return;
      await fetch("/api/papers/" + encodeURIComponent(state.currentPaperId) + "/completed", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ completed: completedToggleEl.checked }),
      });
      await refreshCurrentPaper();
    });
    captionTextEl.addEventListener("input", () => {
      syncRefTypeFromCaption();
    });
    refTypeFigureEl.addEventListener("click", syncRefTypeFromCaption);
    refTypeTableEl.addEventListener("click", syncRefTypeFromCaption);
    modeBoxEl.addEventListener("click", () => setInteractionMode("box"));
    modeTextEl.addEventListener("click", () => setInteractionMode("text"));
    window.addEventListener("resize", refreshPdfGeometry);

    setRefType(refTypeEl.value);
    loadPapers();
  </script>
</body>
</html>
"""
