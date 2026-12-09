"""Local Flask app for reviewing and editing article title overrides."""

from __future__ import annotations

import csv
import io
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, request, send_file

from scimmr.construction.manual_ref_review import _fitz_module, _page_text_overlay, _render_page
from scimmr.construction.shared.manual_reference_candidates import find_origin_pdf


@dataclass(frozen=True)
class TitleOverrideEntry:
    key: str
    discipline: str
    article_id: str
    current_title: str
    override_title: str
    reason: str
    source_markdown_path: str
    paper_dir: Path
    pdf_path: Path | None

    @property
    def has_pdf(self) -> bool:
        return self.pdf_path is not None and self.pdf_path.is_file()

    @property
    def has_override(self) -> bool:
        return bool(self.override_title.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "discipline": self.discipline,
            "article_id": self.article_id,
            "current_title": self.current_title,
            "override_title": self.override_title,
            "reason": self.reason,
            "source_markdown_path": self.source_markdown_path,
            "paper_dir": str(self.paper_dir),
            "pdf_path": "" if self.pdf_path is None else str(self.pdf_path),
            "has_pdf": self.has_pdf,
            "has_override": self.has_override,
        }


def _source_path_from_csv(csv_path: Path, raw_path: str) -> Path:
    path = Path(str(raw_path or "").strip()).expanduser()
    if not path.is_absolute():
        path = csv_path.parent / path
    return path.resolve()


def _paper_dir_from_source_path(source_path: Path) -> Path:
    if source_path.is_dir():
        return source_path.resolve()
    if source_path.suffix:
        return source_path.parent.resolve()
    return source_path.resolve()


class TitleOverrideReviewService:
    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path.expanduser().resolve()
        self.fieldnames: list[str] = []
        self.entries: dict[str, TitleOverrideEntry] = {}
        self._page_count_cache: dict[str, int] = {}
        self._reload()

    def _reload(self) -> None:
        self.fieldnames, self.entries = self._load_entries()

    def _load_entries(self) -> tuple[list[str], dict[str, TitleOverrideEntry]]:
        if not self.csv_path.is_file():
            raise ValueError(f"override csv does not exist: {self.csv_path}")
        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            entries: dict[str, TitleOverrideEntry] = {}
            for row in reader:
                discipline = str(row.get("discipline") or "").strip()
                article_id = str(row.get("article_id") or "").strip()
                if not discipline or not article_id:
                    continue
                source_markdown_path = str(row.get("source_markdown_path") or "").strip()
                source_path = _source_path_from_csv(self.csv_path, source_markdown_path)
                paper_dir = _paper_dir_from_source_path(source_path)
                key = f"{discipline}:{article_id}"
                entries[key] = TitleOverrideEntry(
                    key=key,
                    discipline=discipline,
                    article_id=article_id,
                    current_title=str(row.get("current_title") or "").strip(),
                    override_title=str(row.get("override_title") or "").strip(),
                    reason=str(row.get("reason") or "").strip(),
                    source_markdown_path=source_markdown_path,
                    paper_dir=paper_dir,
                    pdf_path=find_origin_pdf(paper_dir),
                )
        return fieldnames, entries

    def list_entries(self) -> list[TitleOverrideEntry]:
        return sorted(
            self.entries.values(),
            key=lambda entry: (
                1 if entry.has_override else 0,
                1 if not entry.has_pdf else 0,
                entry.discipline,
                entry.article_id,
            ),
        )

    def require_entry(self, key: str) -> TitleOverrideEntry:
        entry = self.entries.get(key)
        if entry is None:
            raise KeyError(key)
        return entry

    def page_count_for(self, key: str) -> int:
        cached = self._page_count_cache.get(key)
        if cached is not None:
            return cached
        entry = self.require_entry(key)
        if not entry.has_pdf or entry.pdf_path is None:
            raise FileNotFoundError(f"missing local pdf for {key}")
        fitz = _fitz_module()
        with fitz.open(entry.pdf_path) as doc:
            page_count = len(doc)
        self._page_count_cache[key] = page_count
        return page_count

    def update_override_title(self, key: str, override_title: str) -> TitleOverrideEntry:
        entry = self.require_entry(key)
        updated_value = str(override_title or "").strip()
        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        updated = False
        for row in rows:
            if (
                str(row.get("discipline") or "").strip() == entry.discipline
                and str(row.get("article_id") or "").strip() == entry.article_id
            ):
                row["override_title"] = updated_value
                updated = True
                break
        if not updated:
            raise KeyError(key)

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            delete=False,
            dir=self.csv_path.parent,
            prefix=f"{self.csv_path.stem}.",
            suffix=".tmp",
        ) as tmp:
            writer = csv.DictWriter(tmp, fieldnames=self.fieldnames or list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
            temp_path = Path(tmp.name)
        temp_path.replace(self.csv_path)
        self._reload()
        return self.require_entry(key)


def create_title_override_review_app(csv_path: Path) -> Flask:
    service = TitleOverrideReviewService(csv_path)
    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        return Response(_INDEX_HTML, mimetype="text/html")

    @app.get("/api/entries")
    def api_entries() -> Response:
        return jsonify({"entries": [entry.to_dict() for entry in service.list_entries()]})

    @app.get("/api/entries/<path:entry_key>")
    def api_entry(entry_key: str) -> Response:
        try:
            entry = service.require_entry(entry_key)
        except KeyError:
            abort(404)
        payload = entry.to_dict()
        if entry.has_pdf:
            try:
                payload["page_count"] = service.page_count_for(entry_key)
            except Exception:
                payload["page_count"] = 0
        else:
            payload["page_count"] = 0
        return jsonify(payload)

    @app.get("/api/entries/<path:entry_key>/pdf")
    def api_entry_pdf(entry_key: str) -> Response:
        try:
            entry = service.require_entry(entry_key)
        except KeyError:
            abort(404)
        if not entry.has_pdf or entry.pdf_path is None:
            abort(404)
        return send_file(entry.pdf_path, mimetype="application/pdf")

    @app.get("/api/entries/<path:entry_key>/pages/<int:page_index>/image")
    def api_entry_page_image(entry_key: str, page_index: int) -> Response:
        try:
            entry = service.require_entry(entry_key)
        except KeyError:
            abort(404)
        if not entry.has_pdf or entry.pdf_path is None:
            abort(404)
        page_count = service.page_count_for(entry_key)
        if page_index <= 0 or page_index > page_count:
            abort(404)
        png, _, _, _, _ = _render_page(str(entry.pdf_path), page_index)
        response = send_file(
            io.BytesIO(png),
            mimetype="image/png",
            download_name=f"{entry.article_id}_{page_index}.png",
        )
        response.cache_control.public = True
        response.cache_control.max_age = 3600
        return response

    @app.get("/api/entries/<path:entry_key>/pages/<int:page_index>/text")
    def api_entry_page_text(entry_key: str, page_index: int) -> Response:
        try:
            entry = service.require_entry(entry_key)
        except KeyError:
            abort(404)
        if not entry.has_pdf or entry.pdf_path is None:
            abort(404)
        page_count = service.page_count_for(entry_key)
        if page_index <= 0 or page_index > page_count:
            abort(404)
        return jsonify(_page_text_overlay(str(entry.pdf_path), page_index))

    @app.post("/api/entries/<path:entry_key>")
    def api_save_entry(entry_key: str) -> Response:
        payload = request.get_json(silent=True) or {}
        override_title = str(payload.get("override_title") or "")
        try:
            entry = service.update_override_title(entry_key, override_title)
        except KeyError:
            abort(404)
        return jsonify({"entry": entry.to_dict(), "saved": True})

    return app


def run_title_override_review_server(csv_path: Path, *, host: str, port: int) -> None:
    app = create_title_override_review_app(csv_path)
    app.run(host=host, port=port, debug=False)


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Article Title Override Review</title>
  <style>
    :root {
      --bg: #f5f1ea;
      --panel: #fffdf9;
      --line: #d8d0c2;
      --ink: #2a241d;
      --muted: #786f62;
      --accent: #8f3c24;
      --warn: #9f2f2f;
      --warn-bg: #fff0f0;
      --ok: #3b6f2a;
      --ok-bg: #edf7e8;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      color: var(--ink);
      background: var(--bg);
      font: 14px/1.45 "Helvetica Neue", Helvetica, Arial, sans-serif;
    }
    button, input, textarea { font: inherit; }
    button {
      border: 1px solid var(--line);
      background: white;
      color: var(--ink);
      border-radius: 10px;
      padding: 10px 14px;
      cursor: pointer;
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: white;
    }
    .app {
      height: 100vh;
      display: grid;
      grid-template-columns: 340px minmax(0, 1fr) 420px;
    }
    .sidebar, .editor {
      background: rgba(255, 253, 249, 0.96);
      border-right: 1px solid var(--line);
      overflow: auto;
      padding: 18px;
    }
    .editor {
      border-right: 0;
      border-left: 1px solid var(--line);
    }
    .viewer {
      min-width: 0;
      display: flex;
      flex-direction: column;
      background: #e7e0d4;
    }
    .panel-title {
      margin: 0 0 8px;
      font-size: 18px;
    }
    .muted { color: var(--muted); }
    .search {
      width: 100%;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 10px;
      margin-bottom: 12px;
      background: white;
    }
    .entry-list {
      display: grid;
      gap: 10px;
    }
    .entry-button {
      width: 100%;
      text-align: left;
      padding: 12px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: white;
    }
    .entry-button.active {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(143, 60, 36, 0.12);
    }
    .entry-button.missing-pdf {
      border-color: #e0aaaa;
      background: var(--warn-bg);
    }
    .entry-button.has-override {
      background: var(--ok-bg);
      border-color: #bfd6b1;
    }
    .entry-meta {
      margin-top: 6px;
      font-size: 12px;
      color: var(--muted);
    }
    .viewer-header {
      padding: 14px 18px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 253, 249, 0.9);
    }
    .pdf-frame {
      flex: 1;
      min-width: 0;
      min-height: 0;
      overflow: auto;
      padding: 16px;
      display: flex;
      justify-content: center;
      align-items: flex-start;
    }
    .page-shell {
      position: relative;
      width: fit-content;
      max-width: 100%;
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
    }
    .text-layer {
      position: absolute;
      inset: 0;
      overflow: hidden;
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
    .viewer-toolbar {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 18px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 253, 249, 0.9);
    }
    .viewer-empty {
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      color: var(--muted);
      text-align: center;
    }
    .field-label {
      display: block;
      margin: 14px 0 6px;
      font-weight: 600;
    }
    .text-input {
      width: 100%;
      min-height: 120px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 10px;
      resize: vertical;
      background: white;
    }
    .warning {
      padding: 10px 12px;
      border: 1px solid #e0aaaa;
      background: var(--warn-bg);
      border-radius: 10px;
      color: var(--warn);
      margin-top: 12px;
    }
    .status {
      margin-top: 10px;
      min-height: 20px;
      color: var(--muted);
    }
    .stats {
      display: flex;
      gap: 10px;
      margin-bottom: 12px;
      font-size: 12px;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <h1 class="panel-title">Title Override Review</h1>
      <div class="stats" id="stats"></div>
      <input id="search-input" class="search" type="search" placeholder="Search by article id, title, discipline">
      <div id="entry-list" class="entry-list"></div>
    </aside>
    <main class="viewer">
      <div class="viewer-header">
        <div id="viewer-title"><strong>Select an entry</strong></div>
        <div id="viewer-subtitle" class="muted"></div>
      </div>
      <div id="viewer-toolbar" class="viewer-toolbar" style="display:none;">
        <button id="prev-page-button" type="button">Prev</button>
        <button id="next-page-button" type="button">Next</button>
        <span id="page-indicator" class="muted">Page 0 / 0</span>
        <a id="raw-pdf-link" class="muted" href="#" target="_blank" rel="noopener noreferrer">Open raw PDF</a>
      </div>
      <div id="pdf-frame" class="pdf-frame" style="display:none;">
        <div id="page-shell" class="page-shell">
          <img id="page-image" class="page-image" alt="Rendered PDF page">
          <div id="text-layer" class="text-layer"></div>
        </div>
      </div>
      <div id="viewer-empty" class="viewer-empty">Choose an entry from the left to review its PDF.</div>
    </main>
    <aside class="editor">
      <h2 class="panel-title">Edit Override</h2>
      <div><strong>Current title:</strong> <span id="current-title" class="muted">-</span></div>
      <div style="margin-top: 8px;"><strong>Reason:</strong> <span id="reason-text" class="muted">-</span></div>
      <div style="margin-top: 8px;"><strong>Source:</strong> <span id="source-path" class="muted">-</span></div>
      <div id="missing-pdf-warning" class="warning" style="display:none;">Missing local PDF. This entry stays red until a PDF is added.</div>
      <label class="field-label" for="override-title-input">Override title</label>
      <textarea id="override-title-input" class="text-input" placeholder="Paste the resolved article title here"></textarea>
      <div style="margin-top: 12px; display: flex; gap: 10px;">
        <button id="save-button" class="primary">Save</button>
        <button id="reload-button">Reload CSV</button>
      </div>
      <div id="save-status" class="status"></div>
    </aside>
  </div>
  <script>
    let entries = [];
    let filteredEntries = [];
    let selectedKey = "";
    let currentPage = 1;
    let currentPageCount = 0;
    const textPayloadCache = {};

    function byId(id) {
      return document.getElementById(id);
    }

    function text(value) {
      return String(value || "");
    }

    function escapeHtml(value) {
      return text(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function setStatus(message) {
      byId("save-status").textContent = message || "";
    }

    function updateStats() {
      const total = entries.length;
      const resolved = entries.filter((entry) => text(entry.override_title).trim()).length;
      const missingPdf = entries.filter((entry) => !entry.has_pdf).length;
      byId("stats").innerHTML =
        "<span>Total: " + total + "</span>" +
        "<span>Saved: " + resolved + "</span>" +
        "<span>Missing local PDF: " + missingPdf + "</span>";
    }

    function renderEntryList() {
      const listEl = byId("entry-list");
      if (!filteredEntries.length) {
        listEl.innerHTML = "<div class='muted'>No matching entries.</div>";
        return;
      }
      listEl.innerHTML = filteredEntries.map((entry) => {
        const classes = ["entry-button"];
        if (entry.key === selectedKey) classes.push("active");
        if (!entry.has_pdf) classes.push("missing-pdf");
        if (text(entry.override_title).trim()) classes.push("has-override");
        const titleText = text(entry.override_title).trim() || entry.current_title || "(empty current title)";
        const pdfText = entry.has_pdf ? "PDF ready" : "Missing local PDF";
        return (
          "<button class='" + classes.join(" ") + "' data-key='" + escapeHtml(entry.key) + "'>" +
            "<div><strong>" + escapeHtml(entry.article_id) + "</strong></div>" +
            "<div>" + escapeHtml(titleText) + "</div>" +
            "<div class='entry-meta'>" + escapeHtml(entry.discipline + " · " + pdfText) + "</div>" +
          "</button>"
        );
      }).join("");
      Array.from(listEl.querySelectorAll("[data-key]")).forEach((button) => {
        button.addEventListener("click", () => selectEntry(button.getAttribute("data-key") || ""));
      });
    }

    function applyFilter() {
      const previousSelectedKey = selectedKey;
      const needle = text(byId("search-input").value).trim().toLowerCase();
      if (!needle) {
        filteredEntries = entries.slice();
      } else {
        filteredEntries = entries.filter((entry) => {
          const haystack = [
            entry.discipline,
            entry.article_id,
            entry.current_title,
            entry.override_title,
            entry.reason,
          ].join(" ").toLowerCase();
          return haystack.includes(needle);
        });
      }
      if (filteredEntries.length && !filteredEntries.some((entry) => entry.key === selectedKey)) {
        selectedKey = filteredEntries[0].key;
      }
      renderEntryList();
      renderSelectedEntry();
      if (selectedKey && selectedKey !== previousSelectedKey) {
        selectEntry(selectedKey).catch((error) => {
          console.error(error);
          setStatus("Failed to load PDF metadata.");
        });
      }
    }

    function currentEntry() {
      return entries.find((entry) => entry.key === selectedKey) || null;
    }

    function setViewerEmpty(message) {
      const empty = byId("viewer-empty");
      empty.style.display = "flex";
      empty.textContent = message;
    }

    function clearTextLayer() {
      byId("text-layer").innerHTML = "";
    }

    function syncPageShellSize() {
      const shell = byId("page-shell");
      const image = byId("page-image");
      if (!image.clientWidth || !image.clientHeight) return;
      shell.style.width = image.clientWidth + "px";
      shell.style.height = image.clientHeight + "px";
    }

    async function renderTextLayer() {
      const entry = currentEntry();
      const image = byId("page-image");
      const textLayer = byId("text-layer");
      if (!entry || !entry.has_pdf || !image.clientWidth || !image.clientHeight) {
        clearTextLayer();
        return;
      }
      const cacheKey = entry.key + "::" + currentPage;
      let payload = textPayloadCache[cacheKey];
      if (!payload) {
        const response = await fetch("/api/entries/" + encodeURIComponent(entry.key) + "/pages/" + currentPage + "/text");
        if (!response.ok) {
          clearTextLayer();
          return;
        }
        payload = await response.json();
        textPayloadCache[cacheKey] = payload;
      }
      const pageWidth = Number(payload.page_width || 1);
      const pageHeight = Number(payload.page_height || 1);
      const scaleX = image.clientWidth / pageWidth;
      const scaleY = image.clientHeight / pageHeight;
      textLayer.innerHTML = "";
      for (const span of payload.spans || []) {
        const node = document.createElement("span");
        node.className = "text-span";
        node.textContent = span.text || "";
        node.style.left = (Number(span.left || 0) * scaleX) + "px";
        node.style.top = (Number(span.top || 0) * scaleY) + "px";
        node.style.width = (Number(span.width || 0) * scaleX + 8) + "px";
        node.style.height = (Number(span.height || 0) * scaleY + 2) + "px";
        node.style.fontSize = (Number(span.font_size || 0) * scaleY) + "px";
        textLayer.appendChild(node);
      }
    }

    function setPageIndicator() {
      byId("page-indicator").textContent = "Page " + currentPage + " / " + currentPageCount;
      byId("prev-page-button").disabled = currentPage <= 1;
      byId("next-page-button").disabled = currentPageCount <= 0 || currentPage >= currentPageCount;
    }

    function renderPageImage() {
      const entry = currentEntry();
      const image = byId("page-image");
      const frame = byId("pdf-frame");
      const toolbar = byId("viewer-toolbar");
      if (!entry || !entry.has_pdf || currentPageCount <= 0) {
        toolbar.style.display = "none";
        frame.style.display = "none";
        image.style.display = "none";
        image.removeAttribute("src");
        clearTextLayer();
        return;
      }
      setPageIndicator();
      toolbar.style.display = "flex";
      byId("raw-pdf-link").href = "/api/entries/" + encodeURIComponent(entry.key) + "/pdf";
      clearTextLayer();
      image.onerror = () => {
        toolbar.style.display = "none";
        frame.style.display = "none";
        image.style.display = "none";
        clearTextLayer();
        setViewerEmpty("Failed to render PDF preview. Use 'Open raw PDF' to inspect the file directly.");
      };
      image.onload = async () => {
        frame.style.display = "flex";
        image.style.display = "block";
        byId("viewer-empty").style.display = "none";
        syncPageShellSize();
        try {
          await renderTextLayer();
        } catch (error) {
          console.error(error);
        }
      };
      image.src = "/api/entries/" + encodeURIComponent(entry.key) + "/pages/" + currentPage + "/image";
    }

    function renderSelectedEntry() {
      const entry = currentEntry();
      const image = byId("page-image");
      const frame = byId("pdf-frame");
      const toolbar = byId("viewer-toolbar");
      if (!entry) {
        byId("viewer-title").innerHTML = "<strong>Select an entry</strong>";
        byId("viewer-subtitle").textContent = "";
        byId("current-title").textContent = "-";
        byId("reason-text").textContent = "-";
        byId("source-path").textContent = "-";
        byId("override-title-input").value = "";
        byId("missing-pdf-warning").style.display = "none";
        currentPage = 1;
        currentPageCount = 0;
        toolbar.style.display = "none";
        frame.style.display = "none";
        image.style.display = "none";
        image.removeAttribute("src");
        clearTextLayer();
        setViewerEmpty("Choose an entry from the left to review its PDF.");
        return;
      }
      byId("viewer-title").innerHTML = "<strong>" + escapeHtml(entry.article_id) + "</strong>";
      byId("viewer-subtitle").textContent = entry.discipline;
      byId("current-title").textContent = entry.current_title || "(empty)";
      byId("reason-text").textContent = entry.reason || "-";
      byId("source-path").textContent = entry.source_markdown_path || "-";
      byId("override-title-input").value = entry.override_title || "";
      if (entry.has_pdf) {
        byId("missing-pdf-warning").style.display = "none";
        if (currentPageCount <= 0) {
          toolbar.style.display = "none";
          frame.style.display = "none";
          image.style.display = "none";
          image.removeAttribute("src");
          clearTextLayer();
          setViewerEmpty("Loading PDF preview...");
          return;
        }
        renderPageImage();
      } else {
        byId("missing-pdf-warning").style.display = "block";
        currentPage = 1;
        currentPageCount = 0;
        toolbar.style.display = "none";
        frame.style.display = "none";
        image.style.display = "none";
        image.removeAttribute("src");
        clearTextLayer();
        setViewerEmpty("Missing local PDF for this entry. Add the PDF later and reload.");
      }
    }

    async function selectEntry(key) {
      selectedKey = key;
      currentPage = 1;
      currentPageCount = 0;
      renderEntryList();
      renderSelectedEntry();
      setStatus("");
      const response = await fetch("/api/entries/" + encodeURIComponent(key));
      if (!response.ok) {
        setStatus("Failed to load PDF metadata.");
        return;
      }
      const detail = await response.json();
      entries = entries.map((entry) => entry.key === key ? detail : entry);
      currentPageCount = Number(detail.page_count || 0);
      renderEntryList();
      renderSelectedEntry();
    }

    async function loadEntries() {
      setStatus("Loading CSV...");
      const response = await fetch("/api/entries");
      const payload = await response.json();
      entries = Array.isArray(payload.entries) ? payload.entries : [];
      updateStats();
      filteredEntries = entries.slice();
      applyFilter();
      setStatus("");
    }

    async function saveCurrentEntry() {
      const entry = currentEntry();
      if (!entry) return;
      setStatus("Saving...");
      const response = await fetch("/api/entries/" + encodeURIComponent(entry.key), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ override_title: byId("override-title-input").value }),
      });
      if (!response.ok) {
        setStatus("Save failed.");
        return;
      }
      const payload = await response.json();
      const saved = payload.entry || null;
      if (!saved) {
        setStatus("Save failed.");
        return;
      }
      entries = entries.map((item) => item.key === saved.key ? saved : item);
      updateStats();
      applyFilter();
      setStatus("Saved.");
    }

    byId("search-input").addEventListener("input", applyFilter);
    byId("save-button").addEventListener("click", saveCurrentEntry);
    byId("reload-button").addEventListener("click", loadEntries);
    byId("prev-page-button").addEventListener("click", () => {
      if (currentPage > 1) {
        currentPage -= 1;
        renderPageImage();
      }
    });
    byId("next-page-button").addEventListener("click", () => {
      if (currentPage < currentPageCount) {
        currentPage += 1;
        renderPageImage();
      }
    });
    window.addEventListener("resize", () => {
      const image = byId("page-image");
      if (!image.clientWidth || !image.clientHeight) return;
      syncPageShellSize();
      renderTextLayer().catch((error) => {
        console.error(error);
      });
    });
    loadEntries().catch((error) => {
      console.error(error);
      setStatus("Failed to load entries.");
    });
  </script>
</body>
</html>
"""


__all__ = [
    "TitleOverrideEntry",
    "TitleOverrideReviewService",
    "_INDEX_HTML",
    "create_title_override_review_app",
    "run_title_override_review_server",
]
