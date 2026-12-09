"""Local Flask app for annotating subfigure counts in benchmark images."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from flask import Flask, Response, abort, jsonify, request, send_file


def _coerce_subfigure_count(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("subfigure_count must be an integer") from exc
    if value < 1:
        raise ValueError("subfigure_count must be >= 1")
    return value


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class BenchmarkImageEntry:
    key: str
    discipline: str
    article_id: str
    filename: str
    image_path: Path
    subfigure_count: int | None
    updated_at: str

    @property
    def is_completed(self) -> bool:
        return self.subfigure_count is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "discipline": self.discipline,
            "article_id": self.article_id,
            "filename": self.filename,
            "image_path": str(self.image_path),
            "subfigure_count": self.subfigure_count,
            "updated_at": self.updated_at,
            "is_completed": self.is_completed,
        }


class BenchmarkSubfigureReviewService:
    def __init__(self, root: Path, *, annotations_path: Path | None = None) -> None:
        self.root = root.expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"benchmark root does not exist or is not a directory: {self.root}")
        self.annotations_path = (annotations_path or (self.root / "subfigure_annotations.json")).expanduser().resolve()
        self.annotations = self._load_annotations()
        self.entries = self._scan_entries()

    def _load_annotations(self) -> dict[str, dict[str, Any]]:
        if not self.annotations_path.is_file():
            return {}
        try:
            payload = json.loads(self.annotations_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        raw_annotations = payload.get("annotations") if isinstance(payload, dict) else {}
        if not isinstance(raw_annotations, dict):
            return {}
        annotations: dict[str, dict[str, Any]] = {}
        for key, raw_value in raw_annotations.items():
            if not isinstance(key, str):
                continue
            if isinstance(raw_value, dict):
                try:
                    subfigure_count = _coerce_subfigure_count(raw_value.get("subfigure_count"))
                except ValueError:
                    continue
                updated_at = str(raw_value.get("updated_at") or "").strip()
            else:
                try:
                    subfigure_count = _coerce_subfigure_count(raw_value)
                except ValueError:
                    continue
                updated_at = ""
            if subfigure_count is None:
                continue
            annotations[key] = {
                "subfigure_count": subfigure_count,
                "updated_at": updated_at,
            }
        return annotations

    def _scan_entries(self) -> dict[str, BenchmarkImageEntry]:
        entries: dict[str, BenchmarkImageEntry] = {}
        for image_path in sorted(self.root.glob("*/*/images/*.png")):
            relative = image_path.relative_to(self.root)
            parts = relative.parts
            if len(parts) != 4:
                continue
            key = relative.as_posix()
            annotation = self.annotations.get(key, {})
            entries[key] = BenchmarkImageEntry(
                key=key,
                discipline=parts[0],
                article_id=parts[1],
                filename=parts[3],
                image_path=image_path.resolve(),
                subfigure_count=annotation.get("subfigure_count"),
                updated_at=str(annotation.get("updated_at") or ""),
            )
        return entries

    def list_entries(self) -> list[BenchmarkImageEntry]:
        return sorted(
            self.entries.values(),
            key=lambda entry: (
                1 if entry.is_completed else 0,
                entry.discipline,
                entry.article_id,
                entry.filename,
            ),
        )

    def stats(self) -> dict[str, int]:
        total = len(self.entries)
        completed = sum(1 for entry in self.entries.values() if entry.is_completed)
        return {
            "total": total,
            "completed": completed,
            "remaining": total - completed,
        }

    def require_entry(self, key: str) -> BenchmarkImageEntry:
        entry = self.entries.get(key)
        if entry is None or not entry.image_path.is_file():
            raise KeyError(key)
        return entry

    def _write_annotations(self) -> None:
        payload = {
            "root": str(self.root),
            "annotations": self.annotations,
        }
        self.annotations_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            delete=False,
            dir=self.annotations_path.parent,
            prefix=f"{self.annotations_path.stem}.",
            suffix=".tmp",
        ) as tmp:
            json.dump(payload, tmp, ensure_ascii=False, indent=2, sort_keys=True)
            tmp.write("\n")
            temp_path = Path(tmp.name)
        temp_path.replace(self.annotations_path)

    def update_annotation(self, key: str, subfigure_count: int | None) -> BenchmarkImageEntry:
        entry = self.require_entry(key)
        if subfigure_count is None:
            self.annotations.pop(key, None)
            updated_entry = replace(entry, subfigure_count=None, updated_at="")
        else:
            updated_at = _utc_timestamp()
            self.annotations[key] = {
                "subfigure_count": subfigure_count,
                "updated_at": updated_at,
            }
            updated_entry = replace(entry, subfigure_count=subfigure_count, updated_at=updated_at)
        self.entries[key] = updated_entry
        self._write_annotations()
        return updated_entry


def create_benchmark_subfigure_review_app(
    root: Path,
    *,
    annotations_path: Path | None = None,
) -> Flask:
    service = BenchmarkSubfigureReviewService(root, annotations_path=annotations_path)
    app = Flask(__name__)

    def _entry_payload(entry: BenchmarkImageEntry) -> dict[str, Any]:
        payload = entry.to_dict()
        encoded_key = quote(entry.key, safe="")
        payload["image_url"] = f"api/entry-image?key={encoded_key}"
        payload["save_url"] = f"api/entry-annotation?key={encoded_key}"
        return payload

    @app.get("/")
    def index() -> Response:
        return Response(_INDEX_HTML, mimetype="text/html")

    @app.get("/api/entries")
    def api_entries() -> Response:
        return jsonify(
            {
                "entries": [_entry_payload(entry) for entry in service.list_entries()],
                "stats": service.stats(),
                "annotations_path": str(service.annotations_path),
            }
        )

    @app.get("/api/entry-image")
    def api_entry_image_query() -> Response:
        entry_key = str(request.args.get("key") or "").strip()
        if not entry_key:
            abort(404)
        try:
            entry = service.require_entry(entry_key)
        except KeyError:
            abort(404)
        response = send_file(entry.image_path, mimetype="image/png")
        response.cache_control.public = True
        response.cache_control.max_age = 3600
        return response

    @app.post("/api/entry-annotation")
    def api_save_entry_query() -> Response:
        entry_key = str(request.args.get("key") or "").strip()
        if not entry_key:
            abort(404)
        payload = request.get_json(silent=True) or {}
        try:
            subfigure_count = _coerce_subfigure_count(payload.get("subfigure_count"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        try:
            entry = service.update_annotation(entry_key, subfigure_count)
        except KeyError:
            abort(404)
        return jsonify({"saved": True, "entry": _entry_payload(entry), "stats": service.stats()})

    @app.get("/api/entries/<path:entry_key>/image")
    def api_entry_image(entry_key: str) -> Response:
        try:
            entry = service.require_entry(entry_key)
        except KeyError:
            abort(404)
        response = send_file(entry.image_path, mimetype="image/png")
        response.cache_control.public = True
        response.cache_control.max_age = 3600
        return response

    @app.post("/api/entries/<path:entry_key>")
    def api_save_entry(entry_key: str) -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            subfigure_count = _coerce_subfigure_count(payload.get("subfigure_count"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        try:
            entry = service.update_annotation(entry_key, subfigure_count)
        except KeyError:
            abort(404)
        return jsonify({"saved": True, "entry": _entry_payload(entry), "stats": service.stats()})

    return app


def run_benchmark_subfigure_review_server(
    root: Path,
    *,
    annotations_path: Path | None = None,
    host: str,
    port: int,
) -> None:
    app = create_benchmark_subfigure_review_app(root, annotations_path=annotations_path)
    app.run(host=host, port=port, debug=False)


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Subfigure Count Review</title>
  <style>
    :root {
      --bg: #f3f0e8;
      --panel: #fffdf8;
      --line: #d8cfbe;
      --ink: #1f1b16;
      --muted: #71685c;
      --accent: #8a4b1f;
      --accent-soft: #f3e2d0;
      --ok: #2d6a4f;
      --ok-soft: #e9f5ee;
      --warn: #a64545;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; overflow: hidden; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 14px/1.45 "Helvetica Neue", Helvetica, Arial, sans-serif;
    }
    button, input { font: inherit; }
    button {
      border: 1px solid var(--line);
      border-radius: 10px;
      background: white;
      color: var(--ink);
      padding: 10px 14px;
      cursor: pointer;
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: white;
    }
    button:disabled {
      cursor: default;
      opacity: 0.55;
    }
    .app {
      height: 100vh;
      display: grid;
      grid-template-columns: 320px minmax(0, 1fr) 320px;
    }
    .sidebar,
    .controls {
      background: rgba(255, 253, 248, 0.96);
      padding: 18px;
      overflow: auto;
    }
    .sidebar {
      border-right: 1px solid var(--line);
    }
    .controls {
      border-left: 1px solid var(--line);
    }
    .viewer {
      min-width: 0;
      min-height: 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .viewer-header {
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 253, 248, 0.9);
    }
    h1, h2, h3, p {
      margin-top: 0;
    }
    .muted {
      color: var(--muted);
    }
    .stat-box,
    .info-box {
      border: 1px solid var(--line);
      border-radius: 14px;
      background: white;
      padding: 12px 14px;
      margin-bottom: 14px;
    }
    .search {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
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
      border: 1px solid var(--line);
      border-radius: 12px;
      background: white;
      padding: 12px;
    }
    .entry-button.active {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(138, 75, 31, 0.14);
      background: #fff9f2;
    }
    .entry-button.completed {
      background: var(--ok-soft);
      border-color: #bedcc9;
    }
    .entry-title {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: baseline;
      margin-bottom: 6px;
      font-weight: 600;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 34px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      background: #efe7da;
      color: var(--ink);
    }
    .badge.completed {
      background: #d9efdf;
      color: var(--ok);
    }
    .entry-meta {
      font-size: 12px;
      color: var(--muted);
      word-break: break-word;
    }
    .image-stage {
      flex: 1;
      min-height: 0;
      padding: 20px;
      overflow: auto;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .image-card {
      width: min(100%, 1100px);
      height: 100%;
      min-height: 240px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: white;
      box-shadow: 0 14px 38px rgba(39, 27, 12, 0.08);
      padding: 18px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 12px;
    }
    .image-card img {
      display: block;
      max-width: 100%;
      max-height: calc(100vh - 260px);
      object-fit: contain;
    }
    .image-debug {
      width: 100%;
      padding-top: 8px;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: 12px;
    }
    .image-debug a {
      color: var(--accent);
      text-decoration: none;
    }
    .image-debug a:hover {
      text-decoration: underline;
    }
    .nav-row,
    .action-row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .nav-row button,
    .action-row button {
      flex: 1 1 120px;
    }
    .subfigure-count-input {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px 14px;
      font-size: 18px;
      margin-bottom: 10px;
      background: white;
    }
    .status {
      min-height: 22px;
      color: var(--muted);
      margin-bottom: 12px;
    }
    .status.error {
      color: var(--warn);
    }
    .empty {
      padding: 28px;
      text-align: center;
      color: var(--muted);
    }
    code {
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      font-size: 12px;
    }
    @media (max-width: 1100px) {
      .app {
        grid-template-columns: 280px minmax(0, 1fr);
      }
      .controls {
        grid-column: 1 / -1;
        border-left: 0;
        border-top: 1px solid var(--line);
      }
    }
    @media (max-width: 760px) {
      .app {
        display: block;
      }
      .sidebar,
      .controls {
        border: 0;
        border-bottom: 1px solid var(--line);
      }
      .image-card img {
        max-height: 70vh;
      }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <h1>Subfigure Count Review</h1>
      <div class="stat-box">
        <div id="progress-text">Loading...</div>
        <div class="muted" id="annotation-file"></div>
      </div>
      <input id="search-input" class="search" type="search" placeholder="Filter by discipline, article, filename">
      <div id="entry-list" class="entry-list"></div>
    </aside>
    <main class="viewer">
      <div class="viewer-header">
        <h2 id="viewer-title">Loading...</h2>
        <div class="muted" id="viewer-subtitle"></div>
      </div>
      <div class="image-stage">
        <div class="image-card">
          <img id="figure-image" alt="Benchmark figure">
          <div id="empty-state" class="empty" hidden>No benchmark images found.</div>
          <div class="image-debug">
            <div><a id="open-image-link" href="#" target="_blank" rel="noopener">Open image directly</a></div>
            <div><code id="image-url-code">-</code></div>
          </div>
        </div>
      </div>
    </main>
    <aside class="controls">
      <div class="info-box">
        <h3>Controls</h3>
        <p class="muted">Enter the number of subfigures for the current image. Use arrow keys to move, Enter to save.</p>
      </div>
      <div class="nav-row">
        <button id="prev-button" type="button">Prev</button>
        <button id="next-button" type="button">Next</button>
      </div>
      <label for="subfigure-count-input">Subfigure count</label>
      <input id="subfigure-count-input" class="subfigure-count-input" type="number" min="1" inputmode="numeric" placeholder="e.g. 4">
      <div class="action-row">
        <button id="save-button" class="primary" type="button">Save Count</button>
        <button id="clear-button" type="button">Clear</button>
      </div>
      <div id="status-text" class="status"></div>
      <div class="info-box">
        <h3>Current image</h3>
        <p><strong>Discipline</strong><br><span id="meta-discipline">-</span></p>
        <p><strong>Article</strong><br><span id="meta-article">-</span></p>
        <p><strong>File</strong><br><span id="meta-file">-</span></p>
        <p><strong>Relative path</strong><br><code id="meta-path">-</code></p>
      </div>
    </aside>
  </div>
  <script>
    const state = {
      entries: [],
      visibleIndexes: [],
      currentActualIndex: -1,
    };

    const entryListEl = document.getElementById("entry-list");
    const progressTextEl = document.getElementById("progress-text");
    const annotationFileEl = document.getElementById("annotation-file");
    const searchInputEl = document.getElementById("search-input");
    const viewerTitleEl = document.getElementById("viewer-title");
    const viewerSubtitleEl = document.getElementById("viewer-subtitle");
    const figureImageEl = document.getElementById("figure-image");
    const emptyStateEl = document.getElementById("empty-state");
    const subfigureCountInputEl = document.getElementById("subfigure-count-input");
    const statusTextEl = document.getElementById("status-text");
    const prevButtonEl = document.getElementById("prev-button");
    const nextButtonEl = document.getElementById("next-button");
    const saveButtonEl = document.getElementById("save-button");
    const clearButtonEl = document.getElementById("clear-button");
    const metaDisciplineEl = document.getElementById("meta-discipline");
    const metaArticleEl = document.getElementById("meta-article");
    const metaFileEl = document.getElementById("meta-file");
    const metaPathEl = document.getElementById("meta-path");
    const openImageLinkEl = document.getElementById("open-image-link");
    const imageUrlCodeEl = document.getElementById("image-url-code");

    function currentEntry() {
      if (state.currentActualIndex < 0 || state.currentActualIndex >= state.entries.length) {
        return null;
      }
      return state.entries[state.currentActualIndex];
    }

    function setStatus(message, isError = false) {
      statusTextEl.textContent = message;
      statusTextEl.className = isError ? "status error" : "status";
    }

    function updateProgress(stats) {
      progressTextEl.textContent = `${stats.completed} / ${stats.total} completed`;
      annotationFileEl.textContent = `Saved to: ${state.annotationsPath || "-"}`;
    }

    async function loadImage(entry) {
      imageUrlCodeEl.textContent = entry.image_url || "-";
      openImageLinkEl.href = entry.image_url || "#";
      figureImageEl.removeAttribute("src");
      figureImageEl.hidden = true;
      setStatus("Loading image...");
      try {
        const response = await fetch(entry.image_url);
        if (!response.ok) {
          throw new Error(`Image request failed: HTTP ${response.status}`);
        }
        const blob = await response.blob();
        if (state.currentImageObjectUrl) {
          URL.revokeObjectURL(state.currentImageObjectUrl);
        }
        state.currentImageObjectUrl = URL.createObjectURL(blob);
        figureImageEl.src = state.currentImageObjectUrl;
        figureImageEl.hidden = false;
      } catch (error) {
        setStatus(error instanceof Error ? error.message : "Image failed to load.", true);
        imageUrlCodeEl.textContent = `image failed to load: ${entry.image_url}`;
      }
    }

    function renderList() {
      entryListEl.innerHTML = "";
      const query = searchInputEl.value.trim().toLowerCase();
      state.visibleIndexes = [];
      state.entries.forEach((entry, actualIndex) => {
        const haystack = `${entry.discipline} ${entry.article_id} ${entry.filename} ${entry.key}`.toLowerCase();
        if (query && !haystack.includes(query)) {
          return;
        }
        state.visibleIndexes.push(actualIndex);
        const button = document.createElement("button");
        button.type = "button";
        button.className = "entry-button";
        if (entry.is_completed) {
          button.classList.add("completed");
        }
        if (actualIndex === state.currentActualIndex) {
          button.classList.add("active");
        }
        const title = document.createElement("div");
        title.className = "entry-title";
        const name = document.createElement("span");
        name.textContent = entry.filename;
        const badge = document.createElement("span");
        badge.className = "badge" + (entry.is_completed ? " completed" : "");
        badge.textContent = entry.is_completed ? String(entry.subfigure_count) : "Pending";
        title.appendChild(name);
        title.appendChild(badge);
        const meta = document.createElement("div");
        meta.className = "entry-meta";
        meta.textContent = `${entry.discipline} / ${entry.article_id}`;
        button.appendChild(title);
        button.appendChild(meta);
        button.addEventListener("click", () => saveThenSelect(actualIndex));
        entryListEl.appendChild(button);
      });
      if (!state.visibleIndexes.length) {
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = state.entries.length ? "No entries match this filter." : "No benchmark images found.";
        entryListEl.appendChild(empty);
      }
    }

    function renderCurrentEntry() {
      const entry = currentEntry();
      const hasEntries = state.entries.length > 0;
      figureImageEl.hidden = !hasEntries;
      emptyStateEl.hidden = hasEntries;
      prevButtonEl.disabled = !hasEntries;
      nextButtonEl.disabled = !hasEntries;
      saveButtonEl.disabled = !hasEntries;
      clearButtonEl.disabled = !hasEntries;
      subfigureCountInputEl.disabled = !hasEntries;
      if (!entry) {
        viewerTitleEl.textContent = hasEntries ? "Select an image" : "No images found";
        viewerSubtitleEl.textContent = hasEntries ? "" : "The benchmark root does not contain any images/*.png entries.";
        metaDisciplineEl.textContent = "-";
        metaArticleEl.textContent = "-";
        metaFileEl.textContent = "-";
        metaPathEl.textContent = "-";
        openImageLinkEl.href = "#";
        imageUrlCodeEl.textContent = "-";
        subfigureCountInputEl.value = "";
        figureImageEl.removeAttribute("src");
        return;
      }
      viewerTitleEl.textContent = entry.filename;
      viewerSubtitleEl.textContent = `${entry.discipline} / ${entry.article_id}`;
      metaDisciplineEl.textContent = entry.discipline;
      metaArticleEl.textContent = entry.article_id;
      metaFileEl.textContent = entry.filename;
      metaPathEl.textContent = entry.key;
      subfigureCountInputEl.value = entry.subfigure_count == null ? "" : String(entry.subfigure_count);
      loadImage(entry);
      figureImageEl.alt = entry.filename;
      renderList();
    }

    function mergeEntry(updatedEntry) {
      const index = state.entries.findIndex((entry) => entry.key === updatedEntry.key);
      if (index === -1) {
        return;
      }
      state.entries[index] = updatedEntry;
    }

    async function saveCurrentCount(nextActualIndex = null, forcedValue = undefined) {
      const entry = currentEntry();
      if (!entry) {
        return;
      }
      const rawValue = forcedValue === undefined ? subfigureCountInputEl.value.trim() : forcedValue;
      let payloadValue = null;
      if (rawValue !== null && String(rawValue).trim() !== "") {
        payloadValue = Number.parseInt(String(rawValue).trim(), 10);
        if (!Number.isInteger(payloadValue) || payloadValue < 1) {
          setStatus("Subfigure count must be an integer >= 1.", true);
          subfigureCountInputEl.focus();
          return;
        }
      }
      setStatus("Saving...");
      try {
        const response = await fetch(entry.save_url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ subfigure_count: payloadValue }),
        });
        if (!response.ok) {
          const payload = await response.json().catch(() => ({}));
          throw new Error(payload.error || `HTTP ${response.status}`);
        }
        const payload = await response.json();
        mergeEntry(payload.entry);
        updateProgress(payload.stats);
        setStatus("Saved.");
        if (nextActualIndex !== null) {
          state.currentActualIndex = nextActualIndex;
        }
        renderCurrentEntry();
      } catch (error) {
        setStatus(error instanceof Error ? error.message : "Save failed.", true);
      }
    }

    async function saveThenSelect(actualIndex) {
      if (actualIndex === state.currentActualIndex) {
        return;
      }
      if (state.currentActualIndex === -1) {
        state.currentActualIndex = actualIndex;
        renderCurrentEntry();
        return;
      }
      await saveCurrentCount(actualIndex);
    }

    async function moveCurrent(delta, forceSaveOnBoundary = false) {
      if (!state.entries.length || state.currentActualIndex === -1) {
        return;
      }
      const nextIndex = Math.max(0, Math.min(state.entries.length - 1, state.currentActualIndex + delta));
      if (nextIndex === state.currentActualIndex) {
        if (forceSaveOnBoundary) {
          await saveCurrentCount();
        }
        return;
      }
      await saveCurrentCount(nextIndex);
    }

    async function loadEntries() {
      setStatus("Loading...");
      const response = await fetch("./api/entries");
      const payload = await response.json();
      state.entries = Array.isArray(payload.entries) ? payload.entries : [];
      state.annotationsPath = payload.annotations_path || "";
      updateProgress(payload.stats || { total: 0, completed: 0, remaining: 0 });
      const firstPending = state.entries.findIndex((entry) => !entry.is_completed);
      state.currentActualIndex = firstPending >= 0 ? firstPending : (state.entries.length ? 0 : -1);
      renderCurrentEntry();
      setStatus(state.entries.length ? "Ready." : "No images found under this benchmark root.");
    }

    searchInputEl.addEventListener("input", () => {
      renderList();
    });
    prevButtonEl.addEventListener("click", () => moveCurrent(-1));
    nextButtonEl.addEventListener("click", () => moveCurrent(1));
    saveButtonEl.addEventListener("click", () => moveCurrent(1, true));
    clearButtonEl.addEventListener("click", () => {
      subfigureCountInputEl.value = "";
      saveCurrentCount(null, "");
    });
    figureImageEl.addEventListener("load", () => {
      if (state.entries.length) {
        setStatus("Ready.");
      }
    });
    figureImageEl.addEventListener("error", () => {
      setStatus("Image failed to load. Try Open image directly for the current URL.", true);
    });
    subfigureCountInputEl.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        moveCurrent(1, true);
      }
    });
    window.addEventListener("keydown", (event) => {
      if (event.target === subfigureCountInputEl) {
        return;
      }
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        moveCurrent(-1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        moveCurrent(1);
      }
    });

    loadEntries().catch((error) => {
      setStatus(error instanceof Error ? error.message : "Failed to load entries.", true);
    });
  </script>
</body>
</html>
"""
