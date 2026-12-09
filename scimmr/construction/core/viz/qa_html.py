"""将 multihop_qa_output.json 渲染为单页 HTML：左图右题，附标准轨迹、折叠答案与子图网络图。"""

from __future__ import annotations

import base64
import html
import json
import logging
import mimetypes
import re
from pathlib import Path
from typing import Any

from scimmr.construction.core.qa.reference_aliases import (
    build_question_reference_aliases,
    normalize_reference_mentions_in_data,
)
from scimmr.construction.core.viz.edge_gallery import infer_images_dir, relpath_or_abs
from scimmr.construction.core.viz.graph_html import build_vis_payload, ensure_local_vis_asset
from scimmr.construction.core.viz.qa_common import (
    edges_for_vis,
    node_kind_label,
    node_lookup,
    node_text,
    script_json,
)
from scimmr.construction.shared.reference_nodes import (
    reference_citation_label,
    reference_display_text,
    resolve_reference_media_paths,
)

logger = logging.getLogger(__name__)

_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Multihop QA · __TITLE_ESC__</title>
  __VIS_NETWORK_TAG__
  <style>
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; }
    body { font-family: "Segoe UI", system-ui, sans-serif; background: #0f1114; color: #e6e8ec; line-height: 1.55; }
    header { padding: 18px 22px; background: linear-gradient(165deg, #1a1d24 0%, #12141a 100%); border-bottom: 1px solid #2a3040; }
    header h1 { margin: 0 0 8px; font-size: 1.25rem; font-weight: 600; color: #f0f2f6; }
    header .meta { font-size: 13px; color: #8b93a5; max-width: 960px; }
    main { max-width: 1480px; margin: 0 auto; padding: 22px 20px 28px; }
    section { margin-bottom: 28px; }
    section h2 { font-size: 1.05rem; color: #9aa3b5; text-transform: uppercase; letter-spacing: 0.06em; margin: 0 0 12px; border-left: 3px solid #3d8fd6; padding-left: 10px; }
    .top-strip { display: flex; gap: 18px; align-items: stretch; }
    .top-panel { min-width: 0; display: flex; flex-direction: column; }
    .card { background: #181c24; border: 1px solid #2a3140; border-radius: 12px; padding: 16px 18px; }
    .top-panel .card { flex: 1 1 auto; }
    .q { font-size: 1.05rem; color: #eef0f4; white-space: pre-wrap; }
    .a { color: #b8e0b8; white-space: pre-wrap; }
    .muted { color: #7a8499; font-size: 13px; }
    .workspace-shell { display: grid; grid-template-columns: minmax(360px, 0.95fr) minmax(480px, 1.05fr); gap: 22px; align-items: stretch; height: min(62vh, 760px); }
    .viewer-shell { min-height: 0; height: 100%; background: #181c24; border: 1px solid #2a3140; border-radius: 12px; overflow: hidden; display: grid; grid-template-rows: minmax(0, 1fr) auto; }
    .viewer-stage { position: relative; min-height: 0; background: linear-gradient(180deg, #10141b 0%, #0e1218 100%); overflow: hidden; }
    .viewer-counter { position: absolute; top: 14px; right: 14px; z-index: 3; padding: 5px 10px; border-radius: 999px; background: rgba(14, 18, 24, 0.82); color: #c8d3e5; font-size: 12px; border: 1px solid rgba(95, 126, 173, 0.25); }
    .gallery-viewport { position: absolute; inset: 0; overflow: hidden; cursor: grab; }
    .gallery-viewport.dragging { cursor: grabbing; }
    .gallery-scene { position: absolute; left: 50%; top: 50%; transform-origin: center center; pointer-events: none; }
    #ref-stage-link { position: absolute; right: 14px; bottom: 14px; z-index: 3; padding: 6px 10px; border-radius: 999px; background: rgba(14, 18, 24, 0.88); color: #dde6f4; text-decoration: none; font-size: 12px; border: 1px solid rgba(95, 126, 173, 0.35); }
    #ref-stage-link:hover { background: rgba(26, 33, 45, 0.96); }
    #ref-stage-img { position: absolute; inset: 0; display: block; width: 100%; height: 100%; max-width: none; max-height: none; user-select: none; -webkit-user-drag: none; }
    #ref-stage-overlay { position: absolute; inset: 0; width: 100%; height: 100%; display: none; overflow: visible; }
    .bbox-rect { fill: rgba(255, 190, 92, 0.16); stroke: #ffbe5c; stroke-width: 2; vector-effect: non-scaling-stroke; }
    .gallery-btn { appearance: none; border: 0; background: rgba(12, 15, 21, 0.76); color: #e8edf7; width: 40px; height: 40px; border-radius: 999px; cursor: pointer; font-size: 18px; line-height: 1; box-shadow: 0 6px 16px rgba(0,0,0,0.28); }
    .gallery-btn[disabled] { opacity: 0.34; cursor: default; }
    .gallery-btn:hover:not([disabled]) { background: rgba(29, 37, 51, 0.92); }
    .gallery-nav { position: absolute; inset: 0; display: flex; justify-content: space-between; align-items: center; padding: 0 14px; pointer-events: none; }
    .gallery-nav .gallery-btn { pointer-events: auto; }
    .gallery-zoom { position: absolute; left: 14px; bottom: 14px; display: flex; gap: 8px; z-index: 3; }
    .gallery-zoom .gallery-btn { width: 38px; height: 38px; font-size: 16px; }
    .viewer-empty { position: absolute; inset: 0; display: none; align-items: center; justify-content: center; padding: 24px; text-align: center; color: #8b93a5; }
    .viewer-evidence { position: absolute; inset: 0; display: none; overflow-y: auto; padding: 18px; }
    .viewer-evidence::-webkit-scrollbar,
    .trajectory-scroll::-webkit-scrollbar { width: 10px; }
    .viewer-evidence::-webkit-scrollbar-thumb,
    .trajectory-scroll::-webkit-scrollbar-thumb { background: #2c3444; border-radius: 999px; }
    .viewer-evidence::-webkit-scrollbar-track,
    .trajectory-scroll::-webkit-scrollbar-track { background: transparent; }
    .evidence-list { display: grid; gap: 12px; }
    .evidence-card { background: rgba(20, 26, 35, 0.94); border: 1px solid #2d3647; border-radius: 12px; padding: 14px 16px; }
    .evidence-card .kind { display: inline-block; margin-bottom: 8px; font-size: 11px; color: #8cb6ff; text-transform: uppercase; letter-spacing: 0.06em; }
    .evidence-card .label { color: #e8edf7; font-size: 14px; }
    .evidence-card .meta { margin-top: 6px; font-size: 12px; color: #7f8aa0; }
    .search-handle-list { margin-top: 8px; display: grid; gap: 6px; }
    .search-handle { padding: 7px 9px; border-radius: 8px; background: #202738; border: 1px solid #303a4d; color: #cbd6e8; font-size: 12px; }
    .search-handle strong { color: #e7edf7; font-weight: 600; }
    .search-handle .hint { color: #8f9bb1; margin-top: 2px; }
    .viewer-meta { padding: 14px 16px 16px; border-top: 1px solid #262d3a; min-height: 76px; }
    .viewer-meta .desc { font-size: 14px; color: #c7cedc; white-space: pre-wrap; }
    .trajectory-shell { min-height: 0; height: 100%; background: #181c24; border: 1px solid #2a3140; border-radius: 12px; overflow: hidden; display: grid; grid-template-rows: auto minmax(0, 1fr); }
    .trajectory-head { padding: 14px 16px; border-bottom: 1px solid #2a3140; background: #141921; }
    .trajectory-head h2 { margin: 0; border-left: 0; padding-left: 0; font-size: 1rem; color: #dbe2ef; letter-spacing: 0; text-transform: none; }
    .trajectory-scroll { min-height: 0; overflow-y: auto; padding: 16px; display: grid; gap: 12px; scroll-behavior: smooth; }
    .trajectory-step { background: #141922; border: 1px solid #2b3342; border-radius: 12px; padding: 14px 16px; cursor: pointer; transition: border-color 120ms ease, background 120ms ease, transform 120ms ease; }
    .trajectory-step:hover { border-color: #4a6a95; }
    .trajectory-step.active { border-color: #66a7ff; background: #172131; transform: translateY(-1px); box-shadow: 0 6px 18px rgba(0,0,0,0.18); }
    .trajectory-step-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 10px; }
    .trajectory-step-no { font-size: 12px; color: #8cb6ff; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; }
    .trajectory-step-kind { font-size: 11px; color: #96a3b8; text-transform: uppercase; letter-spacing: 0.06em; }
    .trajectory-step-summary { color: #ecf1f9; font-size: 14px; white-space: pre-wrap; }
    .trajectory-step-derived { margin-top: 8px; color: #b8c3d6; font-size: 13px; white-space: pre-wrap; }
    .trajectory-step-meta { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px; }
    .trajectory-chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 8px; border-radius: 999px; background: #202737; color: #93a3bc; font-size: 12px; }
    #net-wrap { border: 1px solid #2a3140; border-radius: 10px; overflow: hidden; background: #12141a; }
    #net { width: 100%; height: min(520px, 70vh); }
    .net-caption { font-size: 12px; color: #6b7280; margin-top: 8px; }
    .legend-row { display: flex; flex-wrap: wrap; gap: 10px 16px; font-size: 12px; color: #8b93a5; margin-top: 6px; }
    .lg { display: inline-flex; align-items: center; gap: 6px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
    .subgraph-section { margin-top: 24px; }
    .vis-tooltip { position: absolute; max-width: min(420px, 48vw); padding: 10px 12px; background: rgba(17, 21, 29, 0.97); border: 1px solid rgba(126, 182, 255, 0.32); border-radius: 10px; color: #dfe7f3; font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; box-shadow: 0 6px 24px rgba(0,0,0,0.38); z-index: 40; pointer-events: none; }
    @media (max-width: 980px) {
      .top-strip { flex-direction: column; }
      .top-panel { width: 100% !important; flex: none !important; }
      .workspace-shell { grid-template-columns: 1fr; }
      .workspace-shell { height: auto; }
      .viewer-shell { min-height: 420px; }
      .trajectory-shell { min-height: 420px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>多跳问答 · 联动轨迹视图</h1>
    <p class="meta">__SUMMARY_ESC__</p>
  </header>
  <main>
    <section class="top-strip">
      <div class="top-panel" id="question-panel">
        <h2>问题</h2>
        <div class="card"><div class="q">__QUESTION_ESC__</div></div>
      </div>
      <div class="top-panel" id="answer-panel">
        <h2>答案</h2>
        <div class="card"><div class="a">__ANSWER_ESC__</div></div>
      </div>
    </section>
    <section class="workspace-shell">
      __STEP_VIEWER_HTML__
      <div class="trajectory-shell">
        <div class="trajectory-head">
          <h2>标准轨迹</h2>
          <div class="muted" style="margin-top:6px">右侧滚动到哪一步，左侧就切到这一步对应的图像证据或上游证据摘要。</div>
        </div>
        <div class="trajectory-scroll" id="trajectory-scroll">__TRAJECTORY_HTML__</div>
      </div>
    </section>
    <section class="subgraph-section">
      <h2>论证子图（可视化）</h2>
      <div id="net-wrap"><div id="net"></div></div>
      <p class="net-caption">可拖拽、滚轮缩放；子图含 <strong>figure_ref / table_ref / established_basis（公认依据）</strong> 与论据、论点；分层布局时所有边按 <code>source → target</code> 自上而下排布。</p>
      <div class="legend-row">__LEGEND_HTML__</div>
    </section>
  </main>
  <script>
    (function() {
      var payload = __VIS_PAYLOAD__;
      var nodes = new vis.DataSet(payload.nodes);
      var edges = new vis.DataSet(payload.edges);
      var container = document.getElementById('net');
      var data = { nodes: nodes, edges: edges };
      var options = {
        nodes: { shape: 'dot', size: 16, font: { color: '#e8e8ec', size: 12 } },
        edges: {
          arrows: { to: { enabled: true, scaleFactor: 0.85 } },
          font: { color: '#9aa4b8', size: 10, strokeWidth: 0 },
          smooth: { type: 'cubicBezier', forceDirection: 'vertical', roundness: 0.06 }
        },
        layout: {
          hierarchical: {
            direction: 'UD',
            sortMethod: 'directed',
            nodeSpacing: 145,
            levelSeparation: 115,
            treeSpacing: 120
          }
        },
        physics: false,
        interaction: { hover: true, navigationButtons: true, keyboard: true, tooltipDelay: 80 }
      };
      var net = new vis.Network(container, data, options);
      net.once('stabilizationIterationsDone', function() {
        try { net.fit({ animation: { duration: 200, easingFunction: 'easeInOutQuad' }, padding: 32 }); } catch (e) {}
      });
      setTimeout(function() {
        try { net.fit({ padding: 32 }); } catch (e) {}
      }, 120);
    })();
    (function() {
      var strip = document.querySelector('.top-strip');
      var questionPanel = document.getElementById('question-panel');
      var answerPanel = document.getElementById('answer-panel');
      if (!strip || !questionPanel || !answerPanel) return;
      var gap = 18;
      var resizeTick = 0;

      function applyWidths(questionWidth, answerWidth) {
        questionPanel.style.flex = '0 0 ' + questionWidth + 'px';
        answerPanel.style.flex = '0 0 ' + answerWidth + 'px';
        questionPanel.style.width = questionWidth + 'px';
        answerPanel.style.width = answerWidth + 'px';
      }

      function resetWidths() {
        questionPanel.style.flex = '';
        answerPanel.style.flex = '';
        questionPanel.style.width = '';
        answerPanel.style.width = '';
      }

      function panelHeightDiff(questionWidth) {
        var totalWidth = strip.clientWidth;
        var available = Math.max(0, totalWidth - gap);
        var answerWidth = available - questionWidth;
        applyWidths(questionWidth, answerWidth);
        return Math.abs(questionPanel.offsetHeight - answerPanel.offsetHeight);
      }

      function syncTopPanels() {
        if (window.innerWidth <= 980) {
          resetWidths();
          return;
        }
        var totalWidth = strip.clientWidth;
        var available = Math.max(0, totalWidth - gap);
        if (!available) return;
        var minWidth = Math.min(420, Math.max(280, Math.floor(available * 0.28)));
        var maxQuestionWidth = available - minWidth;
        if (maxQuestionWidth <= minWidth) {
          resetWidths();
          return;
        }
        var low = minWidth;
        var high = maxQuestionWidth;
        var bestWidth = available / 2;
        var bestDiff = Number.POSITIVE_INFINITY;
        for (var i = 0; i < 14; i += 1) {
          var leftMid = low + (high - low) / 3;
          var rightMid = high - (high - low) / 3;
          var leftDiff = panelHeightDiff(leftMid);
          var rightDiff = panelHeightDiff(rightMid);
          if (leftDiff <= rightDiff) {
            high = rightMid;
            if (leftDiff < bestDiff) {
              bestDiff = leftDiff;
              bestWidth = leftMid;
            }
          } else {
            low = leftMid;
            if (rightDiff < bestDiff) {
              bestDiff = rightDiff;
              bestWidth = rightMid;
            }
          }
        }
        applyWidths(bestWidth, available - bestWidth);
      }

      function scheduleSync() {
        if (resizeTick) window.cancelAnimationFrame(resizeTick);
        resizeTick = window.requestAnimationFrame(syncTopPanels);
      }

      window.addEventListener('resize', scheduleSync);
      if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(scheduleSync).catch(function() {});
      }
      scheduleSync();
    })();
    (function() {
      var steps = __STEP_CONTEXTS__;
      if (!steps || !steps.length) return;
      var trajectoryEl = document.getElementById('trajectory-scroll');
      var cards = Array.prototype.slice.call(document.querySelectorAll('.trajectory-step[data-step-index]'));
      var stageScene = document.getElementById('ref-stage-scene');
      var stageImg = document.getElementById('ref-stage-img');
      var stageOverlay = document.getElementById('ref-stage-overlay');
      var stageLink = document.getElementById('ref-stage-link');
      var viewport = document.getElementById('ref-stage-viewport');
      var viewerEmpty = document.getElementById('viewer-empty');
      var viewerEvidence = document.getElementById('viewer-evidence');
      var viewerEvidenceList = document.getElementById('viewer-evidence-list');
      var counterEl = document.getElementById('viewer-counter');
      var metaDescEl = document.getElementById('viewer-meta-desc');
      var prevBtn = document.getElementById('ref-prev');
      var nextBtn = document.getElementById('ref-next');
      var zoomInBtn = document.getElementById('ref-zoom-in');
      var zoomOutBtn = document.getElementById('ref-zoom-out');
      var resetBtn = document.getElementById('ref-reset');
      var activeStepIndex = 0;
      var activeMediaIndex = 0;
      var scale = 1;
      var fitScale = 1;
      var offsetX = 0;
      var offsetY = 0;
      var dragging = false;
      var dragStartX = 0;
      var dragStartY = 0;
      var dragOriginX = 0;
      var dragOriginY = 0;

      function applyTransform() {
        stageScene.style.transform = 'translate(calc(-50% + ' + offsetX + 'px), calc(-50% + ' + offsetY + 'px)) scale(' + scale + ')';
      }

      function syncSceneSize() {
        var width = stageImg.naturalWidth || 0;
        var height = stageImg.naturalHeight || 0;
        if (!width || !height) return;
        stageScene.style.width = width + 'px';
        stageScene.style.height = height + 'px';
        stageOverlay.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
      }

      function hideOverlay() {
        stageOverlay.innerHTML = '';
        stageOverlay.style.display = 'none';
      }

      function renderOverlay(step) {
        hideOverlay();
        if (!step || stageImg.style.display === 'none') return;
        var overlay = step.overlay || {};
        var region = overlay.region || [];
        if (!overlay.enabled || !Array.isArray(region) || region.length !== 4) return;
        if ((step.media_items || []).length !== 1) return;
        if (!stageImg.naturalWidth || !stageImg.naturalHeight) return;
        syncSceneSize();
        stageOverlay.style.display = 'block';
        var rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        var x = Number(region[0]) * stageImg.naturalWidth;
        var y = Number(region[1]) * stageImg.naturalHeight;
        var width = (Number(region[2]) - Number(region[0])) * stageImg.naturalWidth;
        var height = (Number(region[3]) - Number(region[1])) * stageImg.naturalHeight;
        rect.setAttribute('x', String(x));
        rect.setAttribute('y', String(y));
        rect.setAttribute('width', String(width));
        rect.setAttribute('height', String(height));
        rect.setAttribute('rx', '6');
        rect.setAttribute('ry', '6');
        rect.setAttribute('class', 'bbox-rect');
        stageOverlay.appendChild(rect);
      }

      function updateZoomButtons(hasMedia) {
        if (!hasMedia) {
          zoomInBtn.disabled = true;
          zoomOutBtn.disabled = true;
          resetBtn.disabled = true;
          return;
        }
        zoomInBtn.disabled = false;
        zoomOutBtn.disabled = scale <= fitScale + 0.001;
        resetBtn.disabled = scale <= fitScale + 0.001 && Math.abs(offsetX) < 0.5 && Math.abs(offsetY) < 0.5;
      }

      function measureFitScale() {
        if (!stageImg.naturalWidth || !stageImg.naturalHeight) {
          fitScale = 1;
          return;
        }
        var bounds = viewport.getBoundingClientRect();
        var availableWidth = Math.max(1, bounds.width - 32);
        var availableHeight = Math.max(1, bounds.height - 32);
        fitScale = Math.min(1, availableWidth / stageImg.naturalWidth, availableHeight / stageImg.naturalHeight);
      }

      function resetView() {
        scale = fitScale;
        offsetX = 0;
        offsetY = 0;
        applyTransform();
        updateZoomButtons(true);
      }

      function syncFitScale(keepZoom) {
        var previousFitScale = fitScale;
        measureFitScale();
        if (!keepZoom || scale <= previousFitScale + 0.001) {
          resetView();
          return;
        }
        scale = Math.max(scale, fitScale);
        if (scale <= fitScale + 0.001) {
          offsetX = 0;
          offsetY = 0;
        }
        applyTransform();
        updateZoomButtons(true);
      }

      function zoomBy(multiplier) {
        scale = Math.max(fitScale, Math.min(6, scale * multiplier));
        if (scale <= fitScale + 0.001) {
          offsetX = 0;
          offsetY = 0;
        }
        applyTransform();
        updateZoomButtons(true);
      }

      function renderEvidenceCards(cardsPayload) {
        viewerEvidenceList.innerHTML = '';
        (cardsPayload || []).forEach(function(item) {
          var card = document.createElement('div');
          card.className = 'evidence-card';
          var kind = document.createElement('div');
          kind.className = 'kind';
          kind.textContent = item.kind_label || 'Evidence';
          var label = document.createElement('div');
          label.className = 'label';
          label.textContent = item.label || '';
          var meta = document.createElement('div');
          meta.className = 'meta';
          meta.textContent = item.meta || '';
          card.appendChild(kind);
          card.appendChild(label);
          if (item.meta) card.appendChild(meta);
          viewerEvidenceList.appendChild(card);
        });
      }

      function renderMedia(step) {
        var media = step.media_items || [];
        var hasMedia = media.length > 0;
        var hasEvidence = (step.evidence_cards || []).length > 0;
        var overlay = step.overlay || {};
        stageImg.style.display = hasMedia ? 'block' : 'none';
        stageScene.style.display = hasMedia ? 'block' : 'none';
        viewport.style.display = hasMedia ? 'block' : 'none';
        stageLink.style.display = hasMedia ? 'inline-block' : 'none';
        viewerEvidence.style.display = hasMedia ? 'none' : 'block';
        viewerEmpty.style.display = !hasMedia && !hasEvidence ? 'flex' : 'none';
        if (!hasMedia) {
          fitScale = 1;
          scale = 1;
          offsetX = 0;
          offsetY = 0;
          applyTransform();
          hideOverlay();
          updateZoomButtons(false);
          renderEvidenceCards(step.evidence_cards || []);
          return;
        }
        var item = media[activeMediaIndex] || media[0];
        stageImg.src = item.url;
        stageImg.alt = item.label || '';
        stageLink.href = item.url;
        counterEl.textContent = (activeMediaIndex + 1) + ' / ' + media.length;
        metaDescEl.textContent = [item.description || '', overlay.message || ''].filter(Boolean).join('\\n\\n');
        prevBtn.disabled = media.length <= 1;
        nextBtn.disabled = media.length <= 1;
        fitScale = 1;
        scale = 1;
        offsetX = 0;
        offsetY = 0;
        stageScene.style.width = '';
        stageScene.style.height = '';
        applyTransform();
        hideOverlay();
        updateZoomButtons(true);
        if (stageImg.complete) {
          syncFitScale(false);
          renderOverlay(step);
        }
      }

      function activateStep(stepIndex, options) {
        options = options || {};
        if (stepIndex < 0 || stepIndex >= steps.length) return;
        activeStepIndex = stepIndex;
        activeMediaIndex = 0;
        var step = steps[stepIndex];
        if (!(step.media_items || []).length) {
          counterEl.textContent = step.counter_label || '';
          metaDescEl.textContent = step.description || '';
          prevBtn.disabled = true;
          nextBtn.disabled = true;
        }
        renderMedia(step);
        cards.forEach(function(card, idx) {
          if (idx === stepIndex) card.classList.add('active');
          else card.classList.remove('active');
        });
        if (options.scrollIntoView) {
          var target = cards[stepIndex];
          if (target) target.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        }
      }

      prevBtn.addEventListener('click', function() {
        var media = steps[activeStepIndex].media_items || [];
        if (!media.length) return;
        activeMediaIndex = (activeMediaIndex - 1 + media.length) % media.length;
        renderMedia(steps[activeStepIndex]);
      });
      nextBtn.addEventListener('click', function() {
        var media = steps[activeStepIndex].media_items || [];
        if (!media.length) return;
        activeMediaIndex = (activeMediaIndex + 1) % media.length;
        renderMedia(steps[activeStepIndex]);
      });
      zoomInBtn.addEventListener('click', function() { zoomBy(1.2); });
      zoomOutBtn.addEventListener('click', function() { zoomBy(1 / 1.2); });
      resetBtn.addEventListener('click', function() { resetView(); });
      stageImg.addEventListener('dblclick', function(event) {
        event.preventDefault();
        resetView();
      });
      stageImg.addEventListener('load', function() {
        syncFitScale(false);
        renderOverlay(steps[activeStepIndex]);
      });
      viewport.addEventListener('wheel', function(event) {
        if (stageImg.style.display === 'none') return;
        event.preventDefault();
        zoomBy(event.deltaY < 0 ? 1.12 : 1 / 1.12);
      }, { passive: false });
      viewport.addEventListener('mousedown', function(event) {
        if (stageImg.style.display === 'none' || scale <= fitScale + 0.001) return;
        dragging = true;
        dragStartX = event.clientX;
        dragStartY = event.clientY;
        dragOriginX = offsetX;
        dragOriginY = offsetY;
        viewport.classList.add('dragging');
      });
      window.addEventListener('mousemove', function(event) {
        if (!dragging) return;
        offsetX = dragOriginX + (event.clientX - dragStartX);
        offsetY = dragOriginY + (event.clientY - dragStartY);
        applyTransform();
      });
      window.addEventListener('mouseup', function() {
        dragging = false;
        viewport.classList.remove('dragging');
      });
      window.addEventListener('resize', function() {
        if (stageImg.style.display === 'none') return;
        syncFitScale(true);
      });
      cards.forEach(function(card, idx) {
        card.addEventListener('click', function() {
          activateStep(idx, { scrollIntoView: false });
        });
      });
      activateStep(0, { scrollIntoView: false });
    })();
  </script>
</body>
</html>
"""


def _reference_ids_for_gallery(data: dict[str, Any]) -> list[str]:
    llm_question = data.get("llm_question")
    if isinstance(llm_question, dict):
        ids = llm_question.get("involved_reference_ids")
        if isinstance(ids, list) and ids:
            return [str(x) for x in ids if str(x).strip()]
    ids = data.get("selected_reference_ids")
    if isinstance(ids, list) and ids:
        return [str(x) for x in ids if str(x).strip()]
    return []


def _display_reference_aliases(data: dict[str, Any]) -> list[dict[str, str]]:
    ref_ids = _reference_ids_for_gallery(data)
    if not ref_ids:
        return []
    subgraph = data.get("subgraph") if isinstance(data.get("subgraph"), dict) else {}
    nodes = subgraph.get("nodes") if isinstance(subgraph, dict) else []
    if not isinstance(nodes, list) or not nodes:
        return []
    return build_question_reference_aliases({"nodes": nodes}, ref_ids)


def _gallery_kind_label(kind: str) -> str:
    value = str(kind or "").strip().lower()
    if value == "figure_ref":
        return "Figure"
    if value == "table_ref":
        return "Table"
    return "Reference"


def _compact_media_label(label: str, index: int, total: int) -> str:
    base = str(label or "").strip() or "材料"
    if total <= 1:
        return base
    return f"{base} [{index}]"


def _gallery_items(
    data: dict[str, Any],
    out_dir: Path,
    qa_json_path: Path | None,
    *,
    embed_assets: bool = False,
) -> list[dict[str, str]]:
    ref_ids = _reference_ids_for_gallery(data)
    if not ref_ids:
        return []
    alias_by_reference_id = {
        str(item.get("reference_id") or "").strip(): str(item.get("question_alias_label") or "").strip()
        for item in _display_reference_aliases(data)
        if isinstance(item, dict)
    }
    subgraph = data.get("subgraph") if isinstance(data.get("subgraph"), dict) else {}
    nodes = subgraph.get("nodes") if isinstance(subgraph, dict) else []
    if not isinstance(nodes, list):
        return []
    node_by_id = {
        str(node.get("id")): node
        for node in nodes
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    images_dir = infer_images_dir(data, qa_json_path or out_dir)
    media_base_dir = qa_json_path.parent if qa_json_path is not None else out_dir
    items: list[dict[str, str]] = []
    for ref_id in ref_ids:
        node = node_by_id.get(ref_id)
        if not isinstance(node, dict):
            continue
        kind = str(node.get("type") or "").strip()
        media_paths = resolve_reference_media_paths(node, images_dir=images_dir, base_dir=media_base_dir)
        if not media_paths:
            continue
        label = str(
            alias_by_reference_id.get(ref_id)
            or reference_citation_label(node)
            or reference_display_text(node)
            or ref_id
        ).strip()
        description = str(node.get("caption_text") or node.get("label") or "").strip()
        for idx, image_path in enumerate(media_paths, 1):
            image_url = _data_url_for_file(image_path) if embed_assets and image_path.is_file() else relpath_or_abs(image_path, out_dir)
            item_label = _compact_media_label(label, idx, len(media_paths))
            items.append(
                {
                    "reference_id": ref_id,
                    "kind": kind,
                    "kind_label": _gallery_kind_label(kind),
                    "label": item_label,
                    "description": description,
                    "url": image_url,
                }
            )
    return items


def _data_url_for_file(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _vis_network_tag(out_dir: Path, *, embed_assets: bool) -> str:
    vis_src = ensure_local_vis_asset(out_dir)
    if not embed_assets:
        return f'<script type="text/javascript" src="{html.escape(vis_src)}"></script>'
    vis_path = (out_dir / vis_src).resolve()
    vis_text = vis_path.read_text(encoding="utf-8")
    vis_text = re.sub(r"</script", r"<\\/script", vis_text, flags=re.IGNORECASE)
    return f"<script type=\"text/javascript\">\n{vis_text}\n</script>"


def _render_step_viewer() -> str:
    return (
        '<div class="viewer-shell">'
        '<div class="viewer-stage">'
        '<div class="viewer-counter" id="viewer-counter"></div>'
        '<div class="gallery-viewport" id="ref-stage-viewport">'
        '<div class="gallery-scene" id="ref-stage-scene">'
        '<img id="ref-stage-img" src="" alt=""/>'
        '<svg id="ref-stage-overlay" aria-hidden="true"></svg>'
        '</div></div>'
        '<div class="viewer-empty" id="viewer-empty">当前步骤没有直接图像，也没有可展示的上游证据。</div>'
        '<div class="viewer-evidence" id="viewer-evidence"><div class="evidence-list" id="viewer-evidence-list"></div></div>'
        '<div class="gallery-nav">'
        '<button type="button" class="gallery-btn" id="ref-prev" aria-label="上一张">&#8249;</button>'
        '<button type="button" class="gallery-btn" id="ref-next" aria-label="下一张">&#8250;</button>'
        "</div>"
        '<div class="gallery-zoom">'
        '<button type="button" class="gallery-btn" id="ref-zoom-out" aria-label="缩小">-</button>'
        '<button type="button" class="gallery-btn" id="ref-reset" aria-label="适应全图">适应</button>'
        '<button type="button" class="gallery-btn" id="ref-zoom-in" aria-label="放大">+</button>'
        '</div>'
        '<a id="ref-stage-link" href="" target="_blank" rel="noopener noreferrer">原图</a>'
        "</div>"
        '<div class="viewer-meta"><div class="desc" id="viewer-meta-desc"></div></div>'
        "</div>"
    )


def _legend_html(payload: dict[str, Any]) -> str:
    leg = payload.get("legend") or {}
    nodes = leg.get("nodes") or []
    edges = leg.get("edges") or []
    parts: list[str] = []
    for n in nodes[:10]:
        if not isinstance(n, dict):
            continue
        col = str(n.get("color", "#888"))
        lab = html.escape(str(n.get("label", n.get("type", ""))))
        parts.append(f'<span class="lg"><span class="dot" style="background:{html.escape(col)}"></span>{lab}</span>')
    for e in edges[:6]:
        if not isinstance(e, dict):
            continue
        col = str(e.get("color", "#888"))
        lab = html.escape(str(e.get("label", e.get("type", ""))))
        parts.append(f'<span class="lg"><span class="dot" style="background:{html.escape(col)}"></span>{lab}</span>')
    return " ".join(parts) if parts else '<span class="muted">无图例</span>'


def _planner_dialogue_by_node_id(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    planner = data.get("llm_question_planner")
    if not isinstance(planner, dict):
        return {}
    evidence_dialogues = planner.get("evidence_dialogues")
    if not isinstance(evidence_dialogues, list):
        return {}
    return {
        str(item.get("derived_node_id") or "").strip(): item
        for item in evidence_dialogues
        if isinstance(item, dict) and str(item.get("derived_node_id") or "").strip()
    }


def _gold_trajectory_steps(data: dict[str, Any]) -> list[dict[str, Any]]:
    gold_derivation = data.get("gold_derivation")
    if not isinstance(gold_derivation, dict):
        return []
    preferred_trajectory = gold_derivation.get("preferred_claim_trajectory")
    if isinstance(preferred_trajectory, dict):
        steps = preferred_trajectory.get("steps")
        if isinstance(steps, list):
            valid_steps = [step for step in steps if isinstance(step, dict)]
            if valid_steps:
                return valid_steps
    execution_plan = gold_derivation.get("preferred_claim_execution_plan")
    if not isinstance(execution_plan, dict):
        return []
    steps = execution_plan.get("steps")
    if not isinstance(steps, list):
        return []
    normalized_steps: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        normalized_steps.append(
            {
                "step": step.get("step"),
                "derived_node_id": step.get("derived_node_id"),
                "derived_node_type": step.get("derived_node_type"),
                "derived_statement": step.get("derived_statement"),
                "source_node_ids": list(step.get("source_node_ids") or []),
                "source_reference_ids": list(step.get("source_reference_ids") or []),
                "source_basis_ids": list(step.get("source_basis_ids") or []),
            }
        )
    return normalized_steps


def _fallback_answer_from_gold(data: dict[str, Any], subgraph: dict[str, Any]) -> str:
    gold_steps = _gold_trajectory_steps(data)
    for step in reversed(gold_steps):
        statement = str(step.get("derived_statement") or "").strip()
        if statement:
            return statement
    focal_claim_id = str(data.get("focal_claim_id") or "").strip()
    if focal_claim_id:
        return node_text(focal_claim_id, node_lookup(subgraph))
    return ""


def _standard_answer_for_viz(data: dict[str, Any], subgraph: dict[str, Any]) -> dict[str, Any] | None:
    llm_standard_answer = data.get("llm_standard_answer")
    if isinstance(llm_standard_answer, dict):
        merged = dict(llm_standard_answer)
        answer = str(merged.get("answer") or "").strip()
        hops = merged.get("trajectory_steps")
        if not isinstance(hops, list) or not hops:
            gold_steps = _gold_trajectory_steps(data)
            if gold_steps:
                merged["trajectory_steps"] = gold_steps
        if not answer:
            fallback_answer = _fallback_answer_from_gold(data, subgraph)
            if fallback_answer:
                merged["answer"] = fallback_answer
        if merged.get("answer") or merged.get("trajectory_steps") or merged.get("hops_description"):
            return merged
        return None
    gold_steps = _gold_trajectory_steps(data)
    fallback_answer = _fallback_answer_from_gold(data, subgraph)
    if not gold_steps and not fallback_answer:
        return None
    fallback: dict[str, Any] = {}
    if gold_steps:
        fallback["trajectory_steps"] = gold_steps
    if fallback_answer:
        fallback["answer"] = fallback_answer
    return fallback


def _trajectory_view(
    qa_data: dict[str, Any],
    subgraph: dict[str, Any],
    gallery_items: list[dict[str, str]],
    standard_answer: dict[str, Any] | None,
) -> tuple[str, list[dict[str, Any]]]:
    data = standard_answer if isinstance(standard_answer, dict) and standard_answer else None
    if data is None:
        return '<p class="muted">未运行第二轮标准轨迹生成，或输出中无可展示的轨迹字段。</p>', []
    outline = str(data.get("reasoning_outline") or "").strip()
    hops = data.get("trajectory_steps")
    if not isinstance(hops, list) or not hops:
        hops = data.get("hops_description")
    if not isinstance(hops, list) or not hops:
        return '<p class="muted">未返回 <code>reasoning_outline</code> / <code>trajectory_steps</code>。</p>', []

    node_by_id = node_lookup(subgraph)
    gallery_by_ref: dict[str, list[dict[str, str]]] = {}
    for item in gallery_items:
        ref_id = str(item.get("reference_id") or "").strip()
        if ref_id:
            gallery_by_ref.setdefault(ref_id, []).append(item)
    dialogue_by_node_id = _planner_dialogue_by_node_id(qa_data)

    step_summary_by_derived_id: dict[str, str] = {}
    for hop in hops:
        if not isinstance(hop, dict):
            continue
        derived_id = str(hop.get("derived_node_id") or "").strip()
        if derived_id:
            step_summary_by_derived_id[derived_id] = str(hop.get("summary") or hop.get("derived_statement") or derived_id).strip()

    def append_media_items(
        media_items: list[dict[str, str]],
        seen_media_keys: set[tuple[str, str, str]],
        ref_id: str,
    ) -> None:
        for item in gallery_by_ref.get(ref_id, []):
            key = (
                str(item.get("reference_id") or "").strip(),
                str(item.get("url") or "").strip(),
                str(item.get("label") or "").strip(),
            )
            if key in seen_media_keys:
                continue
            seen_media_keys.add(key)
            media_items.append(item)

    html_parts: list[str] = []
    if outline:
        html_parts.append(
            '<div class="trajectory-step" style="cursor:default">'
            '<div class="trajectory-step-head"><span class="trajectory-step-no">Overview</span>'
            '<span class="trajectory-step-kind">Reasoning Outline</span></div>'
            '<div class="trajectory-step-summary">' + html.escape(outline) + "</div></div>"
        )

    step_contexts: list[dict[str, Any]] = []
    for idx, hop in enumerate(hops):
        if not isinstance(hop, dict):
            continue
        step_no = str(hop.get("step") or idx + 1)
        derived_id = str(hop.get("derived_node_id") or "").strip()
        derived_type = str(hop.get("derived_node_type") or "").strip().lower()
        derived_statement = str(hop.get("derived_statement") or "").strip()
        summary = str(hop.get("summary") or derived_statement or "").strip()
        source_reference_ids = [str(x) for x in hop.get("source_reference_ids") or [] if str(x).strip()]
        source_basis_ids = [str(x) for x in hop.get("source_basis_ids") or [] if str(x).strip()]
        source_node_ids = [str(x) for x in hop.get("source_node_ids") or [] if str(x).strip()]

        media_items: list[dict[str, str]] = []
        seen_media_keys: set[tuple[str, str, str]] = set()
        display_reference_ids: list[str] = []
        for ref_id in source_reference_ids:
            append_media_items(media_items, seen_media_keys, ref_id)
            if ref_id not in display_reference_ids:
                display_reference_ids.append(ref_id)

        evidence_cards: list[dict[str, str]] = []
        seen_evidence_ids: set[str] = set()
        for source_id in source_node_ids:
            source_node = node_by_id.get(source_id) or {}
            source_type = str(source_node.get("type") or "").strip()
            if source_type in {"figure_ref", "table_ref"}:
                append_media_items(media_items, seen_media_keys, source_id)
                if source_id not in display_reference_ids:
                    display_reference_ids.append(source_id)
                continue
            if source_type == "established_basis":
                if source_id in seen_evidence_ids:
                    continue
                evidence_cards.append(
                    {
                        "kind_label": "Basis",
                        "label": node_text(source_id, node_by_id),
                        "meta": source_id,
                    }
                )
                seen_evidence_ids.add(source_id)
                continue
            if source_id in seen_evidence_ids:
                continue
            evidence_cards.append(
                {
                        "kind_label": node_kind_label(source_type or "evidence"),
                        "label": step_summary_by_derived_id.get(source_id) or node_text(source_id, node_by_id),
                    "meta": source_id,
                }
            )
            seen_evidence_ids.add(source_id)
        for basis_id in source_basis_ids:
            if basis_id in seen_evidence_ids:
                continue
            evidence_cards.append(
                {
                    "kind_label": "Basis",
                "label": node_text(basis_id, node_by_id),
                    "meta": basis_id,
                }
            )
            seen_evidence_ids.add(basis_id)

        if media_items:
            counter_label = f"1 / {len(media_items)}"
            description = str(media_items[0].get("description") or "").strip()
        else:
            counter_label = f"{len(evidence_cards)} 条上游证据" if evidence_cards else "无直接图像"
            description = summary or derived_statement

        overlay: dict[str, Any] = {"enabled": False, "region": [], "message": ""}
        if derived_type == "evidence":
            dialogue = dialogue_by_node_id.get(derived_id) or {}
            key_region = dialogue.get("key_region")
            region = [float(coord) for coord in key_region] if isinstance(key_region, list) and len(key_region) == 4 else []
            if region and len(media_items) == 1:
                overlay = {"enabled": True, "region": region, "message": ""}
            elif region and len(media_items) > 1:
                overlay = {
                    "enabled": False,
                    "region": [],
                    "message": "该 evidence step 对应多张图像，当前不叠加框以避免将单个 bbox 误标到错误图片。",
                }

        chips: list[str] = [
            f'<span class="trajectory-chip">推出节点: <code>{html.escape(derived_id or "-")}</code></span>'
        ]
        for ref_id in display_reference_ids:
            chips.append(f'<span class="trajectory-chip">图表: <code>{html.escape(ref_id)}</code></span>')
        for basis_id in source_basis_ids:
            chips.append(f'<span class="trajectory-chip">Basis: <code>{html.escape(basis_id)}</code></span>')

        html_parts.append(
            '<div class="trajectory-step" data-step-index="'
            + str(len(step_contexts))
            + '"><div class="trajectory-step-head"><span class="trajectory-step-no">Step '
            + html.escape(step_no)
            + '</span><span class="trajectory-step-kind">'
            + html.escape(node_kind_label(derived_type))
            + '</span></div><div class="trajectory-step-summary">'
            + html.escape(summary or derived_statement or "（无摘要）")
            + '</div><div class="trajectory-step-derived">'
            + html.escape(derived_statement or "")
            + '</div><div class="trajectory-step-meta">'
            + "".join(chips)
            + "</div></div>"
        )

        step_contexts.append(
            {
                "step": step_no,
                "counter_label": counter_label,
                "description": description,
                "media_items": media_items,
                "evidence_cards": evidence_cards,
                "overlay": overlay,
            }
        )

    if not step_contexts:
        return '<p class="muted">未返回有效的轨迹步骤。</p>', []
    return "\n".join(html_parts), step_contexts


def write_multihop_qa_html(
    qa_input: dict[str, Any] | Path | str,
    out_html: Path | str,
    *,
    max_label: int = 48,
    embed_assets: bool = False,
) -> Path:
    """
    读取 ``multihop_qa_output.json``（或等价 dict），写出单页 HTML。

    展示：顶部问题与答案，中部左侧步骤上下文、右侧标准轨迹，底部为 ``subgraph`` 的 vis-network 图。
    """
    if isinstance(qa_input, (str, Path)):
        p = Path(qa_input).expanduser().resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        qa_json_path: Path | None = p
    else:
        data = qa_input
        qa_json_path = None

    if not isinstance(data, dict):
        raise ValueError("QA 数据必须是 JSON 对象")

    display_aliases = _display_reference_aliases(data)
    display_data = (
        normalize_reference_mentions_in_data(data, display_aliases)
        if display_aliases
        else data
    )

    article_id = html.escape(str(display_data.get("article_id") or ""))
    subgraph = display_data.get("subgraph") or {}
    summary = str(subgraph.get("article_summary") or "").strip()
    summary_esc = html.escape(summary) if summary else "（无摘要）"

    llm_question = display_data.get("llm_question")
    standard_answer = _standard_answer_for_viz(
        display_data,
        subgraph if isinstance(subgraph, dict) else {},
    )
    if isinstance(llm_question, dict):
        question = str(llm_question.get("question") or "").strip()
    else:
        question = ""

    if isinstance(standard_answer, dict):
        answer = str(standard_answer.get("answer") or "").strip()
    else:
        answer = ""

    if not question:
        question = "（尚未生成题目：请运行 `python -m scimmr.construction qa-build ...` 且不要使用 `--no-llm`，或检查 `llm_question.question`）"
    if not answer:
        answer = "（同上，或见下方金标准链路自行归纳。）"

    nodes_raw = list(subgraph.get("nodes") or [])
    edges_raw = edges_for_vis(subgraph)
    payload = build_vis_payload(nodes_raw, edges_raw, max_label=max_label)
    inner = script_json(payload)

    legend_html = _legend_html(payload)

    title_esc = article_id or "QA"
    out_path = Path(out_html).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis_tag = _vis_network_tag(out_path.parent, embed_assets=embed_assets)
    gallery_items = _gallery_items(
        display_data,
        out_path.parent,
        qa_json_path,
        embed_assets=embed_assets,
    )
    trajectory_html, step_contexts = _trajectory_view(
        display_data,
        subgraph if isinstance(subgraph, dict) else {},
        gallery_items,
        standard_answer,
    )
    step_viewer_html = _render_step_viewer()
    step_contexts_json = script_json(step_contexts)
    html_out = (
        _TEMPLATE.replace("__TITLE_ESC__", title_esc)
        .replace("__SUMMARY_ESC__", summary_esc)
        .replace("__QUESTION_ESC__", html.escape(question))
        .replace("__ANSWER_ESC__", html.escape(answer))
        .replace("__STEP_VIEWER_HTML__", step_viewer_html)
        .replace("__TRAJECTORY_HTML__", trajectory_html)
        .replace("__STEP_CONTEXTS__", step_contexts_json)
        .replace("__LEGEND_HTML__", legend_html)
        .replace("__VIS_PAYLOAD__", inner)
        .replace("__VIS_NETWORK_TAG__", vis_tag)
    )

    out_path.write_text(html_out, encoding="utf-8")
    logger.info("wrote multihop QA viz %s", out_path)
    return out_path
