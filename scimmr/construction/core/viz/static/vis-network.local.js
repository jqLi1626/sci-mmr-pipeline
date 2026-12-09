(function (global) {
  "use strict";

  function clone(item) {
    return JSON.parse(JSON.stringify(item));
  }

  function DataSet(items) {
    this._items = [];
    this._index = Object.create(null);
    var rows = Array.isArray(items) ? items : [];
    for (var i = 0; i < rows.length; i++) {
      this.add(rows[i]);
    }
  }

  DataSet.prototype.add = function (item) {
    if (!item || typeof item !== "object") return;
    var row = clone(item);
    var key = row.id;
    if (key === undefined || key === null) {
      key = "__row_" + this._items.length;
      row.id = key;
    }
    this._index[key] = row;
    this._items.push(row);
  };

  DataSet.prototype.getIds = function () {
    return this._items.map(function (item) { return item.id; });
  };

  DataSet.prototype.forEach = function (fn) {
    this._items.forEach(fn);
  };

  DataSet.prototype.get = function (id) {
    if (id === undefined) return this._items.slice();
    return this._index[id];
  };

  DataSet.prototype.toArray = function () {
    return this._items.slice();
  };

  function Network(container, data, options) {
    this.container = container;
    this.options = options || {};
    this.nodes = data && data.nodes instanceof DataSet ? data.nodes : new DataSet((data && data.nodes) || []);
    this.edges = data && data.edges instanceof DataSet ? data.edges : new DataSet((data && data.edges) || []);
    this._onceHandlers = Object.create(null);
    this._positions = Object.create(null);
    this._dirty = false;
    this._svg = null;
    this._viewport = null;
    this._camera = { scale: 1, tx: 0, ty: 0 };
    this._dragPan = null;
    this._buildInitialPositions();
    this._render();
    this._emitLater("stabilizationIterationsDone");
  }

  Network.prototype.once = function (eventName, handler) {
    if (!this._onceHandlers[eventName]) {
      this._onceHandlers[eventName] = [];
    }
    this._onceHandlers[eventName].push(handler);
  };

  Network.prototype.setOptions = function (options) {
    this.options = options || this.options;
  };

  Network.prototype.getPositions = function (ids) {
    var out = Object.create(null);
    var wanted = Array.isArray(ids) ? ids : this.nodes.getIds();
    for (var i = 0; i < wanted.length; i++) {
      var id = wanted[i];
      var pos = this._positions[id];
      if (pos) out[id] = { x: pos.x, y: pos.y };
    }
    return out;
  };

  Network.prototype.moveNode = function (id, x, y) {
    if (!this._positions[id]) return;
    this._positions[id] = { x: Number(x) || 0, y: Number(y) || 0 };
    this._dirty = true;
  };

  Network.prototype.fit = function () {
    if (this._dirty) {
      this._render();
    }
    this._camera = { scale: 1, tx: 0, ty: 0 };
    this._applyViewportTransform();
  };

  Network.prototype._eventPointToSvg = function (event) {
    if (!this._svg || !this._svg.createSVGPoint) return null;
    var point = this._svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    var ctm = this._svg.getScreenCTM();
    if (!ctm || !ctm.inverse) return null;
    return point.matrixTransform(ctm.inverse());
  };

  Network.prototype._applyViewportTransform = function () {
    if (!this._viewport) return;
    var camera = this._camera || { scale: 1, tx: 0, ty: 0 };
    this._viewport.setAttribute(
      "transform",
      "translate(" + camera.tx + " " + camera.ty + ") scale(" + camera.scale + ")"
    );
  };

  Network.prototype._bindInteractions = function () {
    var self = this;
    if (!this._svg) return;

    this._svg.style.cursor = "grab";

    this._svg.addEventListener("wheel", function (event) {
      event.preventDefault();
      var anchor = self._eventPointToSvg(event);
      if (!anchor) return;
      var oldScale = self._camera.scale;
      var factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
      var nextScale = Math.max(0.3, Math.min(4, oldScale * factor));
      if (nextScale === oldScale) return;
      self._camera.tx = anchor.x - ((anchor.x - self._camera.tx) * nextScale) / oldScale;
      self._camera.ty = anchor.y - ((anchor.y - self._camera.ty) * nextScale) / oldScale;
      self._camera.scale = nextScale;
      self._applyViewportTransform();
    }, { passive: false });

    this._svg.addEventListener("mousedown", function (event) {
      if (event.button !== 0) return;
      self._dragPan = { x: event.clientX, y: event.clientY };
      self._svg.style.cursor = "grabbing";
      event.preventDefault();
    });

    window.addEventListener("mousemove", function (event) {
      if (!self._dragPan) return;
      var dx = (event.clientX - self._dragPan.x) / self._camera.scale;
      var dy = (event.clientY - self._dragPan.y) / self._camera.scale;
      self._camera.tx += dx;
      self._camera.ty += dy;
      self._dragPan = { x: event.clientX, y: event.clientY };
      self._applyViewportTransform();
    });

    window.addEventListener("mouseup", function () {
      if (!self._dragPan) return;
      self._dragPan = null;
      if (self._svg) self._svg.style.cursor = "grab";
    });
  };

  Network.prototype._emitLater = function (eventName) {
    var self = this;
    setTimeout(function () {
      var handlers = self._onceHandlers[eventName] || [];
      self._onceHandlers[eventName] = [];
      for (var i = 0; i < handlers.length; i++) {
        try {
          handlers[i]();
        } catch (err) {}
      }
    }, 0);
  };

  Network.prototype._buildInitialPositions = function () {
    var nodes = this.nodes.toArray();
    var grouped = Object.create(null);
    var fallback = [];
    for (var i = 0; i < nodes.length; i++) {
      var node = nodes[i];
      if (Number.isFinite(node.level)) {
        var levelKey = String(node.level);
        if (!grouped[levelKey]) grouped[levelKey] = [];
        grouped[levelKey].push(node);
      } else {
        fallback.push(node);
      }
    }

    var levels = Object.keys(grouped).map(function (value) { return Number(value); });
    levels.sort(function (a, b) { return a - b; });

    var levelGapY = 190;
    var levelGapX = 230;
    for (var li = 0; li < levels.length; li++) {
      var level = levels[li];
      var row = grouped[String(level)] || [];
      var startX = -((row.length - 1) * levelGapX) / 2;
      for (var ri = 0; ri < row.length; ri++) {
        this._positions[row[ri].id] = {
          x: startX + ri * levelGapX,
          y: level * levelGapY
        };
      }
    }

    if (!fallback.length) return;

    var cols = Math.max(1, Math.ceil(Math.sqrt(fallback.length)));
    var cellX = 220;
    var cellY = 180;
    var baseY = levels.length ? (levels[levels.length - 1] + 1) * levelGapY : 0;
    for (var fi = 0; fi < fallback.length; fi++) {
      var rowIdx = Math.floor(fi / cols);
      var colIdx = fi % cols;
      this._positions[fallback[fi].id] = {
        x: (colIdx - (cols - 1) / 2) * cellX,
        y: baseY + rowIdx * cellY
      };
    }
  };

  Network.prototype._render = function () {
    this._dirty = false;
    var svgNs = "http://www.w3.org/2000/svg";
    var nodes = this.nodes.toArray();
    var edges = this.edges.toArray();
    this.container.innerHTML = "";

    var svg = document.createElementNS(svgNs, "svg");
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", "100%");
    svg.style.display = "block";
    svg.style.background = "transparent";

    var defs = document.createElementNS(svgNs, "defs");
    var marker = document.createElementNS(svgNs, "marker");
    marker.setAttribute("id", "arrowhead");
    marker.setAttribute("markerWidth", "10");
    marker.setAttribute("markerHeight", "7");
    marker.setAttribute("refX", "9");
    marker.setAttribute("refY", "3.5");
    marker.setAttribute("orient", "auto");
    var markerPath = document.createElementNS(svgNs, "path");
    markerPath.setAttribute("d", "M0,0 L10,3.5 L0,7 z");
    markerPath.setAttribute("fill", "#a8b3c7");
    marker.appendChild(markerPath);
    defs.appendChild(marker);
    svg.appendChild(defs);

    var minX = Infinity;
    var maxX = -Infinity;
    var minY = Infinity;
    var maxY = -Infinity;
    for (var i = 0; i < nodes.length; i++) {
      var pos = this._positions[nodes[i].id] || { x: 0, y: 0 };
      minX = Math.min(minX, pos.x);
      maxX = Math.max(maxX, pos.x);
      minY = Math.min(minY, pos.y);
      maxY = Math.max(maxY, pos.y);
    }
    if (minX === Infinity) {
      minX = 0;
      maxX = 600;
      minY = 0;
      maxY = 400;
    }
    var pad = 140;
    svg.setAttribute(
      "viewBox",
      [minX - pad, minY - pad, Math.max(600, maxX - minX + pad * 2), Math.max(420, maxY - minY + pad * 2)].join(" ")
    );

    var viewport = document.createElementNS(svgNs, "g");
    var edgeLayer = document.createElementNS(svgNs, "g");
    var nodeLayer = document.createElementNS(svgNs, "g");
    viewport.appendChild(edgeLayer);
    viewport.appendChild(nodeLayer);
    svg.appendChild(viewport);

    for (var ei = 0; ei < edges.length; ei++) {
      var edge = edges[ei];
      var from = this._positions[edge.from];
      var to = this._positions[edge.to];
      if (!from || !to) continue;

      var line = document.createElementNS(svgNs, "line");
      line.setAttribute("x1", from.x);
      line.setAttribute("y1", from.y);
      line.setAttribute("x2", to.x);
      line.setAttribute("y2", to.y);
      line.setAttribute("stroke", (edge.color && edge.color.color) || "#7f8aa3");
      line.setAttribute("stroke-width", String(edge.width || 2));
      line.setAttribute("marker-end", "url(#arrowhead)");
      edgeLayer.appendChild(line);

      if (edge.label) {
        var label = document.createElementNS(svgNs, "text");
        label.textContent = edge.label;
        label.setAttribute("x", String((from.x + to.x) / 2));
        label.setAttribute("y", String((from.y + to.y) / 2 - 8));
        label.setAttribute("text-anchor", "middle");
        label.setAttribute("font-size", "11");
        label.setAttribute("fill", "#aeb8ca");
        edgeLayer.appendChild(label);
      }
    }

    for (var ni = 0; ni < nodes.length; ni++) {
      var node = nodes[ni];
      var nodePos = this._positions[node.id] || { x: 0, y: 0 };
      var group = document.createElementNS(svgNs, "g");

      var circle = document.createElementNS(svgNs, "circle");
      circle.setAttribute("cx", nodePos.x);
      circle.setAttribute("cy", nodePos.y);
      circle.setAttribute("r", String(Math.max(8, (node.size || 16) / 2)));
      circle.setAttribute("fill", node.color || "#4c6ef5");
      circle.setAttribute("stroke", "rgba(255,255,255,0.35)");
      circle.setAttribute("stroke-width", "1.2");
      group.appendChild(circle);

      var text = document.createElementNS(svgNs, "text");
      text.textContent = node.label || node.id || "";
      text.setAttribute("x", String(nodePos.x));
      text.setAttribute("y", String(nodePos.y + 28));
      text.setAttribute("text-anchor", "middle");
      text.setAttribute("font-size", "12");
      text.setAttribute("fill", (node.font && node.font.color) || "#e7ebf3");
      group.appendChild(text);

      if (node.title) {
        var title = document.createElementNS(svgNs, "title");
        title.textContent = node.title;
        group.appendChild(title);
      }
      nodeLayer.appendChild(group);
    }

    this.container.appendChild(svg);
    this._svg = svg;
    this._viewport = viewport;
    this._applyViewportTransform();
    this._bindInteractions();
  };

  global.vis = {
    DataSet: DataSet,
    Network: Network
  };
})(window);
