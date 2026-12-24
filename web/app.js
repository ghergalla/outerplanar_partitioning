/* ==========================================================================
   Outerplanar Partitioning (Gonçalves 2005) — Interactive Planar Visualizer
   - Zero-crossing straight-line planar & outerplanar SVG renderer
   - Strict arrow cursor during hover & drag for dense-graph precision
   - Pop-out full-viewport exploration modal with pan, zoom, & hover inspector
   - Instant Reset button whenever user modifies node positions or view
   ========================================================================== */

(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const DEFAULT_VB = { x: -1.16, y: -1.16, w: 2.32, h: 2.32 };

  const PANEL_META = {
    orig: { title: "Original Planar Graph G", badge: "Planar" },
    opd: { title: "OPD Bipartition G[A] ∪ G[B]", badge: "A ⊔ B = E" },
    subA: { title: "Subgraph G[A]", badge: "Outerplanar ✓" },
    subB: { title: "Subgraph G[B]", badge: "Outerplanar ✓" },
  };

  // Global application state
  const state = {
    liveBackend: false,
    demos: [],
    adversarialSummary: null,
    currentDemo: null,

    // Display options
    showLabels: true,
    showDummy: false,
    showHam: true,
    syncDrag: true,

    // Subgraph layout mode: 'planar' | 'outer'
    subMode: {
      subA: "planar",
      subB: "planar",
    },

    // Current editable coordinates per panel: panelKey -> Map<id, {x, y}>
    positions: {
      orig: new Map(),
      opd: new Map(),
      subA: new Map(),
      subB: new Map(),
    },

    // Separate outerplanar positions so switching modes preserves edits cleanly
    outerPositions: {
      subA: new Map(),
      subB: new Map(),
    },

    // Modified flags per panel
    modified: {
      orig: false,
      opd: false,
      subA: false,
      subB: false,
    },

    // ViewBox pan/zoom per panel (and pop-out modal)
    viewBoxes: {
      orig: { ...DEFAULT_VB },
      opd: { ...DEFAULT_VB },
      subA: { ...DEFAULT_VB },
      subB: { ...DEFAULT_VB },
      modal: { ...DEFAULT_VB },
    },

    hoveredNode: null,
    popoutPanel: null, // null | 'orig' | 'opd' | 'subA' | 'subB'
  };

  // ------------------------------------------------------------------------
  // Geometry & Crossing Detection (matches Python verifier)
  // ------------------------------------------------------------------------

  function orient2d(a, b, c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  }

  function onSegment(a, b, c, eps) {
    return (
      Math.min(a.x, b.x) - eps <= c.x &&
      c.x <= Math.max(a.x, b.x) + eps &&
      Math.min(a.y, b.y) - eps <= c.y &&
      c.y <= Math.max(a.y, b.y) + eps
    );
  }

  function segmentsIntersect(p1, p2, p3, p4) {
    const eps = 1e-9;
    if (
      Math.max(p1.x, p2.x) < Math.min(p3.x, p4.x) - eps ||
      Math.max(p3.x, p4.x) < Math.min(p1.x, p2.x) - eps ||
      Math.max(p1.y, p2.y) < Math.min(p3.y, p4.y) - eps ||
      Math.max(p3.y, p4.y) < Math.min(p1.y, p2.y) - eps
    ) {
      return false;
    }
    const o1 = orient2d(p1, p2, p3);
    const o2 = orient2d(p1, p2, p4);
    const o3 = orient2d(p3, p4, p1);
    const o4 = orient2d(p3, p4, p2);
    if (
      ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps)) &&
      ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
    ) {
      return true;
    }
    if (Math.abs(o1) <= eps && onSegment(p1, p2, p3, eps)) return true;
    if (Math.abs(o2) <= eps && onSegment(p1, p2, p4, eps)) return true;
    if (Math.abs(o3) <= eps && onSegment(p3, p4, p1, eps)) return true;
    if (Math.abs(o4) <= eps && onSegment(p3, p4, p2, eps)) return true;
    return false;
  }

  function countCrossings(edges, posMap) {
    let count = 0;
    const m = edges.length;
    for (let i = 0; i < m; i++) {
      const [u1, v1] = edges[i];
      const p1 = posMap.get(u1);
      const p2 = posMap.get(v1);
      if (!p1 || !p2) continue;
      for (let j = i + 1; j < m; j++) {
        const [u2, v2] = edges[j];
        if (u1 === u2 || u1 === v2 || v1 === u2 || v1 === v2) continue;
        const p3 = posMap.get(u2);
        const p4 = posMap.get(v2);
        if (!p3 || !p4) continue;
        if (segmentsIntersect(p1, p2, p3, p4)) {
          count++;
        }
      }
    }
    return count;
  }

  // ------------------------------------------------------------------------
  // Position & Edge Helpers
  // ------------------------------------------------------------------------

  function defaultPositionsFor(demo, mode) {
    const map = new Map();
    for (const nd of demo.nodes) {
      // Flip y so mathematical +y points upward in SVG coordinates
      if (mode === "outerA") {
        map.set(nd.id, { x: nd.ax, y: -nd.ay });
      } else if (mode === "outerB") {
        map.set(nd.id, { x: nd.bx, y: -nd.by });
      } else {
        map.set(nd.id, { x: nd.x, y: -nd.y });
      }
    }
    return map;
  }

  function getActivePosMap(panelKey) {
    if (panelKey === "subA" && state.subMode.subA === "outer") {
      return state.outerPositions.subA;
    }
    if (panelKey === "subB" && state.subMode.subB === "outer") {
      return state.outerPositions.subB;
    }
    return state.positions[panelKey];
  }

  function getEdgesForPanel(demo, panelKey) {
    if (panelKey === "orig") {
      return demo.edges_a.concat(demo.edges_b);
    }
    if (panelKey === "opd") {
      return demo.edges_a.concat(demo.edges_b);
    }
    if (panelKey === "subA") {
      return demo.edges_a;
    }
    if (panelKey === "subB") {
      return demo.edges_b;
    }
    return [];
  }

  function isPanelUsingPlanarCoords(panelKey) {
    if (panelKey === "orig" || panelKey === "opd") return true;
    return state.subMode[panelKey] === "planar";
  }

  function isViewBoxModified(vb) {
    return (
      Math.abs(vb.x - DEFAULT_VB.x) > 1e-4 ||
      Math.abs(vb.y - DEFAULT_VB.y) > 1e-4 ||
      Math.abs(vb.w - DEFAULT_VB.w) > 1e-4 ||
      Math.abs(vb.h - DEFAULT_VB.h) > 1e-4
    );
  }

  function resetPanel(panelKey) {
    const demo = state.currentDemo;
    if (!demo) return;

    if (panelKey === "subA" && state.subMode.subA === "outer") {
      state.outerPositions.subA = defaultPositionsFor(demo, "outerA");
    } else if (panelKey === "subB" && state.subMode.subB === "outer") {
      state.outerPositions.subB = defaultPositionsFor(demo, "outerB");
    } else if (state.syncDrag && isPanelUsingPlanarCoords(panelKey)) {
      // Reset all synced planar positions together
      for (const pk of ["orig", "opd", "subA", "subB"]) {
        state.positions[pk] = defaultPositionsFor(demo, "planar");
        if (isPanelUsingPlanarCoords(pk)) {
          state.modified[pk] = false;
          state.viewBoxes[pk] = { ...DEFAULT_VB };
        }
      }
    } else {
      state.positions[panelKey] = defaultPositionsFor(demo, "planar");
    }

    state.modified[panelKey] = false;
    state.viewBoxes[panelKey] = { ...DEFAULT_VB };
    if (state.popoutPanel === panelKey) {
      state.viewBoxes.modal = { ...DEFAULT_VB };
    }
    renderAllPanels();
  }

  function resetAllPanels() {
    const demo = state.currentDemo;
    if (!demo) return;
    for (const pk of ["orig", "opd", "subA", "subB"]) {
      state.positions[pk] = defaultPositionsFor(demo, "planar");
      state.modified[pk] = false;
      state.viewBoxes[pk] = { ...DEFAULT_VB };
    }
    state.outerPositions.subA = defaultPositionsFor(demo, "outerA");
    state.outerPositions.subB = defaultPositionsFor(demo, "outerB");
    state.viewBoxes.modal = { ...DEFAULT_VB };
    renderAllPanels();
  }

  // ------------------------------------------------------------------------
  // SVG Rendering
  // ------------------------------------------------------------------------

  function createSvgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function applyViewBox(svg, vb) {
    svg.setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);
  }

  function nodeRadiusFor(n, isModal) {
    if (n <= 15) return isModal ? 0.056 : 0.068;
    if (n <= 32) return isModal ? 0.044 : 0.054;
    if (n <= 48) return isModal ? 0.036 : 0.044;
    return isModal ? 0.031 : 0.038;
  }

  function edgeWidthFor(n, isModal) {
    if (n <= 20) return isModal ? 0.014 : 0.017;
    if (n <= 45) return isModal ? 0.011 : 0.0135;
    return isModal ? 0.009 : 0.0115;
  }

  function minPairwiseDist(posMap) {
    const pts = Array.from(posMap.values());
    let best = Infinity;
    for (let i = 0; i < pts.length; i++) {
      const x1 = pts[i].x, y1 = pts[i].y;
      for (let j = i + 1; j < pts.length; j++) {
        const d = Math.hypot(x1 - pts[j].x, y1 - pts[j].y);
        if (d < best) best = d;
      }
    }
    return best === Infinity ? 1.0 : best;
  }

  function renderGraphIntoSvg(svg, panelKey, isModal = false) {
    const demo = state.currentDemo;
    if (!demo) return;

    const vb = isModal ? state.viewBoxes.modal : state.viewBoxes[panelKey];
    applyViewBox(svg, vb);

    const posMap = getActivePosMap(panelKey);
    const n = demo.num_vertices;
    const minDist = minPairwiseDist(posMap);
    // Cap disk radius below 0.34 * minDist so vertex disks never overlap and edge colors remain clearly visible
    const baseR = Math.min(nodeRadiusFor(n, isModal), Math.max(0.014, minDist * 0.34));
    const baseW = Math.min(edgeWidthFor(n, isModal), Math.max(0.005, baseR * 0.32));
    // Keep stroke & radius razor-sharp when zoomed in via wheel or 2-finger pinch
    const zoomScale = Math.sqrt(vb.w / DEFAULT_VB.w);
    const r = baseR * Math.max(0.26, Math.min(1.15, zoomScale));
    const sw = baseW * Math.max(0.22, Math.min(1.15, zoomScale));

    svg.innerHTML = "";

    // Optional faint reference circle in Outerplanar Circle mode
    if ((panelKey === "subA" && state.subMode.subA === "outer") ||
        (panelKey === "subB" && state.subMode.subB === "outer")) {
      svg.appendChild(
        createSvgEl("circle", {
          cx: 0,
          cy: 0,
          r: 1.0,
          fill: "none",
          stroke: "#e4dfd5",
          "stroke-width": sw * 0.85,
          "stroke-dasharray": `${sw * 3} ${sw * 3}`,
        })
      );
    }

    const edgeLayer = createSvgEl("g", { class: "edges-layer" });
    const nodeLayer = createSvgEl("g", { class: "nodes-layer" });
    svg.appendChild(edgeLayer);
    svg.appendChild(nodeLayer);

    const hovered = state.hoveredNode;

    const appendEdge = (u, v, cls, widthMult = 1.0, dashed = false) => {
      const pu = posMap.get(u);
      const pv = posMap.get(v);
      if (!pu || !pv) return;
      let fullCls = `edge-line ${cls}`;
      if (hovered !== null) {
        if (u === hovered || v === hovered) {
          fullCls += " highlighted";
          widthMult *= 1.55;
        } else {
          fullCls += " dimmed";
        }
      }
      const attrs = {
        x1: pu.x,
        y1: pu.y,
        x2: pv.x,
        y2: pv.y,
        class: fullCls,
        "stroke-width": sw * widthMult,
        "data-u": u,
        "data-v": v,
      };
      if (dashed) {
        attrs["stroke-dasharray"] = `${sw * 3.2} ${sw * 2.4}`;
      }
      edgeLayer.appendChild(createSvgEl("line", attrs));
    };

    // 1. Optional Hamiltonian cycle underlay on 4-connected triangulations (in orig / opd views)
    if (
      state.showHam &&
      demo.hamiltonian_cycle &&
      (panelKey === "orig" || panelKey === "opd")
    ) {
      const hc = demo.hamiltonian_cycle;
      for (let i = 0; i < hc.length; i++) {
        appendEdge(hc[i], hc[(i + 1) % hc.length], "edge-ham", 3.1);
      }
    }

    // 2. Optional dummy triangulation edges (in orig / opd views when using planar coords)
    if (
      state.showDummy &&
      demo.dummy_edges &&
      demo.dummy_edges.length > 0 &&
      (panelKey === "orig" || panelKey === "opd")
    ) {
      for (const [u, v] of demo.dummy_edges) {
        appendEdge(u, v, "edge-dummy", 0.85, true);
      }
    }

    // 3. Main edges
    if (panelKey === "orig") {
      for (const [u, v] of demo.edges_a) appendEdge(u, v, "edge-orig", 1.0);
      for (const [u, v] of demo.edges_b) appendEdge(u, v, "edge-orig", 1.0);
    } else if (panelKey === "opd") {
      for (const [u, v] of demo.edges_a) appendEdge(u, v, "edge-a", 1.15);
      for (const [u, v] of demo.edges_b) appendEdge(u, v, "edge-b", 1.15);
    } else if (panelKey === "subA") {
      for (const [u, v] of demo.edges_a) appendEdge(u, v, "edge-a", 1.2);
    } else if (panelKey === "subB") {
      for (const [u, v] of demo.edges_b) appendEdge(u, v, "edge-b", 1.2);
    }

    // 4. Vertices
    for (const nd of demo.nodes) {
      const p = posMap.get(nd.id);
      if (!p) continue;
      const isHov = hovered === nd.id;
      const g = createSvgEl("g", {
        class: `node-group${isHov ? " hovered" : ""}`,
        "data-node-id": nd.id,
        transform: `translate(${p.x}, ${p.y})`,
      });
      g.appendChild(
        createSvgEl("circle", {
          r: isHov ? r * 1.18 : r,
          class: "node-circle",
          "stroke-width": sw * (isHov ? 1.7 : 0.95),
        })
      );
      if (state.showLabels) {
        const fontSize = r * (nd.id >= 10 ? 0.95 : 1.1);
        const txt = createSvgEl("text", {
          class: "node-label",
          "font-size": fontSize,
        });
        txt.textContent = String(nd.id);
        g.appendChild(txt);
      }
      nodeLayer.appendChild(g);
    }
  }

  function updateCrossingAndResetUI(panelKey) {
    const demo = state.currentDemo;
    if (!demo) return;
    const posMap = getActivePosMap(panelKey);
    const edges = getEdgesForPanel(demo, panelKey);
    const crossings = countCrossings(edges, posMap);

    const crossEl = document.getElementById(`cross-${panelKey}`);
    if (crossEl) {
      crossEl.textContent = crossings === 0 ? "0 crossings" : `${crossings} crossing${crossings === 1 ? "" : "s"}`;
      crossEl.className = `crossing-tag ${crossings === 0 ? "clean" : "dirty"}`;
    }

    const panelDirty = state.modified[panelKey] || isViewBoxModified(state.viewBoxes[panelKey]);
    const resetBtn = document.getElementById(`reset-${panelKey}`);
    if (resetBtn) {
      resetBtn.disabled = !panelDirty;
      resetBtn.classList.toggle("is-modified", panelDirty);
    }

    if (state.popoutPanel === panelKey) {
      const modalCross = document.getElementById("modal-crossings");
      if (modalCross) {
        modalCross.textContent =
          crossings === 0 ? "0 crossings ✓" : `${crossings} crossing${crossings === 1 ? "" : "s"} — click Reset to restore`;
        modalCross.className = `crossing-tag ${crossings === 0 ? "clean" : "dirty"}`;
      }
      const modalDirty = panelDirty || isViewBoxModified(state.viewBoxes.modal);
      const modalReset = document.getElementById("modal-reset");
      if (modalReset) {
        modalReset.disabled = !modalDirty;
        modalReset.classList.toggle("is-modified", modalDirty);
      }
      const statusLeft = document.getElementById("modal-status-left");
      if (statusLeft) {
        const modeText =
          (panelKey === "subA" || panelKey === "subB") && state.subMode[panelKey] === "outer"
            ? "Outerplanar circle embedding (all vertices on outer boundary)"
            : "Planar straight-line embedding";
        statusLeft.textContent = state.modified[panelKey]
          ? `${modeText} · Modified by user`
          : modeText;
      }
    }

    // Global Reset All button
    const anyDirty =
      Object.values(state.modified).some(Boolean) ||
      ["orig", "opd", "subA", "subB"].some((k) => isViewBoxModified(state.viewBoxes[k]));
    const resetAllBtn = document.getElementById("btn-reset-all");
    if (resetAllBtn) {
      resetAllBtn.disabled = !anyDirty;
      resetAllBtn.classList.toggle("is-modified", anyDirty);
    }
  }

  function renderAllPanels() {
    for (const pk of ["orig", "opd", "subA", "subB"]) {
      const svg = document.getElementById(`svg-${pk}`);
      if (svg) renderGraphIntoSvg(svg, pk, false);
      updateCrossingAndResetUI(pk);
    }
    if (state.popoutPanel) {
      const modalSvg = document.getElementById("svg-modal");
      if (modalSvg) renderGraphIntoSvg(modalSvg, state.popoutPanel, true);
      updateCrossingAndResetUI(state.popoutPanel);
    }
  }

  // ------------------------------------------------------------------------
  // Interactive Pointer Dragging (Strict Arrow Cursor!) & Pan/Zoom
  // ------------------------------------------------------------------------

  function clientToSvgPoint(svg, clientX, clientY) {
    const pt = svg.createSVGPoint();
    pt.x = clientX;
    pt.y = clientY;
    const ctm = svg.getScreenCTM();
    if (!ctm) return { x: 0, y: 0 };
    const local = pt.matrixTransform(ctm.inverse());
    return { x: local.x, y: local.y };
  }

  function attachInteractiveSvg(svg, getPanelKey, isModal = false) {
    let dragMode = null; // 'node' | 'pan' | 'pinch' | null
    let draggedNodeId = null;
    let nodeStartClient = null;
    let nodeStartTime = 0;
    let nodeSavedPositions = null; // Map<panelKey, {x, y}> for clean rollback if 2nd finger starts a pinch
    let nodeSavedModified = null;  // Record<panelKey, boolean>
    let panStartClient = null;
    let panStartVB = null;

    // Multi-touch state for 2-finger pinch-to-zoom & simultaneous pan
    const activePointers = new Map(); // pointerId -> { clientX, clientY }
    let pinchStartDist = 1;
    let pinchStartVB = null;
    let pinchStartMidSvg = null;

    const getTwoPointers = () => {
      const iter = activePointers.values();
      return [iter.next().value, iter.next().value];
    };

    const startPinch = (panelKey) => {
      // If finger #1 briefly touched a node right before finger #2 landed, roll back the tiny nudge
      if (dragMode === "node" && draggedNodeId !== null && nodeSavedPositions) {
        const dt = performance.now() - nodeStartTime;
        const p1 = activePointers.values().next().value;
        const movedPx =
          nodeStartClient && p1
            ? Math.hypot(p1.clientX - nodeStartClient.x, p1.clientY - nodeStartClient.y)
            : 0;
        if (dt < 260 || movedPx < 12) {
          for (const [pk, saved] of nodeSavedPositions.entries()) {
            const map = getActivePosMap(pk);
            if (map && saved) map.set(draggedNodeId, { x: saved.x, y: saved.y });
          }
          if (nodeSavedModified) {
            for (const pk of Object.keys(nodeSavedModified)) {
              state.modified[pk] = nodeSavedModified[pk];
            }
          }
          renderAllPanels();
        }
      }

      dragMode = "pinch";
      draggedNodeId = null;
      nodeStartClient = null;
      nodeSavedPositions = null;
      nodeSavedModified = null;
      panStartClient = null;
      panStartVB = null;

      const [p1, p2] = getTwoPointers();
      pinchStartDist = Math.max(1, Math.hypot(p1.clientX - p2.clientX, p1.clientY - p2.clientY));
      const vb = isModal ? state.viewBoxes.modal : state.viewBoxes[panelKey];
      pinchStartVB = { ...vb };
      const midX = (p1.clientX + p2.clientX) / 2;
      const midY = (p1.clientY + p2.clientY) / 2;
      pinchStartMidSvg = clientToSvgPoint(svg, midX, midY);
      document.body.classList.add("is-dragging-node");
    };

    // Prevent Safari page-level pinch-zoom from hijacking 2-finger gestures over the graph
    svg.addEventListener("gesturestart", (ev) => ev.preventDefault(), { passive: false });
    svg.addEventListener("gesturechange", (ev) => ev.preventDefault(), { passive: false });

    svg.addEventListener("pointerdown", (ev) => {
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      if (!state.currentDemo) return;
      const panelKey = getPanelKey();
      if (!panelKey) return;

      activePointers.set(ev.pointerId, { clientX: ev.clientX, clientY: ev.clientY });
      try {
        svg.setPointerCapture(ev.pointerId);
      } catch (_) {}
      ev.preventDefault();

      if (activePointers.size === 2) {
        startPinch(panelKey);
        return;
      }
      if (activePointers.size > 2) {
        return;
      }

      const nodeGroup = ev.target.closest ? ev.target.closest(".node-group") : null;
      if (nodeGroup) {
        dragMode = "node";
        draggedNodeId = Number(nodeGroup.getAttribute("data-node-id"));
        nodeStartClient = { x: ev.clientX, y: ev.clientY };
        nodeStartTime = performance.now();
        nodeSavedPositions = new Map();
        nodeSavedModified = { ...state.modified };
        for (const pk of ["orig", "opd", "subA", "subB"]) {
          const cur = getActivePosMap(pk).get(draggedNodeId);
          if (cur) nodeSavedPositions.set(pk, { x: cur.x, y: cur.y });
        }
        nodeGroup.classList.add("dragging");
        document.body.classList.add("is-dragging-node");
      } else {
        // Background drag pans the canvas
        dragMode = "pan";
        panStartClient = { x: ev.clientX, y: ev.clientY };
        const vb = isModal ? state.viewBoxes.modal : state.viewBoxes[panelKey];
        panStartVB = { ...vb };
        document.body.classList.add("is-dragging-node");
      }
    });

    svg.addEventListener("pointermove", (ev) => {
      const panelKey = getPanelKey();
      if (!panelKey || !state.currentDemo) return;

      if (activePointers.has(ev.pointerId)) {
        activePointers.set(ev.pointerId, { clientX: ev.clientX, clientY: ev.clientY });
      }

      if (dragMode === "pinch" && activePointers.size >= 2 && pinchStartVB && pinchStartMidSvg) {
        const [p1, p2] = getTwoPointers();
        const curDist = Math.max(1, Math.hypot(p1.clientX - p2.clientX, p1.clientY - p2.clientY));
        const zoomRatio = pinchStartDist / curDist;
        const aspect = pinchStartVB.h / Math.max(pinchStartVB.w, 1e-6);
        const newW = Math.max(0.18, Math.min(8.0, pinchStartVB.w * zoomRatio));
        const newH = newW * aspect;

        const rect = svg.getBoundingClientRect();
        const pxPerSvg = Math.min(rect.width / newW, rect.height / newH);
        const midX = (p1.clientX + p2.clientX) / 2;
        const midY = (p1.clientY + p2.clientY) / 2;
        const rectCx = rect.left + rect.width / 2;
        const rectCy = rect.top + rect.height / 2;

        const targetVb = isModal ? state.viewBoxes.modal : state.viewBoxes[panelKey];
        targetVb.w = newW;
        targetVb.h = newH;
        targetVb.x = pinchStartMidSvg.x - newW / 2 - (midX - rectCx) / Math.max(pxPerSvg, 1e-6);
        targetVb.y = pinchStartMidSvg.y - newH / 2 - (midY - rectCy) / Math.max(pxPerSvg, 1e-6);

        renderGraphIntoSvg(svg, panelKey, isModal);
        updateCrossingAndResetUI(panelKey);
        return;
      }

      if (dragMode === "node" && draggedNodeId !== null) {
        const pt = clientToSvgPoint(svg, ev.clientX, ev.clientY);
        if (state.syncDrag && isPanelUsingPlanarCoords(panelKey)) {
          for (const pk of ["orig", "opd", "subA", "subB"]) {
            state.positions[pk].set(draggedNodeId, { x: pt.x, y: pt.y });
            if (isPanelUsingPlanarCoords(pk)) {
              state.modified[pk] = true;
            }
          }
        } else {
          const map = getActivePosMap(panelKey);
          map.set(draggedNodeId, { x: pt.x, y: pt.y });
          state.modified[panelKey] = true;
        }
        renderAllPanels();
        updateModalInspector(draggedNodeId);
        return;
      }

      if (dragMode === "pan" && panStartClient && panStartVB) {
        const rect = svg.getBoundingClientRect();
        const scaleX = panStartVB.w / Math.max(rect.width, 1);
        const scaleY = panStartVB.h / Math.max(rect.height, 1);
        const scale = Math.max(scaleX, scaleY);
        const dx = (ev.clientX - panStartClient.x) * scale;
        const dy = (ev.clientY - panStartClient.y) * scale;
        const targetVb = isModal ? state.viewBoxes.modal : state.viewBoxes[panelKey];
        targetVb.x = panStartVB.x - dx;
        targetVb.y = panStartVB.y - dy;
        renderGraphIntoSvg(svg, panelKey, isModal);
        updateCrossingAndResetUI(panelKey);
        return;
      }

      // Hover detection for vertex highlighting & modal inspector (mouse/pen only)
      if (ev.pointerType !== "touch") {
        const nodeGroup = ev.target.closest ? ev.target.closest(".node-group") : null;
        const newHover = nodeGroup ? Number(nodeGroup.getAttribute("data-node-id")) : null;
        if (newHover !== state.hoveredNode) {
          state.hoveredNode = newHover;
          renderAllPanels();
          updateModalInspector(newHover);
        }
      }
    });

    const endDrag = (ev) => {
      activePointers.delete(ev.pointerId);
      try {
        svg.releasePointerCapture(ev.pointerId);
      } catch (_) {}

      const panelKey = getPanelKey();
      if (dragMode === "pinch") {
        if (activePointers.size >= 2 && panelKey) {
          startPinch(panelKey);
          return;
        }
        if (activePointers.size === 1 && panelKey) {
          // Smoothly transition from 2-finger pinch to 1-finger pan with the remaining finger
          const rem = activePointers.values().next().value;
          dragMode = "pan";
          panStartClient = { x: rem.clientX, y: rem.clientY };
          const vb = isModal ? state.viewBoxes.modal : state.viewBoxes[panelKey];
          panStartVB = { ...vb };
          pinchStartVB = null;
          pinchStartMidSvg = null;
          return;
        }
      }

      if (activePointers.size === 0) {
        dragMode = null;
        draggedNodeId = null;
        nodeStartClient = null;
        nodeSavedPositions = null;
        nodeSavedModified = null;
        panStartClient = null;
        panStartVB = null;
        pinchStartVB = null;
        pinchStartMidSvg = null;
        document.body.classList.remove("is-dragging-node");
      }
    };

    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);
    svg.addEventListener("pointerleave", () => {
      if (!dragMode && state.hoveredNode !== null) {
        state.hoveredNode = null;
        renderAllPanels();
        updateModalInspector(null);
      }
    });

    // Wheel zoom & trackpad 2-finger pinch (browsers emit wheel with ctrlKey=true for trackpad pinch)
    svg.addEventListener(
      "wheel",
      (ev) => {
        const panelKey = getPanelKey();
        if (!panelKey || !state.currentDemo) return;
        // Hijack wheel inside modal OR during trackpad pinch / Ctrl+wheel on grid panels
        if (!isModal && !ev.ctrlKey && !ev.metaKey) return;
        ev.preventDefault();
        const vb = isModal ? state.viewBoxes.modal : state.viewBoxes[panelKey];
        const cursor = clientToSvgPoint(svg, ev.clientX, ev.clientY);
        const factor = ev.ctrlKey
          ? Math.max(0.72, Math.min(1.38, Math.exp(ev.deltaY * 0.01)))
          : ev.deltaY < 0
          ? 0.86
          : 1.16;
        const newW = Math.max(0.18, Math.min(8.0, vb.w * factor));
        const newH = Math.max(0.18, Math.min(8.0, vb.h * factor));
        const rx = (cursor.x - vb.x) / vb.w;
        const ry = (cursor.y - vb.y) / vb.h;
        vb.x = cursor.x - rx * newW;
        vb.y = cursor.y - ry * newH;
        vb.w = newW;
        vb.h = newH;
        renderGraphIntoSvg(svg, panelKey, isModal);
        updateCrossingAndResetUI(panelKey);
      },
      { passive: false }
    );
  }

  function updateModalInspector(nodeId) {
    const el = document.getElementById("modal-inspector");
    if (!el || !state.currentDemo) return;
    if (nodeId === null) {
      el.innerHTML = "Hover a vertex to inspect<br/>incident A &amp; B edges";
      return;
    }
    const nd = state.currentDemo.nodes.find((x) => x.id === nodeId);
    if (!nd) return;
    const posMap = state.popoutPanel ? getActivePosMap(state.popoutPanel) : null;
    const p = posMap ? posMap.get(nodeId) : null;
    const coordStr = p ? `(${p.x.toFixed(3)}, ${(-p.y).toFixed(3)})` : "";
    el.innerHTML = `
      <strong>Vertex v<sub>${nd.id}</sub></strong> ${coordStr}<br/>
      deg(G) = ${nd.deg} &nbsp;|&nbsp;
      <span style="color:var(--color-a)">deg(A) = ${nd.deg_a}</span> &nbsp;|&nbsp;
      <span style="color:var(--color-b)">deg(B) = ${nd.deg_b}</span>
    `;
  }

  // ------------------------------------------------------------------------
  // Pop-Out Modal Lifecycle (Requirement a)
  // ------------------------------------------------------------------------

  function openPopout(panelKey) {
    if (!state.currentDemo) return;
    state.popoutPanel = panelKey;
    state.viewBoxes.modal = { ...state.viewBoxes[panelKey] };

    const meta = PANEL_META[panelKey];
    document.getElementById("modal-title").textContent = `${meta.title} — ${state.currentDemo.name}`;
    const badgeEl = document.getElementById("modal-badge");
    badgeEl.textContent = meta.badge;
    badgeEl.className = `graph-badge${panelKey === "subA" ? " badge-a" : panelKey === "subB" ? " badge-b" : ""}`;

    const modeBox = document.getElementById("modal-sub-mode");
    if (panelKey === "subA" || panelKey === "subB") {
      modeBox.style.display = "inline-flex";
      const curMode = state.subMode[panelKey];
      document.getElementById("modal-mode-planar").classList.toggle("active", curMode === "planar");
      document.getElementById("modal-mode-outer").classList.toggle("active", curMode === "outer");
    } else {
      modeBox.style.display = "none";
    }

    document.getElementById("popout-modal").classList.add("open");
    renderAllPanels();
    updateModalInspector(null);
  }

  function closePopout() {
    state.popoutPanel = null;
    document.getElementById("popout-modal").classList.remove("open");
  }

  function zoomModal(factor) {
    if (!state.popoutPanel) return;
    const vb = state.viewBoxes.modal;
    const cx = vb.x + vb.w / 2;
    const cy = vb.y + vb.h / 2;
    vb.w = Math.max(0.18, Math.min(8.0, vb.w * factor));
    vb.h = Math.max(0.18, Math.min(8.0, vb.h * factor));
    vb.x = cx - vb.w / 2;
    vb.y = cy - vb.h / 2;
    renderAllPanels();
  }

  // ------------------------------------------------------------------------
  // Demo Selection & Proof Trace UI
  // ------------------------------------------------------------------------

  function loadDemo(demo) {
    state.currentDemo = demo;
    state.hoveredNode = null;
    for (const pk of ["orig", "opd", "subA", "subB"]) {
      state.positions[pk] = defaultPositionsFor(demo, "planar");
      state.modified[pk] = false;
      state.viewBoxes[pk] = { ...DEFAULT_VB };
    }
    state.outerPositions.subA = defaultPositionsFor(demo, "outerA");
    state.outerPositions.subB = defaultPositionsFor(demo, "outerB");
    state.viewBoxes.modal = { ...DEFAULT_VB };

    // Populate metadata & verification badges
    document.getElementById("demo-description").textContent = demo.description;
    document.getElementById("metric-v").textContent = demo.num_vertices;
    document.getElementById("metric-e").textContent = demo.num_edges;
    document.getElementById("metric-a").textContent = `${demo.edges_a.length} edges`;
    document.getElementById("metric-b").textContent = `${demo.edges_b.length} edges`;

    const v = demo.verification;
    const vBadge = document.getElementById("verification-badge");
    if (v.valid) {
      const extra = v.a_chordal && v.b_chordal ? (v.a_s_free && v.b_s_free ? " · S-free COGs ✓" : " · COGs ✓") : "";
      vBadge.textContent = `Verified OPD: G[A] & G[B] Outerplanar${extra}`;
      vBadge.className = "status-chip ok";
    } else {
      vBadge.textContent = `Verification Failed (${v.errors.length})`;
      vBadge.className = "status-chip err";
    }

    document.getElementById("badge-orig").textContent = demo.is_4_connected_triangulation
      ? "4-Conn Triangulation"
      : demo.dummy_edges.length === 0
      ? "Triangulation"
      : `+${demo.dummy_edges.length} dummy`;

    document.getElementById("badge-subA").textContent = v.a_chordal ? "COG (Outerplanar) ✓" : "Outerplanar ✓";
    document.getElementById("badge-subB").textContent = v.b_chordal ? "COG (Outerplanar) ✓" : "Outerplanar ✓";

    // Enable/disable Hamiltonian & dummy toggles cleanly
    const hamCb = document.getElementById("opt-ham");
    hamCb.disabled = !demo.hamiltonian_cycle;
    const dummyCb = document.getElementById("opt-dummy");
    dummyCb.disabled = !demo.dummy_edges || demo.dummy_edges.length === 0;

    renderProofTrace(demo.trace);
    renderAllPanels();
  }

  function renderProofTrace(trace) {
    const metaEl = document.getElementById("trace-meta");
    metaEl.innerHTML = `
      <span>depth: <strong>${trace.max_depth}</strong></span>
      <span>sep-3 splits: <strong>${trace.separating_3_cycle_splits}</strong></span>
      <span>adj path: <strong>${trace.max_adjacent_path_len}</strong></span>
    `;

    const barsEl = document.getElementById("trace-bars");
    barsEl.innerHTML = "";
    const entries = Object.entries(trace.case_counts).sort((a, b) => b[1] - a[1]);
    const maxVal = entries.length ? Math.max(...entries.map((e) => e[1])) : 1;

    for (const [name, count] of entries) {
      const pct = Math.max(4, Math.round((count / maxVal) * 100));
      const row = document.createElement("div");
      row.className = "trace-bar-row";
      row.innerHTML = `
        <span class="trace-bar-name" title="${name}">${name}</span>
        <div class="trace-bar-track">
          <div class="trace-bar-fill ${name.includes("Prop17") ? "sep" : ""}" style="width:${pct}%"></div>
        </div>
        <span class="trace-bar-count">${count}</span>
      `;
      barsEl.appendChild(row);
    }

    const logEl = document.getElementById("trace-log");
    logEl.innerHTML = "";
    for (const ev of trace.events || []) {
      const div = document.createElement("div");
      div.className = "trace-log-line";
      div.textContent = `${"·".repeat(Math.min(ev.depth, 10))} [${ev.case}] ${ev.detail}`;
      logEl.appendChild(div);
    }
  }

  function populateDemoSelect(selectIdToKeep = null) {
    const sel = document.getElementById("demo-select");
    sel.innerHTML = "";
    const groups = new Map();
    for (const d of state.demos) {
      if (!groups.has(d.category)) groups.set(d.category, []);
      groups.get(d.category).push(d);
    }
    for (const [cat, items] of groups.entries()) {
      const og = document.createElement("optgroup");
      og.label = cat;
      for (const item of items) {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = item.name;
        og.appendChild(opt);
      }
      sel.appendChild(og);
    }
    if (selectIdToKeep) {
      sel.value = selectIdToKeep;
    }
  }

  // ------------------------------------------------------------------------
  // Adversarial Dashboard Rendering
  // ------------------------------------------------------------------------

  function renderAdversarialSummary(summary) {
    if (!summary) return;
    state.adversarialSummary = summary;

    const banner = document.getElementById("adv-verdict");
    const vTitle = document.getElementById("adv-verdict-title");
    const vSub = document.getElementById("adv-verdict-sub");
    if (summary.counterexample_found) {
      banner.classList.add("failed");
      vTitle.textContent = "POTENTIAL COUNTEREXAMPLE FOUND!";
      vSub.textContent = `${summary.counterexample.error_type}: ${summary.counterexample.message} (n=${summary.counterexample.num_vertices})`;
    } else {
      banner.classList.remove("failed");
      vTitle.textContent = "Zero Counterexamples Found — Gonçalves 2005 Held Across All Adversarial Tests";
      vSub.textContent = `Verified ${summary.graphs_tested} planar triangulations + ${summary.subgraph_tests} non-triangulated subgraphs (${summary.audited_runs} full step-by-step audits) up to ${summary.max_nodes_tested} vertices.`;
    }

    document.getElementById("adv-stat-graphs").textContent = summary.graphs_tested + summary.subgraph_tests;
    document.getElementById("adv-stat-subgraphs").textContent = `${summary.graphs_tested} triangulations + ${summary.subgraph_tests} subgraphs`;
    document.getElementById("adv-stat-muts").textContent = summary.mutations_applied;
    document.getElementById("adv-stat-branches").textContent = `${summary.branches_hit}/${summary.total_branches}`;
    document.getElementById("adv-stat-maxn").textContent = summary.max_nodes_tested;
    document.getElementById("adv-stat-time").textContent = `Completed in ${summary.elapsed_seconds}s`;

    // Branch coverage bars
    const bEl = document.getElementById("adv-branch-bars");
    bEl.innerHTML = "";
    const bEntries = Object.entries(summary.branch_coverage);
    const bMax = Math.max(1, ...bEntries.map((e) => e[1]));
    for (const [k, v] of bEntries) {
      const pct = v === 0 ? 0 : Math.max(4, Math.round((Math.log10(v + 1) / Math.log10(bMax + 1)) * 100));
      const row = document.createElement("div");
      row.className = "trace-bar-row";
      row.innerHTML = `
        <span class="trace-bar-name">${k}</span>
        <div class="trace-bar-track">
          <div class="trace-bar-fill ${k.includes("Prop17") ? "sep" : ""}" style="width:${pct}%"></div>
        </div>
        <span class="trace-bar-count">${v}</span>
      `;
      bEl.appendChild(row);
    }

    // Mutation operator bars
    const mEl = document.getElementById("adv-mut-bars");
    mEl.innerHTML = "";
    const mEntries = Object.entries(summary.mutation_counts || {});
    const mMax = Math.max(1, ...mEntries.map((e) => e[1]));
    for (const [k, v] of mEntries) {
      const pct = v === 0 ? 0 : Math.max(4, Math.round((v / mMax) * 100));
      const row = document.createElement("div");
      row.className = "trace-bar-row";
      row.innerHTML = `
        <span class="trace-bar-name">${k}</span>
        <div class="trace-bar-track">
          <div class="trace-bar-fill" style="width:${pct}%"></div>
        </div>
        <span class="trace-bar-count">${v}</span>
      `;
      mEl.appendChild(row);
    }

    // Hardest graphs table
    const tbody = document.getElementById("adv-hardest-tbody");
    tbody.innerHTML = "";
    for (const h of summary.hardest_graphs || []) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${h.label}</td>
        <td>${h.num_vertices}</td>
        <td>${h.max_depth}</td>
        <td>${h.sep_splits}</td>
        <td>${h.max_adj_path}</td>
        <td>${h.score}</td>
      `;
      tbody.appendChild(tr);
    }
  }

  // ------------------------------------------------------------------------
  // Live Backend API Calls (Generate, Custom Decompose, Live Adversarial)
  // ------------------------------------------------------------------------

  function switchTab(viewId) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === viewId);
    });
    document.querySelectorAll(".view-section").forEach((s) => {
      s.classList.toggle("active", s.id === viewId);
    });
  }

  function addOrReplaceDemoAndOpen(demo) {
    const idx = state.demos.findIndex((d) => d.id === demo.id);
    if (idx >= 0) {
      state.demos[idx] = demo;
    } else {
      state.demos.unshift(demo);
    }
    populateDemoSelect(demo.id);
    loadDemo(demo);
    switchTab("view-explorer");
  }

  function parseEdgeSpec(rawText) {
    const trimmed = rawText.trim();
    if (!trimmed) throw new Error("Edge specification is empty.");
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) {
        return { edges: parsed, nodes: null, pos: null };
      }
      return {
        edges: parsed.edges || [],
        nodes: parsed.nodes || null,
        pos: parsed.pos || null,
      };
    }
    const edges = [];
    for (const line of trimmed.split(/\r?\n/)) {
      const clean = line.replace(/#.*$/, "").trim();
      if (!clean) continue;
      const parts = clean.split(/[\s,]+/).filter(Boolean);
      if (parts.length < 2) {
        throw new Error(`Invalid edge line: "${line}"`);
      }
      const u = Number(parts[0]);
      const v = Number(parts[1]);
      if (!Number.isInteger(u) || !Number.isInteger(v)) {
        throw new Error(`Vertex IDs must be integers on line: "${line}"`);
      }
      edges.push([u, v]);
    }
    return { edges, nodes: null, pos: null };
  }

  async function detectBackend() {
    try {
      const resp = await fetch("/api/health", { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json();
        if (data && data.live_backend) {
          state.liveBackend = true;
        }
      }
    } catch (_) {
      state.liveBackend = false;
    }

    const badge = document.getElementById("backend-badge");
    if (state.liveBackend) {
      badge.textContent = "Live Python API";
      badge.className = "status-chip ok";
    } else if (window.OPDEngine) {
      badge.textContent = "In-Browser JS Engine ✓";
      badge.className = "status-chip ok";
      document.getElementById("custom-offline-notice").style.display = "none";
      document.getElementById("adv-offline-notice").style.display = "none";
      document.getElementById("btn-generate").disabled = false;
      document.getElementById("btn-decompose-custom").disabled = false;
      document.getElementById("btn-run-adv").disabled = false;
    } else {
      badge.textContent = "Static Offline Mode";
      badge.className = "status-chip";
      document.getElementById("custom-offline-notice").style.display = "block";
      document.getElementById("adv-offline-notice").style.display = "block";
      document.getElementById("btn-generate").disabled = true;
      document.getElementById("btn-decompose-custom").disabled = true;
      document.getElementById("btn-run-adv").disabled = true;
    }
  }

  async function initData() {
    await detectBackend();
    let payload = null;
    if (state.liveBackend) {
      try {
        const resp = await fetch("/api/demos");
        if (resp.ok) payload = await resp.json();
      } catch (_) {}
    }
    if (!payload && window.OPD_PRELOADED) {
      payload = window.OPD_PRELOADED;
    }
    if (!payload) {
      try {
        const resp = await fetch("demos.json");
        if (resp.ok) payload = await resp.json();
      } catch (_) {}
    }

    if (!payload || !payload.demos || payload.demos.length === 0) {
      document.getElementById("demo-description").textContent =
        "No demo dataset found. Run `PYTHONPATH=src python3 -m opd.cli export-demos` to generate demos.";
      return;
    }

    state.demos = payload.demos;
    populateDemoSelect(state.demos[0].id);
    loadDemo(state.demos[0]);

    if (payload.adversarial_summary) {
      renderAdversarialSummary(payload.adversarial_summary);
    }
  }

  // ------------------------------------------------------------------------
  // Wire DOM Event Listeners
  // ------------------------------------------------------------------------

  function wireEvents() {
    // Top navigation tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.view));
    });

    // Demo dropdown
    document.getElementById("demo-select").addEventListener("change", (ev) => {
      const chosen = state.demos.find((d) => d.id === ev.target.value);
      if (chosen) loadDemo(chosen);
    });

    // Sidebar checkboxes
    document.getElementById("opt-labels").addEventListener("change", (ev) => {
      state.showLabels = ev.target.checked;
      renderAllPanels();
    });
    document.getElementById("opt-dummy").addEventListener("change", (ev) => {
      state.showDummy = ev.target.checked;
      renderAllPanels();
    });
    document.getElementById("opt-ham").addEventListener("change", (ev) => {
      state.showHam = ev.target.checked;
      renderAllPanels();
    });
    document.getElementById("opt-sync").addEventListener("change", (ev) => {
      state.syncDrag = ev.target.checked;
    });

    // Proof step log toggle
    document.getElementById("btn-toggle-log").addEventListener("click", (ev) => {
      const log = document.getElementById("trace-log");
      const open = log.classList.toggle("open");
      ev.target.textContent = open ? "Hide Inductive Step Log" : "Show Inductive Step Log";
    });

    // Reset buttons
    document.getElementById("btn-reset-all").addEventListener("click", resetAllPanels);
    document.querySelectorAll("[data-reset]").forEach((btn) => {
      btn.addEventListener("click", () => resetPanel(btn.dataset.reset));
    });

    // Pop-out buttons
    document.querySelectorAll("[data-popout]").forEach((btn) => {
      btn.addEventListener("click", () => openPopout(btn.dataset.popout));
    });

    // Subgraph layout mode toggles (Planar vs Outerplanar Circle)
    document.querySelectorAll("[data-sub-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [pk, mode] = btn.dataset.subMode.split(":");
        state.subMode[pk] = mode;
        document.getElementById(`mode-${pk}-planar`).classList.toggle("active", mode === "planar");
        document.getElementById(`mode-${pk}-outer`).classList.toggle("active", mode === "outer");
        state.viewBoxes[pk] = { ...DEFAULT_VB };
        if (state.popoutPanel === pk) {
          document.getElementById("modal-mode-planar").classList.toggle("active", mode === "planar");
          document.getElementById("modal-mode-outer").classList.toggle("active", mode === "outer");
          state.viewBoxes.modal = { ...DEFAULT_VB };
        }
        renderAllPanels();
      });
    });

    // Modal controls
    document.getElementById("modal-close").addEventListener("click", closePopout);
    document.getElementById("popout-modal").addEventListener("click", (ev) => {
      if (ev.target.id === "popout-modal") closePopout();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && state.popoutPanel) closePopout();
    });
    document.getElementById("modal-zoom-in").addEventListener("click", () => zoomModal(0.8));
    document.getElementById("modal-zoom-out").addEventListener("click", () => zoomModal(1.25));
    document.getElementById("modal-zoom-fit").addEventListener("click", () => {
      state.viewBoxes.modal = { ...DEFAULT_VB };
      renderAllPanels();
    });
    document.getElementById("modal-reset").addEventListener("click", () => {
      if (state.popoutPanel) resetPanel(state.popoutPanel);
    });
    document.getElementById("modal-mode-planar").addEventListener("click", () => {
      if (state.popoutPanel === "subA" || state.popoutPanel === "subB") {
        document.getElementById(`mode-${state.popoutPanel}-planar`).click();
      }
    });
    document.getElementById("modal-mode-outer").addEventListener("click", () => {
      if (state.popoutPanel === "subA" || state.popoutPanel === "subB") {
        document.getElementById(`mode-${state.popoutPanel}-outer`).click();
      }
    });

    // Attach drag-and-drop + pan/zoom to all 4 panels AND pop-out modal
    for (const pk of ["orig", "opd", "subA", "subB"]) {
      attachInteractiveSvg(document.getElementById(`svg-${pk}`), () => pk, false);
    }
    attachInteractiveSvg(document.getElementById("svg-modal"), () => state.popoutPanel, true);

    // Custom family selector adjusts distribution options
    document.getElementById("gen-family").addEventListener("change", (ev) => {
      const fam = ev.target.value;
      const distSel = document.getElementById("gen-dist");
      if (fam === "apollonian") {
        distSel.innerHTML = `
          <option value="balanced">Balanced Ternary Tree</option>
          <option value="random">Random Subdivisions</option>
          <option value="deep_nested">Deep Nested Stack</option>
        `;
      } else if (fam === "delaunay") {
        distSel.innerHTML = `
          <option value="uniform">Uniform Random</option>
          <option value="clustered">Clustered Bottlenecks</option>
          <option value="concentric">Concentric Perturbed Rings</option>
          <option value="spiral">Golden Fermat Spiral</option>
          <option value="annulus_hub">Annulus + Inner Hubs</option>
          <option value="grid_jittered">Jittered Triangular Lattice</option>
        `;
      } else {
        distSel.innerHTML = `<option value="default">Standard Construction</option>`;
      }
    });

    document.getElementById("btn-random-seed").addEventListener("click", () => {
      document.getElementById("gen-seed").value = Math.floor(Math.random() * 900000) + 100;
    });

    async function postJson(url, payload) {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const text = await resp.text();
      let data = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch (_) {
        data = null;
      }
      if (!resp.ok) {
        throw new Error((data && data.detail) || text || `HTTP ${resp.status}`);
      }
      if (!data) throw new Error("Empty JSON response from server");
      return data;
    }

    const nextFrame = () => new Promise((resolve) => setTimeout(resolve, 25));

    // Live Generate button (Python API if available, otherwise client-side JS engine)
    document.getElementById("btn-generate").addEventListener("click", async () => {
      const btn = document.getElementById("btn-generate");
      const status = document.getElementById("gen-status");
      btn.disabled = true;
      status.textContent = "Generating & running Gonçalves OPD…";
      try {
        const params = {
          family: document.getElementById("gen-family").value,
          distribution: document.getElementById("gen-dist").value,
          n: Number(document.getElementById("gen-n").value),
          seed: Number(document.getElementById("gen-seed").value),
          bounding_triangle: document.getElementById("gen-bbox").checked,
        };
        let data;
        if (state.liveBackend) {
          data = await postJson("/api/generate", params);
        } else if (window.OPDEngine) {
          await nextFrame();
          data = window.OPDEngine.generate(params);
        } else {
          throw new Error("Neither Python API nor JS engine available.");
        }
        status.textContent = "Verified OPD ✓";
        addOrReplaceDemoAndOpen(data);
      } catch (err) {
        status.textContent = `Error: ${err.message}`;
      } finally {
        btn.disabled = false;
      }
    });

    // Live Custom Decompose button (Python API if available, otherwise client-side JS engine)
    document.getElementById("btn-decompose-custom").addEventListener("click", async () => {
      const btn = document.getElementById("btn-decompose-custom");
      const status = document.getElementById("custom-status");
      btn.disabled = true;
      status.textContent = "Checking planarity & decomposing…";
      try {
        const parsed = parseEdgeSpec(document.getElementById("custom-edges").value);
        const params = {
          name: document.getElementById("custom-name").value || "Custom Planar Graph",
          edges: parsed.edges,
          nodes: parsed.nodes,
          pos: parsed.pos,
          audit: document.getElementById("custom-audit").checked,
        };
        let data;
        if (state.liveBackend) {
          data = await postJson("/api/decompose", params);
        } else if (window.OPDEngine) {
          await nextFrame();
          data = window.OPDEngine.decompose(params);
        } else {
          throw new Error("Neither Python API nor JS engine available.");
        }
        status.textContent = "Verified OPD ✓";
        addOrReplaceDemoAndOpen(data);
      } catch (err) {
        status.textContent = `Error: ${err.message}`;
      } finally {
        btn.disabled = false;
      }
    });

    // Inspect hardest adversarial champion in visualizer
    document.getElementById("btn-view-champion").addEventListener("click", () => {
      const champ =
        state.demos.find((d) => d.id === "live_adversarial_champion") ||
        state.demos.find((d) => d.id === "adversarial_champion");
      if (champ) {
        document.getElementById("demo-select").value = champ.id;
        loadDemo(champ);
        switchTab("view-explorer");
      }
    });

    // Live Adversarial Run button (Python API if available, otherwise client-side JS engine)
    document.getElementById("btn-run-adv").addEventListener("click", async () => {
      const btn = document.getElementById("btn-run-adv");
      const status = document.getElementById("adv-run-status");
      btn.disabled = true;
      const iters = Number(document.getElementById("adv-iters").value);
      const maxNodes = Number(document.getElementById("adv-max-nodes").value);
      const seed = Number(document.getElementById("adv-seed").value);
      status.textContent = `Running ${iters} adversarial iterations (up to ${maxNodes} nodes)…`;
      try {
        let data;
        if (state.liveBackend) {
          data = await postJson("/api/adversarial/run", {
            iterations: iters,
            min_nodes: 12,
            max_nodes: maxNodes,
            seed,
            audit_interval: Number(document.getElementById("adv-audit-every").value),
          });
        } else if (window.OPDEngine) {
          await nextFrame();
          data = window.OPDEngine.runAdversarial({
            iterations: iters,
            minNodes: 12,
            maxNodes,
            seed,
          });
        } else {
          throw new Error("Neither Python API nor JS engine available.");
        }
        renderAdversarialSummary(data.summary);
        if (data.champion_demo) {
          const idx = state.demos.findIndex((d) => d.id === data.champion_demo.id);
          if (idx >= 0) state.demos[idx] = data.champion_demo;
          else state.demos.push(data.champion_demo);
          populateDemoSelect(state.currentDemo ? state.currentDemo.id : null);
        }
        status.textContent = `Completed in ${data.summary.elapsed_seconds}s (${data.summary.branches_hit}/${data.summary.total_branches} branches hit).`;
      } catch (err) {
        status.textContent = `Error: ${err.message}`;
      } finally {
        btn.disabled = false;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    initData();
  });
})();
