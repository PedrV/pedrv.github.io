/*
 * graph-anchors.js: "Where can the members disagree?" The denominator of the bound, the
 * anchored spectral gap, on small 2-D graphs. Click nodes to make them anchors; colour
 * nodes by the weakest mode of the grounded Laplacian or by the disagreement of a
 * trained MLP / GCN ensemble.
 * Mount: <div data-widget="graph-anchors"></div>   Needs tinygnn.js and tg-ui.js.
 */
(function () {
  'use strict';
  var TG = window.TinyGNN, U = window.TGUI;
  if (!TG || !U) return;

  var D = 16, HIDDEN = 32, LR = 0.01, TOL = 1e-5, MAX_STEPS = 2500, MEMBERS = 8;
  // sequential blue ramp (reference palette, steps 100 -> 700)
  var RAMP = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b'];
  function rampColor(t) {
    t = Math.max(0, Math.min(1, t));
    var s = t * (RAMP.length - 1), i = Math.floor(s), f = s - i;
    if (i >= RAMP.length - 1) return RAMP[RAMP.length - 1];
    var a = hex(RAMP[i]), b = hex(RAMP[i + 1]);
    return 'rgb(' + [0, 1, 2].map(function (k) { return Math.round(a[k] + f * (b[k] - a[k])); }).join(',') + ')';
  }
  function hex(h) { return [1, 3, 5].map(function (k) { return parseInt(h.substr(k, 2), 16); }); }

  /* ---------------- graphs (deterministic) */
  function connectComponents(pos, edges, n) {
    // join components greedily by their closest pair of nodes
    for (;;) {
      var g = TG.graph(n, edges), comp = TG.components(g);
      if (comp.count <= 1) return edges;
      var best = null;
      for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) {
        if (comp[i] !== 0 || comp[j] === 0) continue;
        var d = dist(pos[i], pos[j]);
        if (!best || d < best.d) best = { i: i, j: j, d: d };
      }
      edges.push([best.i, best.j]);
    }
  }
  function dist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
  function geometric(pos, idx, radius, edges) {
    idx.forEach(function (i) { idx.forEach(function (j) { if (i < j && dist(pos[i], pos[j]) < radius) edges.push([i, j]); }); });
  }
  function scatter(rng, n, x0, x1, y0, y1, minGap, pos) {
    var out = [], tries = 0;
    while (out.length < n && tries < 20000) {
      tries++;
      var p = [x0 + (x1 - x0) * rng(), y0 + (y1 - y0) * rng()];
      if (pos.concat(out).every(function (q) { return dist(p, q) >= minGap; })) out.push(p);
    }
    return out;
  }

  var PRESETS = {
    rooms: {
      label: 'Two rooms', build: function () {
        var rng = TG.rng(7), pos = [];
        pos = pos.concat(scatter(rng, 52, 0.02, 0.40, 0.04, 0.96, 0.055, pos));
        var nL = pos.length;
        pos = pos.concat(scatter(rng, 52, 0.60, 0.98, 0.04, 0.96, 0.055, pos));
        var nLR = pos.length, corridor = [];
        for (var k = 0; k < 4; k++) { corridor.push(pos.length); pos.push([0.44 + 0.04 * k, 0.5]); }
        var edges = [], left = [], right = [];
        for (var i = 0; i < nL; i++) left.push(i);
        for (var j = nL; j < nLR; j++) right.push(j);
        geometric(pos, left, 0.135, edges); geometric(pos, right, 0.135, edges);
        for (var c = 0; c + 1 < corridor.length; c++) edges.push([corridor[c], corridor[c + 1]]);
        edges.push([nearest(pos, corridor[0], left), corridor[0]]);
        edges.push([nearest(pos, corridor[corridor.length - 1], right), corridor[corridor.length - 1]]);
        edges = connectComponents(pos, edges, pos.length);
        return { pos: pos, edges: edges, anchors: pickLeft(pos, left, 6) };
      }
    },
    grid: {
      label: 'Grid', build: function () {
        var cols = 13, rows = 8, pos = [], edges = [];
        for (var r = 0; r < rows; r++) for (var c = 0; c < cols; c++) {
          pos.push([0.04 + 0.92 * c / (cols - 1), 0.06 + 0.88 * r / (rows - 1)]);
          var i = r * cols + c;
          if (c > 0) edges.push([i - 1, i]);
          if (r > 0) edges.push([i - cols, i]);
        }
        return { pos: pos, edges: edges, anchors: [rows * cols - 1 - 2 * cols - 2, 2 * cols + 2, 3 * cols + 6, 5 * cols + 9] };
      }
    },
    geometric: {
      label: 'Random geometric', build: function () {
        var rng = TG.rng(11), pos = scatter(rng, 105, 0.02, 0.98, 0.04, 0.96, 0.05, []), edges = [], idx = [];
        for (var i = 0; i < pos.length; i++) idx.push(i);
        geometric(pos, idx, 0.12, edges);
        edges = connectComponents(pos, edges, pos.length);
        return { pos: pos, edges: edges, anchors: [3, 17, 40, 66, 90] };
      }
    }
  };
  function nearest(pos, i, among) {
    var best = among[0];
    among.forEach(function (j) { if (dist(pos[i], pos[j]) < dist(pos[i], pos[best])) best = j; });
    return best;
  }
  function pickLeft(pos, left, k) {
    var rng = TG.rng(3), out = [];
    while (out.length < k) { var c = left[Math.floor(rng() * left.length)]; if (out.indexOf(c) < 0) out.push(c); }
    return out;
  }

  window.TinyGNNGraphs = PRESETS; // for tests

  U.mountAll('graph-anchors', function (host) {
    host.classList.add('tg-widget');
    host.textContent = '';
    var st = { preset: host.getAttribute('data-preset') || 'rooms', view: 'mode', model: 'gcn2', seed: 1 };
    var G, g, anchors, X, y, ctx = null, values = null, runId = 0, ensCache = {}, lastRep = null, mlpMax = null;

    U.el('div', { class: 'tg-title' }, host, 'Where can the members disagree?');
    U.el('p', { class: 'tg-sub' }, host,
      'The bound divides by the anchored spectral gap. A signal that is zero on the anchors can only be large ' +
      'at little energy cost where nodes are poorly connected to every anchor. Click nodes to add or remove anchors.');
    var controls = U.el('div', { class: 'tg-controls' }, host);
    var segPreset = U.segmented(controls, 'Graph', Object.keys(PRESETS).map(function (k) { return { value: k, label: PRESETS[k].label }; }),
      st.preset, function (v) { st.preset = v; load(); });
    var segView = U.segmented(controls, 'Colour nodes by', [
      { value: 'mode', label: 'Weakest mode', title: 'Eigenvector of the grounded Laplacian for its smallest eigenvalue' },
      { value: 'mlp2', label: 'MLP disagreement', title: 'Epistemic standard deviation of 8 trained 2-layer MLPs' },
      { value: 'gcn2', label: 'GCN disagreement', title: 'Epistemic standard deviation of 8 trained 2-layer GCNs' }
    ], st.view, function (v) { st.view = v; refresh(); });
    var bw = U.el('div', { class: 'tg-field' }, controls);
    U.el('span', { class: 'tg-field-label' }, bw, 'Anchors');
    var br = U.el('div', { class: 'tg-btn-row' }, bw);
    U.button(br, 'Reset', function () { anchors = G.anchors.slice(); changed(); });
    U.button(br, 'Keep one', function () { anchors = anchors.slice(0, 1); changed(); });

    var chart = U.el('div', { class: 'tg-chart' }, host);
    var W = 860, H = 430;
    var svg = U.scrollSvg(chart, { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Graph with anchors; node colour shows the selected quantity.' });
    var gEdges = U.svg('g', null, svg), gNodes = U.svg('g', null, svg);
    var ring = U.svg('circle', { r: 12, fill: 'none', stroke: '#1f2328', 'stroke-width': 1.5, visibility: 'hidden', 'pointer-events': 'none' }, svg);
    svg.style.cursor = 'pointer';
    var tip = U.tooltip(chart);
    // nearest node within 28 viewBox units: the pointer only has to be closest, not on the dot
    function nearestNode(evt) {
      var r = svg.getBoundingClientRect(), k = W / r.width;
      var qx = (evt.clientX - r.left) * k, qy = (evt.clientY - r.top) * k, best = -1, bd = 28;
      G.pos.forEach(function (p, i) { var c = px(p), d = Math.hypot(c[0] - qx, c[1] - qy); if (d < bd) { bd = d; best = i; } });
      return best;
    }
    svg.addEventListener('pointermove', function (evt) {
      var i = nearestNode(evt);
      if (i < 0) { tip.hide(); ring.setAttribute('visibility', 'hidden'); return; }
      var c = px(G.pos[i]);
      ring.setAttribute('cx', c[0]); ring.setAttribute('cy', c[1]); ring.setAttribute('visibility', 'visible');
      hover(i);
    });
    svg.addEventListener('pointerleave', function () { tip.hide(); ring.setAttribute('visibility', 'hidden'); });
    svg.addEventListener('click', function (evt) { var i = nearestNode(evt); if (i >= 0) toggle(i); });
    var legend = U.el('div', { class: 'tg-legend', style: 'align-items:center' }, host);
    var status = U.el('div', { class: 'tg-status', 'aria-live': 'polite' }, host);
    var tiles = U.el('div', { class: 'tg-tiles' }, host);
    function tile(label) {
      var t = U.el('div', { class: 'tg-tile' }, tiles);
      U.el('div', { class: 'tg-tile-label' }, t, label);
      return { value: U.el('div', { class: 'tg-tile-value' }, t, '–'), note: U.el('div', { class: 'tg-tile-note' }, t, '') };
    }
    var tLam = tile('Spectral gap λ_U (exact fit)'), tHop = tile('Farthest node from an anchor'), tV = tile('Epistemic variance V_epi'), tB = tile('Theorem bound');
    var note = U.el('div', { class: 'tg-note' }, host, '');
    var px = function (p) { return [20 + p[0] * (W - 40), 14 + p[1] * (H - 28)]; };

    function load() {
      G = PRESETS[st.preset].build();
      g = TG.graph(G.pos.length, G.edges);
      anchors = G.anchors.slice();
      var rx = TG.rng(99 + G.pos.length);
      X = new Float64Array(g.n * D);
      for (var i = 0; i < X.length; i++) X[i] = rx.normal();
      y = new Float64Array(g.n);
      G.pos.forEach(function (p, i) { y[i] = Math.sin(5 * p[0] + 1) + Math.cos(4 * p[1]) * 0.8; });
      segPreset.set(st.preset);
      gEdges.textContent = '';
      g.edges.forEach(function (e) {
        var a = px(G.pos[e[0]]), b = px(G.pos[e[1]]);
        U.svg('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: '#d6d5d0', 'stroke-width': 1 }, gEdges);
      });
      gNodes.textContent = '';
      G.pos.forEach(function (p, i) {
        var c = px(p), node = U.svg('g', null, gNodes);
        node._dot = U.svg('circle', { cx: c[0], cy: c[1], r: 6.5, stroke: '#fff', 'stroke-width': 2 }, node);
        node._cross = U.anchorCross(node, c[0], c[1], 9);
      });
      changed();
    }

    function toggle(i) {
      var at = anchors.indexOf(i);
      if (at >= 0) { if (anchors.length > 1) anchors.splice(at, 1); } else anchors.push(i);
      changed();
    }

    function changed() {
      ctx = TG.spectralContext(g, anchors);
      var hop = TG.hopDistance(g, anchors), far = 0;
      for (var i = 0; i < g.n; i++) far = Math.max(far, hop[i]);
      tLam.value.textContent = U.fmt(ctx.lambdaU);
      tLam.note.textContent = anchors.length + ' anchor' + (anchors.length > 1 ? 's' : '') + ' on ' + g.n + ' nodes';
      tHop.value.textContent = far + ' hops';
      tHop.note.textContent = 'shortest path to the nearest anchor';
      runId++; ensCache = {}; lastRep = null; mlpMax = null;
      tV.value.textContent = '–'; tB.value.textContent = '–'; tV.note.textContent = 'train an ensemble to measure'; tB.note.textContent = '';
      refresh();
    }

    function refresh() {
      segView.set(st.view);
      if (st.view === 'mode') {
        runId++;
        var v = ctx.groundedMode, mx = 0;
        values = new Float64Array(g.n);
        for (var i = 0; i < g.n; i++) { values[i] = Math.abs(v[i]); mx = Math.max(mx, values[i]); }
        for (var j = 0; j < g.n; j++) values[j] /= mx || 1;
        paint('relative amplitude of the weakest mode');
        status.textContent = '';
        note.textContent = 'λ_U is the smallest “energy per unit size” of any signal that vanishes on the anchors. The colour shows ' +
          'the signal that achieves it: it piles up where the graph is far from every anchor. When the members fit the anchors exactly, ' +
          'the theorem reads V_epi ≤ (ρ − E_min) / λ_U, so a region like this is where an ensemble is allowed to disagree. ' +
          'Add an anchor there and watch λ_U jump.';
      } else {
        trainEnsemble(st.view);
      }
    }

    function paint(label, absMax) {
      var isA = new Uint8Array(g.n);
      anchors.forEach(function (s) { isA[s] = 1; });
      gNodes.childNodes.forEach(function (node, i) {
        var d = node._dot;
        if (isA[i]) { d.setAttribute('fill', U.ANCHOR); d.setAttribute('r', 9); }
        else { d.setAttribute('fill', values ? rampColor(values[i]) : '#e9e8e4'); d.setAttribute('r', 6.5); }
        node._cross.setAttribute('visibility', isA[i] ? 'visible' : 'hidden');
      });
      legend.textContent = '';
      var a = U.el('span', { class: 'tg-legend-item' }, legend);
      U.anchorKey(a);
      U.el('span', null, a, 'anchor');
      var b = U.el('span', { class: 'tg-legend-item' }, legend);
      U.el('span', null, b, absMax != null ? '0' : 'low');
      var bar = U.el('span', { style: 'display:inline-block;width:140px;height:8px;border-radius:4px;background:linear-gradient(90deg,' + RAMP.join(',') + ')' }, b);
      bar.setAttribute('aria-hidden', 'true');
      U.el('span', null, b, absMax != null ? U.fmt(absMax) : 'high');
      U.el('span', { class: 'tg-legend-item' }, legend, label);
    }

    function trainEnsemble(view) {
      var my = ++runId, kind = view === 'mlp2' ? 'mlp' : 'gcn';
      if (ensCache[view]) { show(ensCache[view], view); return; }
      var e = new TG.Ensemble({ kind: kind, depth: 2, hidden: HIDDEN, members: MEMBERS, X: X, d: D, graph: g,
        anchors: anchors, y: y, seed: st.seed, lr: LR });
      status.textContent = 'Training ' + MEMBERS + ' members…';
      function frame() {
        if (my !== runId) return;
        var t0 = performance.now();
        do { e.step(1); } while (performance.now() - t0 < 14 && e.loss > TOL && e.steps < MAX_STEPS);
        if (e.loss > TOL && e.steps < MAX_STEPS) { status.textContent = 'Training: step ' + e.steps + ', anchor error ' + U.fmt(e.loss); requestAnimationFrame(frame); return; }
        ensCache[view] = { preds: e.predict(), steps: e.steps, loss: e.loss };
        show(ensCache[view], view);
      }
      requestAnimationFrame(frame);
    }

    function show(run, view) {
      var yS = ctx.S.map(function (s) { return y[s]; });
      var rep = TG.boundReport(g, ctx, yS, run.preds);
      lastRep = rep;
      host._state = { g: g, pos: G.pos, anchors: anchors.slice(), rep: rep, view: view, preds: run.preds, y: y, X: X }; // read-only hook for tests
      var sd = new Float64Array(g.n), mx = 0;
      for (var i = 0; i < g.n; i++) { sd[i] = Math.sqrt(rep.varNode[i]); mx = Math.max(mx, sd[i]); }
      // each view on its own scale (so the pattern is visible); the legend gives the maximum
      var scaleMax = Math.max(mx, 1e-9);
      if (view === 'mlp2') mlpMax = mx;
      values = new Float64Array(g.n);
      for (var j = 0; j < g.n; j++) values[j] = sd[j] / scaleMax;
      paint('epistemic standard deviation, ' + MEMBERS + ' members', scaleMax);
      tV.value.textContent = U.fmt(rep.V_epi);
      tV.note.textContent = (view === 'mlp2' ? '2-layer MLP' : '2-layer GCN') + ', anchor error ' + U.fmt(run.loss);
      tB.value.textContent = U.fmt(rep.theorem);
      tB.note.textContent = 'ρ = ' + U.fmt(rep.rho) + ', spare energy ' + U.fmt(rep.spare);
      status.textContent = 'Trained in ' + run.steps + ' steps.';
      // near / far split by hop distance to the nearest anchor (median of the non-anchors)
      var hop = TG.hopDistance(g, anchors), hs = [];
      for (var q = 0; q < g.n; q++) if (hop[q] > 0) hs.push(hop[q]);
      hs.sort(function (a, b) { return a - b; });
      var cut = hs[Math.floor(hs.length / 2)], near = [], far = [];
      for (var q2 = 0; q2 < g.n; q2++) if (hop[q2] > 0) (hop[q2] <= cut ? near : far).push(sd[q2]);
      var avg = function (a) { return a.length ? a.reduce(function (x, z) { return x + z; }, 0) / a.length : NaN; };
      var mN = avg(near), mF = avg(far);
      var txt = 'Mean epistemic standard deviation: ' + U.fmt(mN) + ' within ' + cut + ' hop' + (cut > 1 ? 's' : '') +
        ' of an anchor, ' + U.fmt(mF) + ' farther away. ';
      if (view === 'mlp2') txt += 'MLP members ignore the edges, so their disagreement barely depends on where the anchors are.';
      else txt += 'GCN members disagree ' + (mlpMax ? U.fmt(mlpMax / mx) + '× less at their peak than the MLP, ' : 'less than MLP members, ') +
        'in smooth patches, and ' + (mF > 1.2 * mN ? 'more where the weakest mode lives: far from the anchors.' : 'with no strong preference for this anchor layout.') +
        ' Adding an anchor always raises λ_U, but the bound is only a ceiling: after retraining, the measured ' +
        'disagreement need not fall, and it often rises.';
      note.textContent = txt;
    }

    function hover(i) {
      var c = px(G.pos[i]), pt = U.svgPoint(svg, chart, W, c[0], c[1]);
      var hop = TG.hopDistance(g, anchors)[i], rows = [{ key: 'hops to nearest anchor', value: String(hop) }];
      if (values && anchors.indexOf(i) < 0) rows.push({ key: st.view === 'mode' ? 'mode amplitude (relative)' : 'epistemic sd', value: U.fmt(st.view === 'mode' ? values[i] : Math.sqrt(lastRep ? lastRep.varNode[i] : 0)) });
      tip.show(pt.x, pt.y, 'node ' + i + (anchors.indexOf(i) >= 0 ? ' · anchor (click to remove)' : ' · click to anchor'), rows);
    }

    U.whenVisible(host, load);
  });
})();
