/*
 * path-ensemble.js: "Smoothing limits the disagreement", a live version of Figure 5 of
 * "Do Deep Ensembles Actually Capture Uncertainty in Graph Neural Networks?".
 *
 * Trains an ensemble of MLPs or GCNs on a path graph in the browser and evaluates every
 * term of the epistemic-variance bound (Theorem, Section 6) on the trained members.
 * Mount: <div data-widget="path-ensemble"></div>   Needs tinygnn.js and tg-ui.js.
 */
(function () {
  'use strict';
  var TG = window.TinyGNN, U = window.TGUI;
  if (!TG || !U) return;

  var N = 100, D = 16, HIDDEN = 32, LR = 0.01, TOL = 1e-5, MAX_STEPS = 3000, FEATURE_SEED = 2027;
  var COLORS = { mlp: '#eb6834', gcn: '#2a78d6' };
  var MODELS = {
    mlp2: { kind: 'mlp', depth: 2, label: 'MLP', long: '2-layer MLP' },
    gcn1: { kind: 'gcn', depth: 1, label: 'GCN · 1 layer', long: '1-layer GCN' },
    gcn2: { kind: 'gcn', depth: 2, label: '2 layers', long: '2-layer GCN' },
    gcn4: { kind: 'gcn', depth: 4, label: '4 layers', long: '4-layer GCN' }
  };

  function target(i) {
    var t = i / (N - 1);
    return 1.2 * Math.sin(2 * Math.PI * 1.3 * t + 0.3) + 0.6 * Math.sin(2 * Math.PI * 3.1 * t + 1.0) +
      0.3 * Math.sin(2 * Math.PI * 5.3 * t);
  }

  function spreadAnchors(k, seed) {
    var rng = TG.rng(seed * 31 + k), step = N / k, set = new Set();
    for (var j = 0; j < k; j++) {
      var p = Math.round((j + 0.5) * step + (rng() - 0.5) * step * 0.6);
      set.add(Math.max(0, Math.min(N - 1, p)));
    }
    return Array.from(set).sort(function (a, b) { return a - b; });
  }

  U.mountAll('path-ensemble', function (host) {
    host.classList.add('tg-widget');
    host.textContent = '';
    var opts = {
      model: host.getAttribute('data-model') || 'mlp2',
      members: parseInt(host.getAttribute('data-members') || '10', 10),
      nAnchors: parseInt(host.getAttribute('data-anchors') || '12', 10),
      seed: 1
    };
    var g = TG.pathGraph(N);
    var y = new Float64Array(N);
    for (var i = 0; i < N; i++) y[i] = target(i);
    var rngX = TG.rng(FEATURE_SEED), X = new Float64Array(N * D);
    for (var k = 0; k < X.length; k++) X[k] = rngX.normal();
    var anchors = spreadAnchors(opts.nAnchors, 1);
    var ctxCache = {}, runId = 0, ens = null, preds = null, report = null, runs = [];

    /* ---------------- DOM */
    U.el('div', { class: 'tg-title' }, host, 'Smoothing limits the disagreement');
    U.el('p', { class: 'tg-sub' }, host,
      'An ensemble of independently initialised networks is trained to fit the anchors (orange markers with a cross) on a path graph ' +
      'of 100 nodes. Every node has 16 random, uninformative features, so between the anchors only the graph ' +
      'can tell a network what to predict. Click the plot to add or remove an anchor.');
    var controls = U.el('div', { class: 'tg-controls' }, host);
    var segModel = U.segmented(controls, 'Model', Object.keys(MODELS).map(function (key) {
      return { value: key, label: MODELS[key].label, title: MODELS[key].long };
    }), opts.model, function (v) { opts.model = v; train(); });
    var segMembers = U.segmented(controls, 'Members', [5, 10, 20].map(function (m) { return { value: m, label: String(m) }; }),
      opts.members, function (v) { opts.members = v; train(); });
    var segAnchors = U.segmented(controls, 'Anchors', [3, 6, 12, 24].map(function (m) { return { value: m, label: String(m) }; }),
      opts.nAnchors, function (v) { opts.nAnchors = v; anchors = spreadAnchors(v, opts.seed); train(); });
    var btnWrap = U.el('div', { class: 'tg-field' }, controls);
    U.el('span', { class: 'tg-field-label' }, btnWrap, 'Initialisation');
    U.button(btnWrap, 'New random seeds', function () { opts.seed += 1; train(); });

    var legend = U.el('div', { class: 'tg-legend' }, host);
    function legendItem(kind, color, text, dash) {
      var it = U.el('span', { class: 'tg-legend-item' }, legend);
      var key = U.el('span', { class: kind === 'dot' ? 'tg-key-dot' : 'tg-key-line' }, it);
      if (kind === 'dot') key.style.background = color; else key.style.borderTopColor = color;
      if (dash) key.style.borderTopStyle = 'dashed';
      U.el('span', null, it, text);
      return key;
    }
    legendItem('line', '#8a8984', 'target', true);
    var anchorItem = U.el('span', { class: 'tg-legend-item' }, legend);
    U.anchorKey(anchorItem);
    U.el('span', null, anchorItem, 'anchors (training nodes)');
    var memberKey = legendItem('line', COLORS.mlp, 'ensemble members');
    legendItem('line', '#1f2328', 'ensemble mean');

    var chart = U.el('div', { class: 'tg-chart' }, host);
    var W = 860, ML = 46, MR = 12, T1 = 12, H1 = 220, GAP = 40, H2 = 120, XB = 34;
    var T2 = T1 + H1 + GAP, HEIGHT = T2 + H2 + XB;
    var svg = U.scrollSvg(chart, { viewBox: '0 0 ' + W + ' ' + HEIGHT, role: 'img',
      'aria-label': 'Member predictions on a path graph (top) and their deviations from the ensemble mean (bottom).' });
    var uid = 'pe' + Math.random().toString(36).slice(2, 8);
    var defs = U.svg('defs', null, svg);
    var cp1 = U.svg('clipPath', { id: uid + 'c1' }, defs); U.svg('rect', { x: ML, y: T1, width: W - ML - MR, height: H1 }, cp1);
    var cp2 = U.svg('clipPath', { id: uid + 'c2' }, defs); U.svg('rect', { x: ML, y: T2, width: W - ML - MR, height: H2 }, cp2);
    var x = U.linear(0, N - 1, ML + 4, W - MR - 4);
    var y1 = U.linear(-3, 3, T1 + H1, T1), y2 = U.linear(-1.2, 1.2, T2 + H2, T2);

    // grids and axes
    var gGrid = U.svg('g', null, svg);
    [-2, 0, 2].forEach(function (v) {
      U.svg('line', { class: v === 0 ? 'tg-zero' : 'tg-grid', x1: ML, x2: W - MR, y1: y1(v), y2: y1(v) }, gGrid);
      U.svg('text', { x: ML - 8, y: y1(v) + 4, 'text-anchor': 'end' }, gGrid, String(v));
    });
    [-1, 0, 1].forEach(function (v) {
      U.svg('line', { class: v === 0 ? 'tg-zero' : 'tg-grid', x1: ML, x2: W - MR, y1: y2(v), y2: y2(v) }, gGrid);
      U.svg('text', { x: ML - 8, y: y2(v) + 4, 'text-anchor': 'end' }, gGrid, String(v));
    });
    [0, 25, 50, 75, 99].forEach(function (v) {
      U.svg('text', { x: x(v), y: T2 + H2 + 18, 'text-anchor': 'middle' }, gGrid, String(v));
    });
    U.svg('text', { class: 'tg-axis-label', x: (ML + W - MR) / 2, y: HEIGHT - 2, 'text-anchor': 'middle' }, gGrid, 'node (position along the path)');
    U.svg('text', { class: 'tg-axis-label', x: ML, y: T1 - 0 + 12, dx: 6 }, gGrid, 'predictions');
    U.svg('text', { class: 'tg-axis-label', x: ML, y: T2 - 8 }, gGrid, 'deviation of each member from the ensemble mean');
    var gAnchorLines = U.svg('g', null, svg);
    var gTop = U.svg('g', { 'clip-path': 'url(#' + uid + 'c1)' }, svg);
    var gBot = U.svg('g', { 'clip-path': 'url(#' + uid + 'c2)' }, svg);
    var targetPath = U.svg('path', { fill: 'none', stroke: '#8a8984', 'stroke-width': 1.5, 'stroke-dasharray': '5 4' }, gTop);
    var gMembers = U.svg('g', null, gTop), gDevs = U.svg('g', null, gBot);
    var meanPath = U.svg('path', { fill: 'none', stroke: '#1f2328', 'stroke-width': 2, 'stroke-linejoin': 'round' }, gTop);
    var gAnchors = U.svg('g', null, svg);
    var cross = U.svg('line', { class: 'tg-cross', y1: T1, y2: T2 + H2, visibility: 'hidden' }, svg);
    var overlay = U.svg('rect', { x: ML, y: T1, width: W - ML - MR, height: T2 + H2 - T1, fill: 'transparent', style: 'cursor: crosshair' }, svg);
    var tip = U.tooltip(chart);
    var status = U.el('div', { class: 'tg-status', 'aria-live': 'polite' }, host);

    var tiles = U.el('div', { class: 'tg-tiles' }, host);
    function tile(label) {
      var t = U.el('div', { class: 'tg-tile' }, tiles);
      U.el('div', { class: 'tg-tile-label' }, t, label);
      return { value: U.el('div', { class: 'tg-tile-value' }, t, '–'), note: U.el('div', { class: 'tg-tile-note' }, t, '') };
    }
    var tV = tile('Epistemic variance V_epi'), tRho = tile('Mean member energy ρ'),
      tSpare = tile('Spare energy ρ − E_min'), tLam = tile('Spectral gap λ_U (exact fit)');

    // bound strip
    var stripWrap = U.el('div', { class: 'tg-chart', style: 'margin-top:0.9rem' }, host);
    U.el('div', { class: 'tg-field-label', style: 'margin-bottom:0.1rem' }, stripWrap, 'How much room the bound leaves (log scale)');
    var SW = 860, SH = 96;
    var strip = U.scrollSvg(stripWrap, { viewBox: '0 0 ' + SW + ' ' + SH, role: 'img', 'aria-label': 'Measured epistemic variance against the two bounds, on a log scale.' });
    var stripTip = U.tooltip(stripWrap);

    var note = U.el('div', { class: 'tg-note' }, host, 'Training starts when this figure scrolls into view.');
    var det = U.el('details', null, host);
    U.el('summary', null, det, 'All terms of the bound, and a table of your runs');
    var termsTable = U.el('table', { class: 'tg-table' }, det);
    var runsTable = U.el('table', { class: 'tg-table' }, det);

    /* ---------------- drawing */
    function pathD(vals, sc) {
      var s = '';
      for (var i = 0; i < N; i++) s += (i ? 'L' : 'M') + x(i).toFixed(1) + ',' + sc(vals[i]).toFixed(1);
      return s;
    }
    targetPath.setAttribute('d', pathD(y, y1));

    function drawAnchors() {
      gAnchors.textContent = '';
      gAnchorLines.textContent = '';
      anchors.forEach(function (s) {
        U.svg('line', { x1: x(s), x2: x(s), y1: T1, y2: T2 + H2, stroke: U.ANCHOR, 'stroke-opacity': 0.45, 'stroke-dasharray': '2 3' }, gAnchorLines);
        U.anchorMark(gAnchors, x(s), y1(y[s]), 6);
        U.anchorMark(gAnchors, x(s), y2(0), 4.5); // the deviations vanish here
      });
    }

    function drawMembers() {
      if (!preds) return;
      var M = preds.length, color = COLORS[MODELS[opts.model].kind];
      var op = M > 12 ? 0.35 : 0.55;
      while (gMembers.childNodes.length > M) gMembers.removeChild(gMembers.lastChild);
      while (gDevs.childNodes.length > M) gDevs.removeChild(gDevs.lastChild);
      while (gMembers.childNodes.length < M) U.svg('path', { fill: 'none', 'stroke-width': 1.2, 'stroke-linejoin': 'round' }, gMembers);
      while (gDevs.childNodes.length < M) U.svg('path', { fill: 'none', 'stroke-width': 1.2, 'stroke-linejoin': 'round' }, gDevs);
      var mean = new Float64Array(N);
      preds.forEach(function (p) { for (var i = 0; i < N; i++) mean[i] += p[i] / M; });
      preds.forEach(function (p, m) {
        var a = gMembers.childNodes[m], b = gDevs.childNodes[m];
        a.setAttribute('d', pathD(p, y1)); a.setAttribute('stroke', color); a.setAttribute('stroke-opacity', op);
        var dev = new Float64Array(N);
        for (var i = 0; i < N; i++) dev[i] = p[i] - mean[i];
        b.setAttribute('d', pathD(dev, y2)); b.setAttribute('stroke', color); b.setAttribute('stroke-opacity', op);
      });
      meanPath.setAttribute('d', pathD(mean, y1));
      memberKey.style.borderTopColor = color;
    }

    function drawStrip(rep) {
      strip.textContent = '';
      var vals = [
        { key: 'measured V_epi', v: rep.V_epi, color: '#1f2328', desc: 'the members’ actual disagreement' },
        { key: 'with measured disagreement', v: rep.intermediate, color: '#2a78d6', desc: 'Poincaré step of the proof, using the measured disagreement energy' },
        { key: 'theorem bound', v: rep.theorem, color: '#eb6834', desc: '(ρ − E_min + α Σε²) / λ_α, best α' }
      ];
      var lo = Math.pow(10, Math.floor(Math.log10(rep.V_epi / 2))), hi = Math.pow(10, Math.ceil(Math.log10(rep.theorem * 2)));
      var sx = U.log(lo, hi, 24, SW - 24), yy = 36;
      for (var p = Math.log10(lo); p <= Math.log10(hi) + 1e-9; p++) {
        var v = Math.pow(10, p);
        U.svg('line', { class: 'tg-grid', x1: sx(v), x2: sx(v), y1: yy - 10, y2: yy + 10 }, strip);
        U.svg('text', { x: sx(v), y: SH - 4, 'text-anchor': 'middle', class: 'tg-axis-label' }, strip, U.fmt(v));
      }
      U.svg('line', { class: 'tg-zero', x1: sx(rep.V_epi), x2: sx(rep.theorem), y1: yy, y2: yy }, strip);
      vals.forEach(function (d, j) {
        var cx = sx(d.v);
        var gEl = U.svg('g', { tabindex: 0, role: 'img', 'aria-label': d.key + ': ' + U.fmt(d.v) }, strip);
        U.svg('circle', { cx: cx, cy: yy, r: 14, fill: 'transparent' }, gEl);
        U.svg('circle', { cx: cx, cy: yy, r: 6, fill: d.color, stroke: '#fff', 'stroke-width': 2 }, gEl);
        // measured and theorem labels above the line, the middle one below, so close markers never collide
        var anchor = j === 0 ? 'start' : (j === 2 ? 'end' : 'middle');
        U.svg('text', { x: cx + (j === 0 ? -6 : j === 2 ? 6 : 0), y: j === 1 ? yy + 24 : yy - 14, 'text-anchor': anchor, style: 'fill:#1f2328;font-weight:600' }, gEl, d.key + ' ' + U.fmt(d.v));
        function show() {
          var pt = U.svgPoint(strip, stripWrap, SW, cx, yy);
          stripTip.show(pt.x, pt.y + 16, d.key, [{ key: d.desc, value: U.fmt(d.v) }]);
        }
        gEl.addEventListener('pointerenter', show); gEl.addEventListener('focus', show);
        gEl.addEventListener('pointerleave', stripTip.hide); gEl.addEventListener('blur', stripTip.hide);
      });
    }

    function row(table, cells, head) {
      var tr = U.el('tr', null, table);
      cells.forEach(function (c, j) {
        var td = U.el(head ? 'th' : 'td', null, tr);
        if (c && c.swatch) { var sw = U.el('span', { class: 'tg-swatch' }, td); sw.style.background = c.swatch; U.el('span', null, td, c.text); }
        else td.textContent = c;
      });
    }

    function drawTables(rep) {
      termsTable.textContent = '';
      row(termsTable, ['Term', 'Value', 'Meaning'], true);
      [
        ['V_epi', rep.V_epi, 'Σ over nodes of the members’ variance (measured)'],
        ['ρ', rep.rho, 'mean Dirichlet energy of a member, Σ over edges (f_i − f_j)²'],
        ['E(mean)', rep.E_mean, 'Dirichlet energy of the ensemble mean'],
        ['E[eᵀLe]', rep.D, 'disagreement energy = ρ − E(mean)'],
        ['E_min^ε', rep.E_min_eps, 'least energy that fits the anchors within the members’ errors'],
        ['Σ ε²', rep.eps2, 'members’ squared errors on the anchors (Assumption 2)'],
        ['λ_U', rep.lambdaU, 'smallest eigenvalue of L restricted to the non-anchors'],
        ['λ_α at best α', rep.lambdaTheorem, 'anchored spectral gap at α = ' + U.fmt(rep.alphaTheorem)],
        ['Bound with measured disagreement', rep.intermediate, '(E[eᵀLe] + α Σ Var at anchors) / λ_α, best α (Poincaré step of the proof)'],
        ['Theorem bound', rep.theorem, '(ρ − E_min^ε + α Σε²) / λ_α, best α']
      ].forEach(function (r) { row(termsTable, [r[0], U.fmt(r[1]), r[2]]); });
      // the Meaning column reads better left-aligned
      Array.prototype.forEach.call(termsTable.querySelectorAll('tr'), function (tr) { if (tr.cells[2]) tr.cells[2].style.textAlign = 'left'; });

      runsTable.textContent = '';
      row(runsTable, ['Your runs (newest first)', 'Anchors', 'Members', 'V_epi', 'ρ', 'Spare energy', 'λ_U', 'Theorem bound'], true);
      runs.slice().reverse().forEach(function (r) {
        row(runsTable, [{ swatch: COLORS[MODELS[r.model].kind], text: MODELS[r.model].long }, String(r.anchors), String(r.members),
          U.fmt(r.rep.V_epi), U.fmt(r.rep.rho), U.fmt(r.rep.spare), U.fmt(r.rep.lambdaU), U.fmt(r.rep.theorem)]);
      });
    }

    function interpret(rep) {
      var m = MODELS[opts.model], ratio = rep.rho / Math.max(rep.E_min_eps, 1e-12);
      var s = 'The ' + opts.members + ' members fit all ' + anchors.length + ' anchors (mean squared error ' + U.fmt(ens.loss) + '). ';
      if (m.kind === 'mlp') {
        s += 'An MLP never looks at the neighbours, so between the anchors each member follows its own random features: ' +
          'its Dirichlet energy ρ = ' + U.fmt(rep.rho) + ' is ' + U.fmt(ratio) + ' times the energy needed to fit the anchors, ' +
          'and the spare energy goes into disagreement.';
      } else {
        s += 'Each GCN layer averages a node with its neighbours, so the members stay smooth: ρ = ' + U.fmt(rep.rho) +
          ', ' + U.fmt(ratio) + ' times the minimal fit energy. Less spare energy leaves less room to disagree.';
      }
      s += ' Disagreement accounts for ' + U.fmt(100 * rep.disagreementShare, 2) + '% of the members’ energy.';
      if (anchors.length <= 3) s += ' With so few anchors the spectral gap λ_U is tiny, so the bound has to allow large disagreement far from them.';
      return s;
    }

    /* ---------------- training */
    function ctxFor() {
      var key = anchors.join(',');
      if (!ctxCache[key]) ctxCache[key] = TG.spectralContext(g, anchors);
      return ctxCache[key];
    }

    function train() {
      var my = ++runId, m = MODELS[opts.model];
      segModel.set(opts.model); segMembers.set(opts.members); segAnchors.set(opts.nAnchors);
      drawAnchors();
      ens = new TG.Ensemble({ kind: m.kind, depth: m.depth, hidden: HIDDEN, members: opts.members, X: X, d: D,
        graph: g, anchors: anchors, y: y, seed: opts.seed, lr: LR });
      status.textContent = 'Training…';
      var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      function frame() {
        if (my !== runId) return;
        var t0 = performance.now();
        do { ens.step(1); } while (performance.now() - t0 < 14 && ens.loss > TOL && ens.steps < MAX_STEPS);
        var done = !(ens.loss > TOL && ens.steps < MAX_STEPS);
        if (!reduce || done) { preds = ens.predict(); drawMembers(); }
        status.textContent = (done ? 'Trained: ' : 'Training: ') + ens.steps + ' steps of Adam, mean squared error on the anchors ' + U.fmt(ens.loss) + '.';
        if (!done) requestAnimationFrame(frame); else finish(my);
      }
      requestAnimationFrame(frame);
    }

    function finish(my) {
      var ctx = ctxFor();
      if (my !== runId) return;
      var yS = ctx.S.map(function (s) { return y[s]; });
      report = TG.boundReport(g, ctx, yS, preds);
      host._state = { anchors: anchors.slice(), y: y, preds: preds, report: report, model: opts.model, members: opts.members,
        loss: ens.loss, steps: ens.steps, X: X, edges: g.edges }; // read-only hook for tests
      tV.value.textContent = U.fmt(report.V_epi);
      tV.note.textContent = 'Σ over nodes of the variance across members';
      tRho.value.textContent = U.fmt(report.rho);
      tRho.note.textContent = 'energy of the mean: ' + U.fmt(report.E_mean);
      tSpare.value.textContent = U.fmt(report.spare);
      tSpare.note.textContent = 'E_min = ' + U.fmt(report.E_min_eps) + ' is the least energy that fits the anchors';
      tLam.value.textContent = U.fmt(report.lambdaU);
      tLam.note.textContent = 'small when nodes are far from every anchor';
      drawStrip(report);
      note.textContent = interpret(report);
      runs.push({ model: opts.model, anchors: anchors.length, members: opts.members, rep: report });
      if (runs.length > 12) runs.shift();
      drawTables(report);
    }

    /* ---------------- interaction */
    function nodeAt(evt) {
      var r = svg.getBoundingClientRect(), s = W / r.width;
      var px = (evt.clientX - r.left) * s;
      return { i: Math.max(0, Math.min(N - 1, Math.round(x.invert(px)))), scale: 1 / s, r: r };
    }
    overlay.addEventListener('pointermove', function (evt) {
      var h = nodeAt(evt), i = h.i;
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
      var rows = [{ key: 'target', value: U.fmt(y[i]), color: '#8a8984', dash: true }];
      if (preds) {
        var M = preds.length, mean = 0, v = 0;
        preds.forEach(function (p) { mean += p[i] / M; });
        preds.forEach(function (p) { v += (p[i] - mean) * (p[i] - mean) / M; });
        rows.push({ key: 'ensemble mean', value: U.fmt(mean), color: '#1f2328' });
        rows.push({ key: 'epistemic sd', value: U.fmt(Math.sqrt(v)), color: COLORS[MODELS[opts.model].kind] });
      }
      var isA = anchors.indexOf(i) >= 0;
      var pt = U.svgPoint(svg, chart, W, x(i), 0);
      tip.show(pt.x, evt.clientY - chart.getBoundingClientRect().top, 'node ' + i + (isA ? ' · anchor (click to remove)' : ' · click to make it an anchor'), rows);
    });
    overlay.addEventListener('pointerleave', function () { tip.hide(); cross.setAttribute('visibility', 'hidden'); });
    overlay.addEventListener('click', function (evt) {
      var i = nodeAt(evt).i, at = anchors.indexOf(i);
      if (at >= 0) { if (anchors.length > 1) anchors.splice(at, 1); }
      else { anchors.push(i); anchors.sort(function (a, b) { return a - b; }); }
      opts.nAnchors = anchors.length;
      train();
    });

    drawAnchors();
    U.whenVisible(host, train);
  });
})();
