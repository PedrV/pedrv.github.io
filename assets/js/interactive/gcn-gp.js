/*
 * gcn-gp.js: "A GCN before training: the infinite-width prior". The kernel of an
 * infinitely wide ReLU GCN (the GCN-GP of Niu et al. 2023 / Hu et al. 2020) on a path graph,
 * against the same network without neighbourhood averaging (MLP-GP).
 *
 *   K^1     = sb2 + (sw2 / d) P X X^T P              (P = D~^{-1/2}(A+I)D~^{-1/2}; P = I for the MLP)
 *   K^l     = sb2 + sw2 P T(K^{l-1}) P               (l = 2..depth)
 *   K_out   = sb2 + sw2 T(K^depth)                   (linear readout)
 *   T(K)_pq = sqrt(K_pp K_qq) / (2 pi) * (sin t + (pi - t) cos t),  cos t = K_pq / sqrt(K_pp K_qq)  (ReLU)
 *
 * The expected Dirichlet energy of a prior function is exact: E[f^T L f] = tr(L K_out).
 * Optionally conditions on the anchors (noise-free GP regression) and reports the posterior
 * variance, the infinite-width Bayesian analogue of the ensemble disagreement.
 * Mount: <div data-widget="gcn-gp"></div>   Needs tinygnn.js and tg-ui.js.
 */
(function () {
  'use strict';
  var TG = window.TinyGNN, U = window.TGUI;
  if (!TG || !U) return;
  var N = 100, D = 16, SW2 = 2, SB2 = 0.05, MAXDEPTH = 8, NSAMPLES = 6;
  var COLORS = { mlp: '#eb6834', gcn: '#2a78d6' };
  var ANCHORS = [5, 13, 22, 30, 41, 50, 58, 67, 75, 84, 92, 98];

  function target(i) {
    var t = i / (N - 1);
    return 1.2 * Math.sin(2 * Math.PI * 1.3 * t + 0.3) + 0.6 * Math.sin(2 * Math.PI * 3.1 * t + 1.0) +
      0.3 * Math.sin(2 * Math.PI * 5.3 * t);
  }

  function reluT(K, n) {
    var out = new Float64Array(n * n);
    for (var p = 0; p < n; p++) {
      for (var q = 0; q <= p; q++) {
        var s = Math.sqrt(K[p * n + p] * K[q * n + q]), c = s > 0 ? Math.max(-1, Math.min(1, K[p * n + q] / s)) : 0;
        var th = Math.acos(c), v = s / (2 * Math.PI) * (Math.sin(th) + (Math.PI - th) * c);
        out[p * n + q] = v; out[q * n + p] = v;
      }
    }
    return out;
  }
  function transpose(M, n) {
    var T = new Float64Array(n * n);
    for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) T[j * n + i] = M[i * n + j];
    return T;
  }
  function sandwich(P, M, n) { // P M P for symmetric P (CSR) and symmetric M
    var Y = TG.spmm(P, M, n, new Float64Array(n * n));
    return TG.spmm(P, transpose(Y, n), n, new Float64Array(n * n));
  }

  /* Output kernels for depths 1..MAXDEPTH. */
  function kernels(kind, g, X) {
    var n = g.n, P = kind === 'gcn' ? TG.gcnNorm(g) : null, out = [];
    var XX = new Float64Array(n * n);
    for (var i = 0; i < n; i++) for (var j = 0; j <= i; j++) {
      var s = 0;
      for (var k = 0; k < D; k++) s += X[i * D + k] * X[j * D + k];
      XX[i * n + j] = XX[j * n + i] = s / D;
    }
    var K = P ? sandwich(P, XX, n) : XX;
    for (var a = 0; a < n * n; a++) K[a] = SB2 + SW2 * K[a];
    for (var depth = 1; depth <= MAXDEPTH; depth++) {
      if (depth > 1) {
        var T = reluT(K, n), M = P ? sandwich(P, T, n) : T;
        K = new Float64Array(n * n);
        for (var b = 0; b < n * n; b++) K[b] = SB2 + SW2 * M[b];
      }
      var Tout = reluT(K, n), Kout = new Float64Array(n * n);
      for (var c = 0; c < n * n; c++) Kout[c] = SB2 + SW2 * Tout[c];
      out.push(Kout);
    }
    return out;
  }

  function traceLK(g, K) {
    var n = g.n, s = 0;
    g.edges.forEach(function (e) { s += K[e[0] * n + e[0]] + K[e[1] * n + e[1]] - 2 * K[e[0] * n + e[1]]; });
    return s;
  }
  function trace(K, n) { var s = 0; for (var i = 0; i < n; i++) s += K[i * n + i]; return s; }

  /* Noise-free GP regression on the anchors (tiny jitter). Returns {mean, cov}. */
  function posterior(K, n, S, yS) {
    var m = S.length, jit = 1e-8 * trace(K, n) / n;
    var KSS = new Float64Array(m * m);
    for (var i = 0; i < m; i++) for (var j = 0; j < m; j++) KSS[i * m + j] = K[S[i] * n + S[j]] + (i === j ? jit : 0);
    var C = TG.cholesky(KSS, m), alpha = TG.cholSolve(C, m, yS), mean = new Float64Array(n), cov = new Float64Array(n * n);
    var Vs = []; // V[:, v] = KSS^{-1} K_S v
    for (var v = 0; v < n; v++) {
      var col = new Float64Array(m);
      for (var a = 0; a < m; a++) col[a] = K[S[a] * n + v];
      var mm = 0;
      for (var b = 0; b < m; b++) mm += col[b] * alpha[b];
      mean[v] = mm;
      Vs.push({ k: col, w: TG.cholSolve(C, m, col) });
    }
    for (var p = 0; p < n; p++) for (var q = 0; q <= p; q++) {
      var s = 0;
      for (var c = 0; c < m; c++) s += Vs[p].k[c] * Vs[q].w[c];
      cov[p * n + q] = cov[q * n + p] = K[p * n + q] - s;
    }
    return { mean: mean, cov: cov };
  }

  function sampleGP(mean, cov, n, rng, count) {
    var A = Float64Array.from(cov), jit = 1e-7 * Math.max(1e-12, trace(cov, n) / n), C = null;
    for (var t = 0; t < 8 && !C; t++) {
      for (var i = 0; i < n; i++) A[i * n + i] = cov[i * n + i] + jit;
      C = TG.cholesky(A, n);
      jit *= 10;
    }
    var out = [];
    for (var s = 0; s < count; s++) {
      var z = new Float64Array(n), f = new Float64Array(n);
      for (var a = 0; a < n; a++) z[a] = rng.normal();
      for (var r = 0; r < n; r++) {
        var v = mean ? mean[r] : 0;
        for (var c = 0; c <= r; c++) v += C[r * n + c] * z[c];
        f[r] = v;
      }
      out.push(f);
    }
    return out;
  }

  window.TinyGNNGP = { kernels: kernels, traceLK: traceLK, reluT: reluT, posterior: posterior, D: D, SW2: SW2, SB2: SB2, ANCHORS: ANCHORS }; // for tests

  U.mountAll('gcn-gp', function (host) {
    host.classList.add('tg-widget');
    host.textContent = '';
    var st = { kind: 'gcn', depth: 2, cond: false, seed: 1 };
    var g = TG.pathGraph(N), rx = TG.rng(2027), X = new Float64Array(N * D);
    for (var i = 0; i < X.length; i++) X[i] = rx.normal();
    var y = new Float64Array(N);
    for (var j = 0; j < N; j++) y[j] = target(j);
    var K = null, stats = null;

    U.el('div', { class: 'tg-title' }, host, 'A GCN before training: the infinite-width prior');
    U.el('p', { class: 'tg-sub' }, host,
      'As the hidden layers grow infinitely wide, a randomly initialised network becomes a Gaussian process. ' +
      'Its kernel can be computed exactly, layer by layer. Each GCN layer averages the kernel over neighbourhoods, so ' +
      'the functions a GCN can represent before any training are already smooth on the graph.');
    var controls = U.el('div', { class: 'tg-controls' }, host);
    var segKind = U.segmented(controls, 'Network', [{ value: 'mlp', label: 'MLP (no averaging)' }, { value: 'gcn', label: 'GCN' }],
      st.kind, function (v) { st.kind = v; draw(); });
    var depthOpts = [];
    for (var dd = 1; dd <= MAXDEPTH; dd++) depthOpts.push({ value: dd, label: String(dd) });
    var segDepth = U.segmented(controls, 'Layers', depthOpts, st.depth, function (v) { st.depth = v; draw(); });
    var segCond = U.segmented(controls, 'Show', [{ value: false, label: 'Prior' }, { value: true, label: 'Posterior given anchors' }],
      st.cond, function (v) { st.cond = v; draw(); });
    var bw = U.el('div', { class: 'tg-field' }, controls);
    U.el('span', { class: 'tg-field-label' }, bw, 'Samples');
    U.button(bw, 'New samples', function () { st.seed++; draw(); });

    var chart = U.el('div', { class: 'tg-chart' }, host);
    var W = 860, H = 250, ML = 46, MR = 12, T = 12, B = 34;
    var svg = U.scrollSvg(chart, { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Functions drawn from the Gaussian process on a path graph.' });
    var x = U.linear(0, N - 1, ML + 4, W - MR - 4), yS = U.linear(-3.5, 3.5, H - B, T);
    var gStatic = U.svg('g', null, svg), gDyn = U.svg('g', null, svg);
    [-2, 0, 2].forEach(function (v) {
      U.svg('line', { class: v === 0 ? 'tg-zero' : 'tg-grid', x1: ML, x2: W - MR, y1: yS(v), y2: yS(v) }, gStatic);
      U.svg('text', { x: ML - 8, y: yS(v) + 4, 'text-anchor': 'end' }, gStatic, String(v));
    });
    [0, 25, 50, 75, 99].forEach(function (v) { U.svg('text', { x: x(v), y: H - B + 18, 'text-anchor': 'middle' }, gStatic, String(v)); });
    U.svg('text', { class: 'tg-axis-label', x: (ML + W - MR) / 2, y: H - 2, 'text-anchor': 'middle' }, gStatic, 'node (position along the path)');

    var c2 = U.el('div', { class: 'tg-chart', style: 'margin-top:0.6rem' }, host);
    U.el('div', { class: 'tg-field-label' }, c2, 'Expected Dirichlet energy of a prior function, per unit variance: tr(LK) / tr(K)');
    var leg = U.el('div', { class: 'tg-legend' }, c2);
    [['mlp', 'MLP (no averaging)'], ['gcn', 'GCN']].forEach(function (l) {
      var it = U.el('span', { class: 'tg-legend-item' }, leg);
      U.el('span', { class: 'tg-key-line' }, it).style.borderTopColor = COLORS[l[0]];
      U.el('span', null, it, l[1]);
    });
    var W2 = 860, H2 = 170, svg2 = U.scrollSvg(c2, { viewBox: '0 0 ' + W2 + ' ' + H2, role: 'img', 'aria-label': 'Prior energy per unit variance against the number of layers.' });
    var tip2 = U.tooltip(c2);
    var tiles = U.el('div', { class: 'tg-tiles' }, host);
    function tile(label) {
      var t = U.el('div', { class: 'tg-tile' }, tiles);
      U.el('div', { class: 'tg-tile-label' }, t, label);
      return { value: U.el('div', { class: 'tg-tile-value' }, t, '–'), note: U.el('div', { class: 'tg-tile-note' }, t, '') };
    }
    var tE = tile('Prior energy per unit variance'), tV = tile('Posterior variance, summed over nodes');
    var note = U.el('div', { class: 'tg-note' }, host, '');

    function compute() {
      if (stats) return;
      stats = {};
      ['mlp', 'gcn'].forEach(function (kind) {
        var Ks = kernels(kind, g, X);
        // normalise every kernel to unit average variance, so prior samples are comparable
        Ks = Ks.map(function (Km) { var s = trace(Km, N) / N, o = new Float64Array(N * N); for (var a = 0; a < N * N; a++) o[a] = Km[a] / s; return o; });
        stats[kind] = {
          K: Ks,
          energy: Ks.map(function (Km) { return traceLK(g, Km) / trace(Km, N); }),
          post: Ks.map(function (Km) { return posterior(Km, N, ANCHORS, ANCHORS.map(function (s) { return y[s]; })); })
        };
        stats[kind].postVar = stats[kind].post.map(function (pp) { return trace(pp.cov, N); });
      });
    }

    function drawEnergy() {
      svg2.textContent = '';
      var ML2 = 50, MR2 = 110, T2 = 10, B2 = 28, hi = 0;
      ['mlp', 'gcn'].forEach(function (k) { stats[k].energy.forEach(function (e) { hi = Math.max(hi, e); }); });
      hi = Math.ceil(hi * 1.1 * 10) / 10;
      var sx = U.linear(1, MAXDEPTH, ML2, W2 - MR2), sy = U.linear(0, hi, H2 - B2, T2);
      U.ticks(0, hi, 4).forEach(function (v) {
        U.svg('line', { class: v === 0 ? 'tg-zero' : 'tg-grid', x1: ML2, x2: W2 - MR2, y1: sy(v), y2: sy(v) }, svg2);
        U.svg('text', { x: ML2 - 8, y: sy(v) + 4, 'text-anchor': 'end' }, svg2, U.fmt(v));
      });
      for (var dpt = 1; dpt <= MAXDEPTH; dpt++) U.svg('text', { x: sx(dpt), y: H2 - B2 + 18, 'text-anchor': 'middle' }, svg2, String(dpt));
      U.svg('text', { class: 'tg-axis-label', x: (ML2 + W2 - MR2) / 2, y: H2 - 1, 'text-anchor': 'middle' }, svg2, 'layers');
      U.svg('line', { class: 'tg-cross', x1: sx(st.depth), x2: sx(st.depth), y1: T2, y2: H2 - B2 }, svg2);
      ['mlp', 'gcn'].forEach(function (k) {
        var e = stats[k].energy, d = '';
        e.forEach(function (v, idx) { d += (idx ? 'L' : 'M') + sx(idx + 1) + ',' + sy(v); });
        U.svg('path', { d: d, fill: 'none', stroke: COLORS[k], 'stroke-width': 2, 'stroke-linejoin': 'round' }, svg2);
        e.forEach(function (v, idx) {
          var gg = U.svg('g', null, svg2);
          U.svg('circle', { cx: sx(idx + 1), cy: sy(v), r: 12, fill: 'transparent' }, gg);
          U.svg('circle', { cx: sx(idx + 1), cy: sy(v), r: idx + 1 === st.depth ? 5.5 : 3.5, fill: COLORS[k], stroke: '#fff', 'stroke-width': 2 }, gg);
          gg.addEventListener('pointerenter', function () {
            var pt = U.svgPoint(svg2, c2, W2, sx(idx + 1), sy(v));
            tip2.show(pt.x, pt.y, (k === 'gcn' ? 'GCN' : 'MLP') + ', ' + (idx + 1) + ' layer' + (idx ? 's' : ''), [{ key: 'energy per unit variance', value: U.fmt(v), color: COLORS[k] }]);
          });
          gg.addEventListener('pointerleave', tip2.hide);
        });
        U.svg('text', { x: sx(MAXDEPTH) + 10, y: sy(e[MAXDEPTH - 1]) + 4, style: 'fill:#1f2328' }, svg2, k === 'gcn' ? 'GCN' : 'MLP');
      });
    }

    function draw() {
      compute();
      segKind.set(st.kind); segDepth.set(st.depth); segCond.set(st.cond);
      var s = stats[st.kind], Kd = s.K[st.depth - 1], post = s.post[st.depth - 1], rng = TG.rng(st.seed * 101 + st.depth);
      gDyn.textContent = '';
      var color = COLORS[st.kind];
      if (st.cond) {
        // +- 2 sd band
        var up = '', dn = '';
        for (var i = 0; i < N; i++) {
          var sd = Math.sqrt(Math.max(0, post.cov[i * N + i]));
          up += (i ? 'L' : 'M') + x(i) + ',' + yS(Math.min(3.5, post.mean[i] + 2 * sd));
          dn = 'L' + x(i) + ',' + yS(Math.max(-3.5, post.mean[i] - 2 * sd)) + dn;
        }
        U.svg('path', { d: up + dn + 'Z', fill: color, 'fill-opacity': 0.1, stroke: 'none' }, gDyn);
      }
      var samples = st.cond ? sampleGP(post.mean, post.cov, N, rng, NSAMPLES) : sampleGP(null, Kd, N, rng, NSAMPLES);
      samples.forEach(function (f) {
        var d = '';
        for (var i2 = 0; i2 < N; i2++) d += (i2 ? 'L' : 'M') + x(i2).toFixed(1) + ',' + yS(Math.max(-3.5, Math.min(3.5, f[i2]))).toFixed(1);
        U.svg('path', { d: d, fill: 'none', stroke: color, 'stroke-width': 1.3, 'stroke-opacity': 0.75 }, gDyn);
      });
      if (st.cond) {
        ANCHORS.forEach(function (a) { U.anchorMark(gDyn, x(a), yS(y[a]), 6); });
      }
      drawEnergy();
      tE.value.textContent = U.fmt(s.energy[st.depth - 1]);
      tE.note.textContent = 'MLP at the same depth: ' + U.fmt(stats.mlp.energy[st.depth - 1]);
      tV.value.textContent = U.fmt(s.postVar[st.depth - 1]);
      tV.note.textContent = 'given the 12 anchors; MLP at the same depth: ' + U.fmt(stats.mlp.postVar[st.depth - 1]);
      var ratio = stats.mlp.energy[st.depth - 1] / stats.gcn.energy[st.depth - 1];
      note.textContent = (st.cond
        ? 'Conditioning on the anchors pins every function there; between them the GP keeps the uncertainty its prior allows. '
        : 'Each line is one function drawn from the prior: a network with random weights, infinitely wide. ') +
        'At ' + st.depth + ' layer' + (st.depth > 1 ? 's' : '') + ', a GCN prior function changes ' + U.fmt(ratio) +
        '× less across edges, per unit variance, than an MLP one, and the gap widens with depth: the smoothing that keeps the energy budget ρ small is there before any training.';
    }

    U.whenVisible(host, draw);
  });
})();
