/*
 * de-decomposition.js: "Where does an ensemble's gain come from?" A toy regression model of
 * a deep ensemble that separates the two things an ensemble adds over one member:
 *   (1) averaging the members' means (DE-A, DE-R keep only this), and
 *   (2) using their disagreement as epistemic variance (DE = DE-A + disagreement).
 * Mirrors the DE / DE-A / DE-R comparison of Section 5.1 of the paper. Toy numbers only.
 * Mount: <div data-widget="de-decomposition"></div>   Needs tg-ui.js (and tinygnn.js for the RNG).
 *
 * Model, for each test input t (T inputs, fixed random draws so sliders move smoothly):
 *   truth       y_t = s * z_t                                   (aleatoric noise, s = 1)
 *   difficulty  k_t = exp(kappa u_t - kappa^2 / 2)              (some inputs are harder)
 *   member m    mu_mt = k_t (tau_shared b_t + tau_member d_mt)  (shared + member-specific error)
 *               sigma^2_mt = s^2 exp(nu e_mt - nu^2 / 2)        (noisy variance head, mean s^2)
 * Gaussian NLL per input; likelihood ratio LR = exp(mean NLL_single - mean NLL_method).
 */
(function () {
  'use strict';
  var TG = window.TinyGNN, U = window.TGUI;
  if (!TG || !U) return;
  var T = 4000, MMAX = 20, L2P = Math.log(2 * Math.PI), Z90 = 1.6448536;
  var C = { member: '#eb6834', de: '#2a78d6', truth: '#1f2328', dea: '#1baf7a', der: '#8a8984' };

  var PRESETS = {
    vision: { label: 'Diverse members', tm: 0.6, ts: 0.3, kappa: 0.6, nu: 0.3, M: 5 },
    collapse: { label: 'Epistemic collapse', tm: 0.1, ts: 0.4, kappa: 0.6, nu: 0.3, M: 5 },
    shared: { label: 'Shared error only', tm: 0, ts: 0.5, kappa: 0.6, nu: 0.3, M: 5 }
  };

  // fixed random draws (common random numbers)
  var r = TG.rng(2026), draw = function (k) { var a = new Float64Array(k); for (var i = 0; i < k; i++) a[i] = r.normal(); return a; };
  var zy = draw(T), zb = draw(T), zu = draw(T), zd = draw(T * MMAX), ze = draw(T * MMAX);

  function nll(y, m, v) { return 0.5 * (L2P + Math.log(v) + (y - m) * (y - m) / v); }

  function simulate(p) {
    var M = p.M, s = 1, acc = { single: 0, de: 0, dea: 0, der: 0, epi: 0, ale: 0, covDE: 0, covS: 0 };
    var mus = new Float64Array(M), vs = new Float64Array(M);
    for (var t = 0; t < T; t++) {
      var k = Math.exp(p.kappa * zu[t] - p.kappa * p.kappa / 2), y = s * zy[t], mb = 0, va = 0;
      for (var m = 0; m < M; m++) {
        mus[m] = k * (p.ts * zb[t] + p.tm * zd[t * MMAX + m]);
        vs[m] = s * s * Math.exp(p.nu * ze[t * MMAX + m] - p.nu * p.nu / 2);
        mb += mus[m] / M; va += vs[m] / M;
      }
      var ep = 0;
      for (var m2 = 0; m2 < M; m2++) ep += (mus[m2] - mb) * (mus[m2] - mb) / M;
      if (ep < 1e-12 * va) ep = 0; // identical members: floating-point residue, not disagreement
      for (var m3 = 0; m3 < M; m3++) {
        acc.single += nll(y, mus[m3], vs[m3]) / M;
        acc.der += nll(y, mb, vs[m3]) / M;
        acc.covS += (Math.abs(y - mus[m3]) <= Z90 * Math.sqrt(vs[m3]) ? 1 : 0) / M;
      }
      acc.de += nll(y, mb, va + ep);
      acc.dea += nll(y, mb, va);
      acc.epi += ep; acc.ale += va;
      acc.covDE += Math.abs(y - mb) <= Z90 * Math.sqrt(va + ep) ? 1 : 0;
    }
    var f = function (x) { return x / T; };
    var gain = f(acc.single - acc.de);
    return {
      LR: { der: Math.exp(f(acc.single - acc.der)), dea: Math.exp(f(acc.single - acc.dea)), de: Math.exp(gain) },
      epiAle: acc.epi / acc.ale,
      shareDisagreement: gain > 1e-9 ? f(acc.dea - acc.de) / gain : NaN,
      covDE: f(acc.covDE), covSingle: f(acc.covS)
    };
  }

  window.TinyGNNToy = { simulate: simulate, PRESETS: PRESETS }; // for tests

  U.mountAll('de-decomposition', function (host) {
    host.classList.add('tg-widget');
    host.textContent = '';
    var p = Object.assign({}, PRESETS.collapse), presetKey = 'collapse';

    U.el('div', { class: 'tg-title' }, host, 'Where does an ensemble’s gain come from?');
    U.el('p', { class: 'tg-sub' }, host,
      'A toy regression ensemble. Each member’s error is part shared with every other member and part its own; only ' +
      'the second part makes members disagree. Compare the full ensemble (DE) with the ensemble mean plus the members’ ' +
      'average predicted variance (DE-A) or one member’s variance (DE-R), as in Section 5.1 of the paper.');

    var controls = U.el('div', { class: 'tg-controls' }, host);
    var seg = U.segmented(controls, 'Preset', Object.keys(PRESETS).map(function (k) { return { value: k, label: PRESETS[k].label }; }),
      presetKey, function (v) { presetKey = v; p = Object.assign({}, PRESETS[v]); syncSliders(); update(); });

    var sliders = U.el('div', { style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0.5rem 1.2rem;margin-bottom:0.6rem' }, host);
    var defs = [
      { key: 'tm', label: 'Member-specific error (diversity)', min: 0, max: 1.2, step: 0.01 },
      { key: 'ts', label: 'Error shared by all members', min: 0, max: 1.2, step: 0.01 },
      { key: 'kappa', label: 'Spread of input difficulty', min: 0, max: 1.2, step: 0.01 },
      { key: 'nu', label: 'Noise in each variance head', min: 0, max: 1, step: 0.01 },
      { key: 'M', label: 'Members', min: 2, max: 20, step: 1 }
    ];
    var inputs = {};
    defs.forEach(function (d) {
      var id = 'tgde-' + d.key + '-' + Math.random().toString(36).slice(2, 7);
      var wrap = U.el('div', { class: 'tg-field' }, sliders);
      var lab = U.el('label', { for: id, class: 'tg-field-label', style: 'display:flex;justify-content:space-between;text-transform:none;letter-spacing:0;font-size:0.82rem;color:var(--tg-text-2)' }, wrap);
      U.el('span', null, lab, d.label);
      var val = U.el('span', { style: 'font-weight:600;color:var(--tg-text);font-variant-numeric:tabular-nums' }, lab);
      var inp = U.el('input', { id: id, type: 'range', min: d.min, max: d.max, step: d.step, style: 'width:100%;accent-color:#2a78d6' }, wrap);
      inp.addEventListener('input', function () { p[d.key] = parseFloat(inp.value); presetKey = null; seg.set(null); val.textContent = fmtVal(d.key, p[d.key]); update(); });
      inputs[d.key] = { inp: inp, val: val };
    });
    function fmtVal(k, v) { return k === 'M' ? String(v) : v.toFixed(2); }
    function syncSliders() { defs.forEach(function (d) { inputs[d.key].inp.value = p[d.key]; inputs[d.key].val.textContent = fmtVal(d.key, p[d.key]); }); }

    // chart 1: a dozen test inputs
    var c1 = U.el('div', { class: 'tg-chart' }, host);
    U.el('div', { class: 'tg-field-label' }, c1, 'Twelve test inputs, easiest to hardest');
    var leg1 = U.el('div', { class: 'tg-legend' }, c1);
    [['dot', C.member, 'member means'], ['line', C.de, 'ensemble 90% interval (aleatoric + epistemic)'], ['x', C.truth, 'observed value']].forEach(function (l) {
      var it = U.el('span', { class: 'tg-legend-item' }, leg1);
      var k = U.el('span', { class: l[0] === 'dot' ? 'tg-key-dot' : 'tg-key-line' }, it);
      if (l[0] === 'dot') k.style.background = l[1]; else if (l[0] === 'line') { k.style.borderTopColor = l[1]; k.style.borderTopWidth = '4px'; }
      else { k.textContent = '×'; k.style.border = '0'; k.style.width = 'auto'; k.style.fontWeight = '700'; }
      U.el('span', null, it, l[2]);
    });
    var W1 = 860, H1 = 220, svg1 = U.scrollSvg(c1, { viewBox: '0 0 ' + W1 + ' ' + H1, role: 'img', 'aria-label': 'Member predictions, ensemble intervals and observed values for twelve test inputs.' });
    var tip1 = U.tooltip(c1);

    // chart 2: likelihood ratios
    var c2 = U.el('div', { class: 'tg-chart', style: 'margin-top:0.8rem' }, host);
    U.el('div', { class: 'tg-field-label' }, c2, 'Likelihood ratio over a single member (log scale)');
    var W2 = 860, H2 = 150, svg2 = U.scrollSvg(c2, { viewBox: '0 0 ' + W2 + ' ' + H2, role: 'img', 'aria-label': 'Likelihood ratios of DE-R, DE-A and DE over a single member.' });
    var tip2 = U.tooltip(c2);

    var tiles = U.el('div', { class: 'tg-tiles' }, host);
    function tile(label) {
      var t = U.el('div', { class: 'tg-tile' }, tiles);
      U.el('div', { class: 'tg-tile-label' }, t, label);
      return { value: U.el('div', { class: 'tg-tile-value' }, t, '–'), note: U.el('div', { class: 'tg-tile-note' }, t, '') };
    }
    var tRatio = tile('Epistemic / aleatoric variance'), tShare = tile('Share of the DE gain from disagreement'), tCov = tile('Coverage of the 90% interval');
    var note = U.el('div', { class: 'tg-note' }, host, '');

    /* ---------------- drawing */
    function drawInputs() {
      svg1.textContent = '';
      // 12 inputs at difficulty quantiles, ordered easiest -> hardest
      var idx = [];
      for (var t = 0; t < T; t++) idx.push(t);
      idx.sort(function (a, b) { return zu[a] - zu[b]; });
      var pick = [];
      for (var j = 0; j < 12; j++) pick.push(idx[Math.floor((j + 0.5) * T / 12)]);
      var rows = pick.map(function (t) {
        var k = Math.exp(p.kappa * zu[t] - p.kappa * p.kappa / 2), mus = [], mb = 0, va = 0;
        for (var m = 0; m < p.M; m++) {
          var mu = k * (p.ts * zb[t] + p.tm * zd[t * MMAX + m]);
          mus.push(mu); mb += mu / p.M; va += Math.exp(p.nu * ze[t * MMAX + m] - p.nu * p.nu / 2) / p.M;
        }
        var ep = 0;
        mus.forEach(function (mu) { ep += (mu - mb) * (mu - mb) / p.M; });
        if (ep < 1e-12 * va) ep = 0;
        return { y: zy[t], mus: mus, mb: mb, sd: Math.sqrt(va + ep), epi: ep, ale: va };
      });
      var ext = 3;
      rows.forEach(function (rw) { ext = Math.max(ext, Math.abs(rw.y), Math.abs(rw.mb) + Z90 * rw.sd); rw.mus.forEach(function (m) { ext = Math.max(ext, Math.abs(m)); }); });
      ext = Math.min(ext, 8);
      var ML = 40, yS = U.linear(-ext, ext, H1 - 10, 10), band = (W1 - ML - 10) / 12;
      U.ticks(-ext, ext, 4).forEach(function (v) {
        U.svg('line', { class: v === 0 ? 'tg-zero' : 'tg-grid', x1: ML, x2: W1 - 10, y1: yS(v), y2: yS(v) }, svg1);
        U.svg('text', { x: ML - 8, y: yS(v) + 4, 'text-anchor': 'end' }, svg1, String(v));
      });
      rows.forEach(function (rw, j) {
        var cx = ML + band * (j + 0.5), g = U.svg('g', null, svg1);
        U.svg('rect', { x: cx - band / 2, y: 0, width: band, height: H1, fill: 'transparent' }, g);
        var lo = Math.max(-ext, rw.mb - Z90 * rw.sd), hi = Math.min(ext, rw.mb + Z90 * rw.sd);
        U.svg('rect', { x: cx - 4, y: yS(hi), width: 8, height: Math.max(1, yS(lo) - yS(hi)), rx: 4, fill: C.de, 'fill-opacity': 0.25 }, g);
        rw.mus.forEach(function (m, q) {
          U.svg('circle', { cx: cx + (q - (rw.mus.length - 1) / 2) * Math.min(3, 30 / rw.mus.length), cy: yS(Math.max(-ext, Math.min(ext, m))), r: 3.5, fill: C.member, stroke: '#fff', 'stroke-width': 1 }, g);
        });
        var yy = yS(Math.max(-ext, Math.min(ext, rw.y)));
        U.svg('path', { d: 'M' + (cx - 6) + ',' + (yy - 6) + 'L' + (cx + 6) + ',' + (yy + 6) + 'M' + (cx - 6) + ',' + (yy + 6) + 'L' + (cx + 6) + ',' + (yy - 6), stroke: C.truth, 'stroke-width': 2 }, g);
        g.addEventListener('pointerenter', function () {
          var pt = U.svgPoint(svg1, c1, W1, cx, yS(rw.mb));
          tip1.show(pt.x, pt.y, 'test input ' + (j + 1) + ' of 12', [
            { key: 'observed', value: U.fmt(rw.y), color: C.truth },
            { key: 'ensemble mean', value: U.fmt(rw.mb), color: C.de },
            { key: 'epistemic sd', value: U.fmt(Math.sqrt(rw.epi)) },
            { key: 'aleatoric sd', value: U.fmt(Math.sqrt(rw.ale)) }
          ]);
        });
        g.addEventListener('pointerleave', tip1.hide);
      });
    }

    function drawRatios(res) {
      svg2.textContent = '';
      var rows = [
        { key: 'DE-R', long: 'ensemble mean + one member’s variance (averaged over members)', v: res.LR.der, color: C.der },
        { key: 'DE-A', long: 'ensemble mean + average member variance (no disagreement)', v: res.LR.dea, color: C.dea },
        { key: 'DE', long: 'full ensemble: average variance + disagreement', v: res.LR.de, color: C.de }
      ];
      var hi = Math.max(1.6, rows.reduce(function (m, r) { return Math.max(m, r.v); }, 0) * 1.1);
      var ML = 60, MR = 20, sx = U.log(0.95, hi, ML, W2 - MR), top = 18, rowH = 30;
      // reference band from the paper and reference ticks
      U.svg('rect', { x: sx(1.0), y: top - 10, width: sx(1.14) - sx(1.0), height: rowH * 3 + 4, fill: '#f0efec' }, svg2);
      U.svg('text', { x: sx(1.0) + 4, y: top + rowH * 3 + 8, class: 'tg-axis-label' }, svg2, 'graph ensembles in the paper: 1.00–1.14');
      var ticks = hi < 20 ? [1, 1.2, 1.5, 2, 3, 5, 10] : [1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9];
      ticks.filter(function (v) { return v <= hi; }).forEach(function (v) {
        U.svg('line', { class: v === 1 ? 'tg-zero' : 'tg-grid', x1: sx(v), x2: sx(v), y1: top - 10, y2: top + rowH * 3 - 6 }, svg2);
        U.svg('text', { x: sx(v), y: H2 - 6, 'text-anchor': 'middle', class: 'tg-axis-label' }, svg2, v === 1 ? '1 (single member)' : v === 1.2 ? '1.2 (vision ref.)' : U.fmt(v));
      });
      rows.forEach(function (r, j) {
        var cy = top + rowH * j + 6, g = U.svg('g', { tabindex: 0, role: 'img', 'aria-label': r.key + ' likelihood ratio ' + U.fmt(r.v) }, svg2);
        U.svg('rect', { x: 0, y: cy - rowH / 2, width: W2, height: rowH, fill: 'transparent' }, g);
        U.svg('text', { x: ML - 10, y: cy + 4, 'text-anchor': 'end', style: 'fill:#1f2328;font-weight:600' }, g, r.key);
        U.svg('line', { x1: sx(1), x2: sx(Math.max(0.95, r.v)), y1: cy, y2: cy, stroke: r.color, 'stroke-width': 2 }, g);
        U.svg('circle', { cx: sx(Math.max(0.95, r.v)), cy: cy, r: 6, fill: r.color, stroke: '#fff', 'stroke-width': 2 }, g);
        var lab = U.fmt(r.v), right = sx(Math.max(0.95, r.v)) + 10 + 7.5 * lab.length > W2 - 4; // keep the label inside the chart
        U.svg('text', { x: sx(Math.max(0.95, r.v)) + (right ? -10 : 10), y: right ? cy - 9 : cy + 4, 'text-anchor': right ? 'end' : 'start' }, g, lab);
        function show() { var pt = U.svgPoint(svg2, c2, W2, sx(r.v), cy); tip2.show(pt.x, pt.y, r.key, [{ key: r.long, value: U.fmt(r.v) }]); }
        g.addEventListener('pointerenter', show); g.addEventListener('focus', show);
        g.addEventListener('pointerleave', tip2.hide); g.addEventListener('blur', tip2.hide);
      });
    }

    function update() {
      var res = simulate(p);
      drawInputs();
      drawRatios(res);
      tRatio.value.textContent = U.fmt(res.epiAle);
      tRatio.note.textContent = 'paper, graphs: 10⁻² to 10⁻¹ · vision (Kendall & Gal): about 5';
      var splittable = isFinite(res.shareDisagreement) && res.LR.de > 1.01;
      tShare.value.textContent = splittable ? Math.round(100 * res.shareDisagreement) + '%' : '–';
      tShare.note.textContent = splittable ? 'the rest comes from averaging the means (DE-A)' : 'too little gain to split';
      tCov.value.textContent = Math.round(100 * res.covDE) + '%';
      tCov.note.textContent = 'DE; a single member: ' + Math.round(100 * res.covSingle) + '% (90% if calibrated)';
      var s = 'The full ensemble gives the observations ' + U.fmt(res.LR.de) + '× the likelihood that a single member gives them; ' +
        'the ensemble mean with the members’ average variance (DE-A) already gets ' + U.fmt(res.LR.dea) + '×. ';
      if (res.epiAle === 0) {
        s += 'The members do not disagree at all: their means are identical, so whatever the ensemble gains comes only from ' +
          'averaging their noisy variance heads. ';
      } else if (res.epiAle < 0.05) {
        s += 'The members barely disagree (epistemic/aleatoric ' + U.fmt(res.epiAle) + '), so there is little noise to average out and ' +
          'little disagreement to report: the ensemble acts as a smoother, as the paper finds for GNNs. ';
      } else {
        s += 'Because the members make different errors, averaging removes part of each member’s error, and their disagreement, ' +
          'larger on harder inputs, widens the intervals where the ensemble is likely to be wrong. ';
      }
      if (res.covDE < 0.87) s += 'The error all members share never shows up as uncertainty: the 90% intervals cover only ' + Math.round(100 * res.covDE) + '% of the observations. ';
      note.textContent = s + 'Toy model: the numbers illustrate the mechanism; they are not results from the paper.';
    }

    syncSliders();
    U.whenVisible(host, update);
  });
})();
