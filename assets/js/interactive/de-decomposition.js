/*
 * de-decomposition.js: "Where does an ensemble's gain come from?" A toy regression model of a deep
 * ensemble that splits the ensemble's gain over one member into three steps, as in the DE / DE-A / DE-R
 * comparison of the paper (Section 5.1):
 *   (1) averaging the members' means            one member -> DE-R  (ensemble mean + one member's variance)
 *   (2) averaging the members' variances        DE-R -> DE-A        (ensemble mean + aleatoric variance)
 *   (3) adding the members' disagreement        DE-A -> DE          (ensemble mean + aleatoric + epistemic)
 * DE-R and DE-A contain no epistemic variance; the epistemic term enters only in step 3.
 * Toy numbers only. Mount: <div data-widget="de-decomposition"></div>. Needs tg-ui.js and tinygnn.js (RNG).
 *
 * The figure opens as a guided tour in which each step changes exactly one setting (the changed control is
 * highlighted and the previous values stay visible as gray marks), then hands over to free exploration.
 *
 * Model, for each test input t (T inputs, fixed random draws so that the sliders move smoothly):
 *   truth       y_t = z_t                                     (true mean 0, noise sd 1)
 *   difficulty  k_t = exp(kappa u_t - kappa^2 / 2)            (some inputs are harder)
 *   member m    mu_mt = tau k_t (sqrt(c) b_t + sqrt(1-c) d_mt)
 *                 c = share of each member's error variance that all members share; a single member's
 *                 error, tau k_t times a standard normal, has the same distribution for every c
 *               sigma^2_mt = (1 + gamma tau^2 k_t^2) exp(nu e_mt - nu^2 / 2)
 *                 gamma = share of its member's expected squared error that the variance head reports
 *                 on top of the noise; nu = noise of the variance head (its mean is not changed by nu)
 * Gaussian NLL per input; likelihood ratio LR = exp(mean NLL of one member - mean NLL of the method).
 */
(function () {
  'use strict';
  var TG = window.TinyGNN, U = window.TGUI;
  if (!TG || !U) return;
  var T = 4000, MMAX = 20, L2P = Math.log(2 * Math.PI), Z90 = 1.6448536;
  // one colour per step, used for the same quantity everywhere: aqua = averaging the means,
  // blue = averaging the variances / aleatoric, orange = disagreement / epistemic
  var C = { means: '#1baf7a', ale: '#2a78d6', epi: '#eb6834', member: '#8a8984', ink: '#1f2328', ghost: '#8a8984' };

  var BASE = { c: 0.5, gamma: 0, tau: 0.8, kappa: 0.6, nu: 0.2, M: 5 };
  var STEPS = [
    { title: 'Members that disagree', short: 'Members disagree', set: {} },
    { title: 'Errors shared by the members', short: 'Errors shared', set: { c: 0.9 } },
    { title: 'Heads that expect their own error', short: 'Heads expect own error', set: { gamma: 1 } },
    { title: 'Identical members', short: 'Identical members', set: { c: 1 } }
  ];
  function stepState(i) {
    var p = Object.assign({}, BASE);
    for (var j = 1; j <= i; j++) Object.assign(p, STEPS[j].set);
    return p;
  }

  var PARAMS = [
    { key: 'c', sym: 'c', label: 'Error shared by all members', min: 0, max: 1, step: 0.01,
      hint: '0: each member errs on its own · 1: all members make the same error. One member’s error has the same spread at every c.' },
    { key: 'gamma', sym: 'γ', label: 'Own error the variance heads expect', min: 0, max: 1, step: 0.01,
      hint: '0: heads report only the noise (overconfident) · 1: they also expect their member’s full error.' },
    { key: 'tau', sym: 'τ', label: 'Size of each member’s error', min: 0, max: 1.5, step: 0.01, more: true },
    { key: 'kappa', sym: 'κ', label: 'Spread of input difficulty', min: 0, max: 1, step: 0.01, more: true },
    { key: 'nu', sym: 'ν', label: 'Noise in each variance head', min: 0, max: 0.6, step: 0.01, more: true },
    { key: 'M', sym: 'M', label: 'Members', min: 2, max: 20, step: 1, more: true }
  ];
  var PBYKEY = {};
  PARAMS.forEach(function (d) { PBYKEY[d.key] = d; });

  // fixed random draws (common random numbers); the order of the draws is part of the model
  var r = TG.rng(2026), draw = function (k) { var a = new Float64Array(k); for (var i = 0; i < k; i++) a[i] = r.normal(); return a; };
  var zy = draw(T), zb = draw(T), zu = draw(T), zd = draw(T * MMAX), ze = draw(T * MMAX);

  function nll(y, m, v) { return 0.5 * (L2P + Math.log(v) + (y - m) * (y - m) / v); }

  /* Means and variances of the M members for input t. */
  function members(p, t, mus, vs) {
    var k = Math.exp(p.kappa * zu[t] - p.kappa * p.kappa / 2), a = p.tau * k * Math.sqrt(p.c), b = p.tau * k * Math.sqrt(1 - p.c);
    var head = 1 + p.gamma * p.tau * p.tau * k * k, mb = 0, va = 0;
    for (var m = 0; m < p.M; m++) {
      mus[m] = a * zb[t] + b * zd[t * MMAX + m];
      vs[m] = head * Math.exp(p.nu * ze[t * MMAX + m] - p.nu * p.nu / 2);
      mb += mus[m] / p.M; va += vs[m] / p.M;
    }
    var ep = 0;
    for (var m2 = 0; m2 < p.M; m2++) ep += (mus[m2] - mb) * (mus[m2] - mb) / p.M;
    if (ep < 1e-12 * va) ep = 0; // identical members: floating-point residue, not disagreement
    return { mb: mb, ale: va, epi: ep };
  }

  function simulate(p) {
    var M = p.M, acc = { single: 0, der: 0, dea: 0, de: 0, epi: 0, ale: 0, cS: 0, cR: 0, cA: 0, cD: 0 };
    var mus = new Float64Array(M), vs = new Float64Array(M);
    for (var t = 0; t < T; t++) {
      var y = zy[t], e = members(p, t, mus, vs);
      for (var m = 0; m < M; m++) {
        acc.single += nll(y, mus[m], vs[m]) / M;
        acc.der += nll(y, e.mb, vs[m]) / M;
        acc.cS += (Math.abs(y - mus[m]) <= Z90 * Math.sqrt(vs[m]) ? 1 : 0) / M;
        acc.cR += (Math.abs(y - e.mb) <= Z90 * Math.sqrt(vs[m]) ? 1 : 0) / M;
      }
      acc.dea += nll(y, e.mb, e.ale);
      acc.de += nll(y, e.mb, e.ale + e.epi);
      acc.epi += e.epi; acc.ale += e.ale;
      acc.cA += Math.abs(y - e.mb) <= Z90 * Math.sqrt(e.ale) ? 1 : 0;
      acc.cD += Math.abs(y - e.mb) <= Z90 * Math.sqrt(e.ale + e.epi) ? 1 : 0;
    }
    var n = { single: acc.single / T, der: acc.der / T, dea: acc.dea / T, de: acc.de / T };
    return {
      nll: n,
      LR: { der: Math.exp(n.single - n.der), dea: Math.exp(n.single - n.dea), de: Math.exp(n.single - n.de) },
      step: { means: Math.exp(n.single - n.der), variances: Math.exp(n.der - n.dea), disagreement: Math.exp(n.dea - n.de) },
      epiAle: acc.epi / acc.ale,
      cov: { single: acc.cS / T, der: acc.cR / T, dea: acc.cA / T, de: acc.cD / T }
    };
  }

  window.TinyGNNToy = { simulate: simulate, BASE: BASE, STEPS: STEPS, stepState: stepState, PARAMS: PARAMS }; // for tests

  /* ------------------------------------------------------------------------------------------- texts */
  var f3 = function (x) { return x.toFixed(3); };          // likelihood ratios, NLL in the table
  var f2 = function (x) { return x.toFixed(2); };          // NLL in prose and tiles
  var x3 = function (x) { return '×' + x.toFixed(3); };    // step factors
  var pct = function (x) { return Math.round(100 * x) + '%'; };
  function fmtVal(k, v) { return k === 'M' ? String(v) : v.toFixed(2); }

  /* Caption of tour step i: what changed, what it means, what to look at. res / prev: results now / before. */
  function caption(i, res, prev) {
    var s = res.step, q = prev && prev.step;
    if (i === 0) return {
      what: 'Half of each member’s error is shared by all members and half is its own (c = 0.50), so the member ' +
        'means scatter around a common offset. The variance heads report only the noise (γ = 0): every member is overconfident.',
      look: 'All three steps raise the likelihood: averaging the means ' + x3(s.means) + ' (the members’ own errors partly cancel), ' +
        'averaging the variances ' + x3(s.variances) + ', adding the disagreement ' + x3(s.disagreement) + '.'
    };
    if (i === 1) return {
      what: 'Now 90% of each member’s error is made by all members. One member is as good as before: its error has the same ' +
        'size, only less of it is its own (one-member NLL ' + f2(prev.nll.single) + ' → ' + f2(res.nll.single) + ').',
      look: 'Averaging the means gains much less (' + x3(q.means) + ' → ' + x3(s.means) + '): a shared error cannot cancel. ' +
        'The disagreement step shrinks far less (' + x3(q.disagreement) + ' → ' + x3(s.disagreement) + '), although the epistemic ' +
        'variance is ' + U.fmt(prev.epiAle / res.epiAle, 2) + ' times smaller, so its share of the gain grows.',
      why: 'These heads expect none of their member’s error, so the ensemble’s variance is too small, the more so now that the ' +
        'shared error no longer averages away: even a small spread fills part of the gap. Step 3 removes this. Meanwhile the shared ' +
        'error itself never shows up as disagreement: the DE’s 90% interval covers only ' + pct(res.cov.de) + ' of the observations.'
    };
    if (i === 2) return {
      what: 'Each variance head now reports the noise plus the full expected size of its member’s own error. This changes the ' +
        'members themselves: one member gets better (NLL ' + f2(prev.nll.single) + ' → ' + f2(res.nll.single) + '), and every ' +
        'likelihood ratio is now measured from this better baseline.',
      look: 'Adding the disagreement no longer helps (' + x3(s.disagreement) + '). DE-A does as well as the full DE, and DE-R ' +
        'gets ' + pct(Math.log(res.LR.der) / Math.log(res.LR.de)) + ' of the DE’s gain. This resembles what the paper reports for ' +
        'graph ensembles: an epistemic/aleatoric ratio of ' + U.fmt(res.epiAle) + ' (paper: 10⁻² to 10⁻¹), a likelihood ratio of ' +
        f3(res.LR.de) + ' (paper: 1.00 to 1.14), and almost nothing from the disagreement (paper: at most a few percent of the ' +
        'gain, except on Chameleon).',
      why: 'The heads already expect each member’s whole error, which is larger than the error left in the ensemble mean, so ' +
        'extra variance only widens intervals that are already wide enough: DE-A’s 90% interval alone covers ' + pct(res.cov.dea) + ' of ' +
        'the observations.'
    };
    return {
      what: 'All members now make exactly the same error: their means coincide, so the ensemble mean is any one member’s mean ' +
        'and there is no disagreement at all (epistemic variance 0).',
      look: 'Steps 1 and 3 vanish (×1): DE-R is exactly one member, and the DE equals DE-A. The only gain left is step 2, ' +
        'averaging the members’ noisy variance heads (' + x3(s.variances) + ').'
    };
  }

  var EXPLORE_TEXT = {
    what: 'Move any slider; dashed gray marks show the values before your last change. “More settings” holds the size of the ' +
      'errors, the spread of difficulty, the noise of the heads and the number of members.',
    look: 'With the other settings as in the tour, set γ = 0 and slide c from 0 to 1: step 3 (the disagreement) rises, peaks and ' +
      'falls, and at c = 0 it is below ×1, because the disagreement then adds more variance than the error left in the ensemble ' +
      'mean. Then set γ = 1: step 3 stays at or below ×1 for every c.'
  };

  /* --------------------------------------------------------------------------------------------- UI */
  U.mountAll('de-decomposition', function (host) {
    host.classList.add('tg-widget');
    host.textContent = '';
    var uid = Math.random().toString(36).slice(2, 7);
    var p = stepState(0), mode = 0, committed = Object.assign({}, p), ghost = null, ghostRes = null, dragging = false, lastChanged = [];

    U.el('div', { class: 'tg-title' }, host, 'Where does an ensemble’s gain come from?');
    U.el('p', { class: 'tg-sub' }, host,
      'A toy regression ensemble. Compared with one member, an ensemble changes three things: it averages the means, it ' +
      'averages the variances, and it adds the members’ disagreement. The chart measures each step separately, as Section 5.1 ' +
      'of the paper does. Follow the four steps of the tour, each of which changes one setting, then explore.');

    /* stepper */
    var nav = U.el('div', { class: 'tg-stepper' }, host);
    var stepList = U.el('ol', { class: 'tg-steps', 'aria-label': 'Guided tour' }, nav);
    var stepBtns = STEPS.map(function (st, i) {
      var li = U.el('li', null, stepList);
      var b = U.el('button', { type: 'button', class: 'tg-step-btn' }, li);
      U.el('span', { class: 'tg-step-num' }, b, String(i + 1));
      U.el('span', null, b, st.short);
      b.addEventListener('click', function () { goStep(i); });
      return b;
    });
    var liX = U.el('li', null, stepList);
    var exploreBtn = U.el('button', { type: 'button', class: 'tg-step-btn' }, liX);
    U.el('span', { class: 'tg-step-num' }, exploreBtn, '↗');
    U.el('span', null, exploreBtn, 'Explore');
    exploreBtn.addEventListener('click', function () { if (mode !== 'explore') { mode = 'explore'; render(); } });
    var card = U.el('div', { class: 'tg-stepcard' }, host);
    var cardText = U.el('div', { 'aria-live': 'polite' }, card);
    var cardHead = U.el('div', { class: 'tg-stepcard-head' }, cardText);
    var cardTitle = U.el('span', { class: 'tg-stepcard-title' }, cardHead);
    var cardChange = U.el('span', { class: 'tg-chip' }, cardHead);
    var cardWhat = U.el('p', null, cardText);
    var cardLook = U.el('p', null, cardText);
    var cardWhy = U.el('p', null, cardText);
    var navBtns = U.el('div', { class: 'tg-btn-row tg-step-nav' }, card);
    var backBtn = U.button(navBtns, '← Back', function () { goStep(mode === 'explore' ? STEPS.length - 1 : mode - 1); });
    var nextBtn = U.button(navBtns, 'Next →', function () {
      if (mode === STEPS.length - 1) { mode = 'explore'; render(); } else goStep(mode + 1);
    }, 'tg-primary');


    /* controls: two primary sliders, the rest behind "More settings" (progressive disclosure) */
    var ctl = U.el('div', { class: 'tg-sliders' }, host);
    var more = U.el('details', { class: 'tg-more' }, host);
    U.el('summary', null, more, 'More settings (error size, difficulty, head noise, members)');
    var ctlMore = U.el('div', { class: 'tg-sliders' }, more);
    var fields = {};
    PARAMS.forEach(function (d) {
      var id = 'tgde-' + d.key + '-' + uid;
      var wrap = U.el('div', { class: 'tg-field tg-slider' }, d.more ? ctlMore : ctl);
      var lab = U.el('label', { for: id, class: 'tg-slider-label' }, wrap);
      U.el('span', null, lab, d.label + ' (' + d.sym + ')');
      var val = U.el('span', { class: 'tg-slider-val' }, lab);
      var inp = U.el('input', { id: id, type: 'range', min: d.min, max: d.max, step: d.step }, wrap);
      if (d.hint) U.el('span', { class: 'tg-hint' }, wrap, d.hint);
      inp.addEventListener('input', function () {
        if (!dragging) { setGhost(committed); dragging = true; }
        p[d.key] = parseFloat(inp.value);
        mode = 'explore';
        lastChanged = changedKeys(ghost, p);
        render();
      });
      inp.addEventListener('change', function () { committed = Object.assign({}, p); dragging = false; });
      fields[d.key] = { wrap: wrap, inp: inp, val: val };
    });
    var resetRow = U.el('div', { class: 'tg-btn-row', style: 'margin:0.2rem 0 0.4rem' }, host);
    U.button(resetRow, 'Restart the tour', function () { more.open = false; goStep(0); });

    function setGhost(state) { ghost = state ? Object.assign({}, state) : null; ghostRes = ghost ? simulate(ghost) : null; }
    function changedKeys(a, b) { return a ? PARAMS.map(function (d) { return d.key; }).filter(function (k) { return a[k] !== b[k]; }) : []; }
    function setStep(i) {
      mode = i; p = stepState(i); committed = Object.assign({}, p); dragging = false;
      setGhost(i > 0 ? stepState(i - 1) : null);
      lastChanged = changedKeys(ghost, p);
    }
    function goStep(i) { setStep(i); render(); }

    /* chart 1: the three steps as a waterfall of likelihood ratios */
    var c2 = U.el('div', { class: 'tg-chart', style: 'margin-top:0.6rem' }, host);
    U.el('div', { class: 'tg-field-label' }, c2, 'Likelihood over one member, one step at a time (log scale)');
    var leg2 = U.el('div', { class: 'tg-legend' }, c2);
    [[C.means, 'step 1: averaging the means'], [C.ale, 'step 2: averaging the variances (aleatoric)'],
      [C.epi, 'step 3: adding the disagreement (epistemic)']].forEach(function (l) {
      var it = U.el('span', { class: 'tg-legend-item' }, leg2);
      U.el('span', { class: 'tg-key-bar' }, it).style.background = l[0];
      U.el('span', null, it, l[1]);
    });
    var ghostKey = U.el('span', { class: 'tg-legend-item' }, leg2);
    U.el('span', { class: 'tg-key-ghost' }, ghostKey);
    U.el('span', null, ghostKey, 'before the last change');
    var W2 = 860, svg2 = U.scrollSvg(c2, { viewBox: '0 0 ' + W2 + ' 230', role: 'img', style: 'min-width:720px',
      'aria-label': 'Likelihood ratio over one member after each step: DE-R, DE-A and the full ensemble.' });
    var tip2 = U.tooltip(c2);

    var key = U.el('div', { class: 'tg-note tg-keynote' }, host);
    U.el('strong', null, key, 'What the rows contain. ');
    key.appendChild(document.createTextNode(
      'All rows after the first use the ensemble mean and differ only in the variance: DE-R uses one member’s variance, DE-A ' +
      'the average of the members’ variances (the aleatoric term), and the DE adds their disagreement (the epistemic term). ' +
      'DE-R and DE-A therefore contain no epistemic variance: they meet the epistemic/aleatoric split only through its ' +
      'aleatoric part, and the epistemic term enters only in step 3. When they come close to the DE, that says the ' +
      'disagreement adds little, not that they measure epistemic uncertainty.'));

    var tiles = U.el('div', { class: 'tg-tiles' }, host);
    function tile(label) {
      var t = U.el('div', { class: 'tg-tile' }, tiles);
      U.el('div', { class: 'tg-tile-label' }, t, label);
      return { value: U.el('div', { class: 'tg-tile-value' }, t, '–'), note: U.el('div', { class: 'tg-tile-note' }, t, '') };
    }
    var tNll = tile('NLL of one member (the baseline)'), tRatio = tile('Epistemic / aleatoric variance'), tCov = tile('Coverage of the DE’s 90% interval');

    /* chart 2: twelve test inputs */
    var c1 = U.el('div', { class: 'tg-chart', style: 'margin-top:1rem' }, host);
    U.el('div', { class: 'tg-field-label' }, c1, 'Twelve test inputs, easiest to hardest');
    var leg1 = U.el('div', { class: 'tg-legend' }, c1);
    [['dot', C.member, 'member means'], ['tick', C.ink, 'ensemble mean'], ['bar', C.ale, '90% interval from the aleatoric variance (DE-A)'],
      ['bar', C.epi, 'extra width from the disagreement (DE)'], ['x', C.ink, 'observed value'], ['dash', C.member, 'true mean']].forEach(function (l) {
      var it = U.el('span', { class: 'tg-legend-item' }, leg1), k;
      if (l[0] === 'dot') { k = U.el('span', { class: 'tg-key-dot' }, it); k.style.background = l[1]; }
      else if (l[0] === 'bar') { k = U.el('span', { class: 'tg-key-bar' }, it); k.style.background = l[1]; }
      else if (l[0] === 'tick') { k = U.el('span', { class: 'tg-key-line' }, it); k.style.borderTopColor = l[1]; k.style.width = '12px'; }
      else if (l[0] === 'dash') { k = U.el('span', { class: 'tg-key-line' }, it); k.style.borderTopColor = l[1]; k.style.borderTopStyle = 'dashed'; k.style.borderTopWidth = '1.5px'; }
      else { k = U.el('span', { class: 'tg-key-x' }, it, '×'); }
      U.el('span', null, it, l[2]);
    });
    var W1 = 860, H1 = 210, svg1 = U.scrollSvg(c1, { viewBox: '0 0 ' + W1 + ' ' + H1, role: 'img',
      'aria-label': 'Member means, ensemble mean, aleatoric and epistemic parts of the 90% interval, and observed values for twelve test inputs.' });
    var tip1 = U.tooltip(c1);

    var note = U.el('div', { class: 'tg-note' }, host, '');

    var tableBox = U.el('details', null, host);
    U.el('summary', null, tableBox, 'Show the numbers as a table');
    var table = U.el('table', { class: 'tg-table' }, tableBox);

    /* ---------------- drawing */
    var pick = (function () {
      var idx = [];
      for (var t = 0; t < T; t++) idx.push(t);
      idx.sort(function (a, b) { return zu[a] - zu[b]; });
      var out = [];
      for (var j = 0; j < 12; j++) out.push(idx[Math.floor((j + 0.5) * T / 12)]);
      return out;
    })();

    function drawInputs() {
      svg1.textContent = '';
      var mus = new Float64Array(p.M), vs = new Float64Array(p.M);
      var rows = pick.map(function (t) {
        var e = members(p, t, mus, vs);
        return { y: zy[t], mus: Array.prototype.slice.call(mus), mb: e.mb, ale: e.ale, epi: e.epi };
      });
      var ext = 3;
      rows.forEach(function (rw) {
        ext = Math.max(ext, Math.abs(rw.y), Math.abs(rw.mb) + Z90 * Math.sqrt(rw.ale + rw.epi));
        rw.mus.forEach(function (m) { ext = Math.max(ext, Math.abs(m)); });
      });
      ext = Math.min(Math.ceil(ext), 8);
      var ML = 40, yS = U.linear(-ext, ext, H1 - 10, 10), band = (W1 - ML - 10) / 12, clip = function (v) { return Math.max(-ext, Math.min(ext, v)); };
      U.ticks(-ext, ext, 4).forEach(function (v) {
        if (v !== 0) U.svg('line', { class: 'tg-grid', x1: ML, x2: W1 - 10, y1: yS(v), y2: yS(v) }, svg1);
        U.svg('text', { x: ML - 8, y: yS(v) + 4, 'text-anchor': 'end' }, svg1, String(v));
      });
      U.svg('line', { x1: ML, x2: W1 - 10, y1: yS(0), y2: yS(0), stroke: C.member, 'stroke-width': 1.5, 'stroke-dasharray': '5 4' }, svg1);
      rows.forEach(function (rw, j) {
        var cx = ML + band * (j + 0.5), g = U.svg('g', { tabindex: 0, role: 'img',
          'aria-label': 'test input ' + (j + 1) + ': observed ' + U.fmt(rw.y) + ', ensemble mean ' + U.fmt(rw.mb) }, svg1);
        U.svg('rect', { x: cx - band / 2, y: 0, width: band, height: H1, fill: 'transparent' }, g);
        var ha = Z90 * Math.sqrt(rw.ale), hd = Z90 * Math.sqrt(rw.ale + rw.epi), bx = cx - 14;
        // DE interval behind (orange shows only where it extends the aleatoric one), aleatoric interval on top
        U.svg('rect', { x: bx - 5, y: yS(clip(rw.mb + hd)), width: 10, height: Math.max(1, yS(clip(rw.mb - hd)) - yS(clip(rw.mb + hd))), rx: 4, fill: C.epi }, g);
        U.svg('rect', { x: bx - 5, y: yS(clip(rw.mb + ha)), width: 10, height: Math.max(1, yS(clip(rw.mb - ha)) - yS(clip(rw.mb + ha))), rx: 4, fill: C.ale, stroke: '#fff', 'stroke-width': hd - ha > 1e-9 ? 2 : 0 }, g);
        U.svg('line', { x1: bx - 9, x2: bx + 9, y1: yS(clip(rw.mb)), y2: yS(clip(rw.mb)), stroke: C.ink, 'stroke-width': 2 }, g);
        rw.mus.forEach(function (m, q) {
          var off = rw.mus.length > 1 ? (q - (rw.mus.length - 1) / 2) * Math.min(4, 24 / (rw.mus.length - 1)) : 0;
          U.svg('circle', { cx: cx + 6 + off, cy: yS(clip(m)), r: 3.5, fill: C.member, stroke: '#fff', 'stroke-width': 1 }, g);
        });
        var yy = yS(clip(rw.y)), xx = cx + 22;
        U.svg('path', { d: 'M' + (xx - 5) + ',' + (yy - 5) + 'L' + (xx + 5) + ',' + (yy + 5) + 'M' + (xx - 5) + ',' + (yy + 5) + 'L' + (xx + 5) + ',' + (yy - 5), stroke: C.ink, 'stroke-width': 2 }, g);
        function show() {
          var pt = U.svgPoint(svg1, c1, W1, cx + 20, yS(clip(rw.mb)));
          tip1.show(pt.x, pt.y, 'test input ' + (j + 1) + ' of 12', [
            { key: 'observed', value: U.fmt(rw.y) },
            { key: 'ensemble mean', value: U.fmt(rw.mb), color: C.ink },
            { key: 'aleatoric sd', value: U.fmt(Math.sqrt(rw.ale)), color: C.ale },
            { key: 'epistemic sd', value: U.fmt(Math.sqrt(rw.epi)), color: C.epi }
          ]);
        }
        g.addEventListener('pointerenter', show); g.addEventListener('focus', show);
        g.addEventListener('pointerleave', tip1.hide); g.addEventListener('blur', tip1.hide);
      });
    }

    function pickTicks(lo, hi, sx) {
      var cand = [1, 1.2, 0.8, 0.9, 0.95, 1.05, 1.1, 1.3, 1.5, 2, 3, 5, 10, 20, 50, 100, 1e3, 1e4];
      var kept = [];
      cand.forEach(function (v) {
        if (v < lo || v > hi) return;
        var lab = v === 1 ? '1 (one member)' : v === 1.2 ? '1.2 (vision ref.)' : U.fmt(v), w = 6.4 * lab.length;
        var ok = kept.every(function (k) { return Math.abs(sx(v) - sx(k.v)) >= (w + k.w) / 2 + 10; });
        if (ok) kept.push({ v: v, lab: lab, w: w });
      });
      return kept;
    }

    function drawSteps(res, prev) {
      svg2.textContent = '';
      var rows = [
        { name: 'One member', recipe: 'its own mean + its own variance', lr: 1, from: 1 },
        { name: 'DE-R', recipe: 'ensemble mean + one member’s variance', lr: res.LR.der, from: 1, f: res.step.means, color: C.means, what: 'averaging the means' },
        { name: 'DE-A', recipe: 'ensemble mean + average variance (aleatoric)', lr: res.LR.dea, from: res.LR.der, f: res.step.variances, color: C.ale, what: 'averaging the variances' },
        { name: 'DE', recipe: 'ensemble mean + aleatoric + epistemic', lr: res.LR.de, from: res.LR.dea, f: res.step.disagreement, color: C.epi, what: 'adding the disagreement' }
      ];
      var prevLR = prev ? [1, prev.LR.der, prev.LR.dea, prev.LR.de] : null;
      var all = rows.map(function (r) { return r.lr; }).concat(prevLR || []);
      var lo = Math.min(0.98, Math.min.apply(null, all) / 1.02), hi = Math.max(1.25, Math.max.apply(null, all) * 1.06);
      var PX0 = 262, PX1 = 688, sx = U.log(lo, hi, PX0, PX1), top = 22, rowH = 42, bottom = top + rowH * 3 + 18;
      // reference band and ticks
      var b0 = sx(Math.max(lo, 1)), b1 = sx(Math.min(hi, 1.14));
      U.svg('rect', { x: b0, y: 2, width: Math.max(0, b1 - b0), height: bottom - 2, fill: '#f0efec' }, svg2);
      pickTicks(lo, hi, sx).forEach(function (k) {
        U.svg('line', { class: k.v === 1 ? 'tg-zero' : 'tg-grid', x1: sx(k.v), x2: sx(k.v), y1: 2, y2: bottom }, svg2);
        U.svg('text', { x: sx(k.v), y: bottom + 16, 'text-anchor': 'middle', class: 'tg-axis-label' }, svg2, k.lab);
      });
      U.svg('text', { x: b0, y: bottom + 34, class: 'tg-axis-label' }, svg2, 'shaded: graph ensembles in the paper, 1.00–1.14');
      rows.forEach(function (r, j) {
        var cy = top + rowH * j, g = U.svg('g', { tabindex: 0, role: 'img',
          'aria-label': r.name + ': ' + r.recipe + '; likelihood ratio ' + f3(r.lr) + (r.f ? '; ' + r.what + ' ' + x3(r.f) : '') }, svg2);
        U.svg('rect', { x: 0, y: cy - rowH / 2, width: W2, height: rowH, fill: 'transparent' }, g);
        U.svg('text', { x: 0, y: cy - 2, style: 'fill:#1f2328;font-weight:600;font-size:12.5px' }, g, r.name);
        U.svg('text', { x: 0, y: cy + 13, class: 'tg-axis-label' }, g, r.recipe);
        if (j > 0) {
          // dotted connector from the previous row's end
          U.svg('line', { x1: sx(r.from), x2: sx(r.from), y1: cy - rowH + 7, y2: cy - 7, stroke: C.member, 'stroke-width': 1, 'stroke-dasharray': '2 3' }, g);
          var xa = sx(Math.min(r.from, r.lr)), xb = sx(Math.max(r.from, r.lr));
          if (xb - xa < 2) { var mid = (xa + xb) / 2; xa = mid - 1; xb = mid + 1; }
          U.svg('rect', { x: xa, y: cy - 6, width: xb - xa, height: 12, rx: Math.min(3, (xb - xa) / 2), fill: r.color }, g);
        }
        if (prevLR && j > 0) {
          var gx = sx(prevLR[j]);
          U.svg('line', { x1: gx, x2: gx, y1: cy - 11, y2: cy + 11, stroke: C.ghost, 'stroke-width': 2, 'stroke-dasharray': '3 2' }, g);
        }
        U.svg('circle', { cx: sx(r.lr), cy: cy, r: 3, fill: C.ink }, g);
        var up = r.lr >= r.from, lx = sx(r.lr) + (up ? 8 : -8);
        U.svg('text', { x: lx, y: cy - 9, 'text-anchor': up ? 'start' : 'end', style: 'fill:#1f2328;font-size:11.5px' }, g, f3(r.lr));
        // right column: the step factor, direct-labelled
        if (r.f) {
          U.svg('rect', { x: 708, y: cy - 11, width: 10, height: 10, rx: 2, fill: r.color }, g);
          U.svg('text', { x: 724, y: cy - 2, style: 'fill:#1f2328;font-weight:600' }, g, 'step ' + j + ': ' + x3(r.f));
          U.svg('text', { x: 708, y: cy + 13, class: 'tg-axis-label' }, g, r.what);
        } else {
          U.svg('text', { x: 708, y: cy + 3, class: 'tg-axis-label' }, g, 'NLL ' + f2(res.nll.single) + ' (baseline)');
        }
        function show() {
          var pt = U.svgPoint(svg2, c2, W2, sx(r.lr), cy), rowsTip = [
            { key: 'likelihood ratio over one member', value: f3(r.lr) },
            { key: 'mean NLL', value: f3([res.nll.single, res.nll.der, res.nll.dea, res.nll.de][j]) }
          ];
          if (r.f) rowsTip.splice(1, 0, { key: 'step ' + j + ': ' + r.what, value: x3(r.f), color: r.color });
          if (prevLR && j > 0) rowsTip.push({ key: 'before the last change', value: f3(prevLR[j]), color: C.ghost, dash: true });
          tip2.show(pt.x, pt.y, r.name + ' = ' + r.recipe, rowsTip);
        }
        g.addEventListener('pointerenter', show); g.addEventListener('focus', show);
        g.addEventListener('pointerleave', tip2.hide); g.addEventListener('blur', tip2.hide);
      });
    }

    function drawTable(res) {
      table.textContent = '';
      var head = U.el('tr', null, U.el('thead', null, table));
      ['', 'mean', 'variance', 'mean NLL', 'likelihood ratio', 'step', '90% coverage'].forEach(function (h) { U.el('th', null, head, h); });
      var body = U.el('tbody', null, table);
      [['One member', 'own', 'own', res.nll.single, 1, null, res.cov.single],
        ['DE-R', 'ensemble', 'one member’s', res.nll.der, res.LR.der, res.step.means, res.cov.der],
        ['DE-A', 'ensemble', 'aleatoric', res.nll.dea, res.LR.dea, res.step.variances, res.cov.dea],
        ['DE', 'ensemble', 'aleatoric + epistemic', res.nll.de, res.LR.de, res.step.disagreement, res.cov.de]].forEach(function (rw) {
        var tr = U.el('tr', null, body);
        U.el('td', null, tr, rw[0]); U.el('td', null, tr, rw[1]); U.el('td', null, tr, rw[2]);
        U.el('td', null, tr, f3(rw[3])); U.el('td', null, tr, f3(rw[4]));
        U.el('td', null, tr, rw[5] == null ? '–' : x3(rw[5])); U.el('td', null, tr, pct(rw[6]));
      });
      var tr2 = U.el('tr', null, body);
      U.el('td', null, tr2, 'Epistemic / aleatoric variance');
      U.el('td', { colspan: 6 }, tr2, f3(res.epiAle));
    }

    function render() {
      var res = simulate(p), prev = ghostRes;
      var inTour = mode !== 'explore';
      // stepper state
      stepBtns.forEach(function (b, i) {
        var on = mode === i;
        b.classList.toggle('is-on', on);
        b.classList.toggle('is-done', inTour && i < mode);
        if (on) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
      });
      exploreBtn.classList.toggle('is-on', !inTour);
      if (!inTour) exploreBtn.setAttribute('aria-current', 'step'); else exploreBtn.removeAttribute('aria-current');
      backBtn.disabled = mode === 0;
      nextBtn.style.display = inTour ? '' : 'none';
      backBtn.textContent = inTour ? '← Back' : '← Back to step ' + STEPS.length;
      nextBtn.textContent = mode === STEPS.length - 1 ? 'Explore →' : 'Next →';
      // caption card
      var cap = inTour ? caption(mode, res, prev) : EXPLORE_TEXT;
      cardTitle.textContent = inTour ? 'Step ' + (mode + 1) + ' of ' + STEPS.length + ': ' + STEPS[mode].title : 'Explore';
      var chg = lastChanged.map(function (k) { return PBYKEY[k].sym + ' ' + fmtVal(k, ghost[k]) + ' → ' + fmtVal(k, p[k]); });
      cardChange.textContent = chg.length ? 'Changed: ' + chg.join(', ') : (mode === 0 ? 'Starting point: c = 0.50, γ = 0' : 'No change yet');
      cardWhat.textContent = cap.what;
      cardLook.textContent = '';
      U.el('strong', null, cardLook, 'Look at: ');
      cardLook.appendChild(document.createTextNode(cap.look));
      cardWhy.textContent = '';
      cardWhy.style.display = cap.why ? '' : 'none';
      if (cap.why) { U.el('strong', null, cardWhy, 'Why: '); cardWhy.appendChild(document.createTextNode(cap.why)); }
      // sliders
      PARAMS.forEach(function (d) {
        var fld = fields[d.key], on = lastChanged.indexOf(d.key) >= 0;
        fld.inp.value = p[d.key];
        fld.val.textContent = d.sym + ' = ' + fmtVal(d.key, p[d.key]);
        if (on && !fld.wrap.classList.contains('tg-changed')) { fld.wrap.classList.remove('tg-flash'); void fld.wrap.offsetWidth; fld.wrap.classList.add('tg-flash'); }
        fld.wrap.classList.toggle('tg-changed', on);
        if (on && d.more) more.open = true;
      });
      ghostKey.style.display = prev ? '' : 'none';
      drawSteps(res, prev);
      drawInputs();
      drawTable(res);
      // tiles, with the previous value when there is one
      var was = function (v, fmt) { return prev ? ' · was ' + fmt(v) : ''; };
      tNll.value.textContent = f2(res.nll.single);
      tNll.note.textContent = 'the DE: ' + f2(res.nll.de) + ' · lower is better' + was(prev && prev.nll.single, f2);
      tRatio.value.textContent = U.fmt(res.epiAle);
      tRatio.note.textContent = 'paper, graphs: 10⁻² to 10⁻¹ · vision (Kendall & Gal): about 5' + was(prev && prev.epiAle, U.fmt);
      tCov.value.textContent = pct(res.cov.de);
      tCov.note.textContent = 'DE-A ' + pct(res.cov.dea) + ' · one member ' + pct(res.cov.single) + ' · 90% if calibrated' + was(prev && prev.cov.de, pct);
      // dynamic note
      var s = 'Now: the full ensemble gives the observations ' + f3(res.LR.de) + ' times the likelihood that one member gives them. ';
      if (res.epiAle === 0) s += 'The members do not disagree at all, so the only gain is averaging their noisy variance heads. ';
      else if (res.step.disagreement < 0.998) s += 'Adding the disagreement makes the ensemble worse here (' + x3(res.step.disagreement) + '): it adds more ' +
        'variance than the error left in the ensemble mean needs. The epistemic term keeps (M−1)/M of the members’ spread, ' +
        'while averaging leaves only 1/M of their own errors in the ensemble mean, and the heads may already expect part of it (γ). ';
      else if (res.step.disagreement > 1.002) s += 'Adding the disagreement helps (' + x3(res.step.disagreement) + '): the averaged ' +
        'variance is too small for the error left in the ensemble mean, and the members’ spread fills part of the gap. ';
      else s += 'Adding the disagreement changes almost nothing (' + x3(res.step.disagreement) + '). ';
      if (res.cov.de < 0.85) s += 'The DE’s 90% intervals cover only ' + pct(res.cov.de) + ' of the observations: the error that the members ' +
        'share, and that their heads do not expect, never shows up as uncertainty. ';
      note.textContent = s + 'Toy model: the numbers illustrate the mechanism; they are not results from the paper.';
    }

    setStep(0);
    U.whenVisible(host, render);
  });
})();
