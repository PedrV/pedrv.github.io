/*
 * tg-ui.js: small DOM / SVG helpers shared by the interactive widgets.
 * Exposes window.TGUI. No dependencies.
 */
(function (root) {
  'use strict';
  var U = {};
  var SVGNS = 'http://www.w3.org/2000/svg';

  U.el = function (tag, attrs, parent, text) {
    var e = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) {
      if (k === 'class') e.className = attrs[k];
      else if (k === 'style') e.style.cssText = attrs[k];
      else e.setAttribute(k, attrs[k]);
    });
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  };

  U.svg = function (tag, attrs, parent, text) {
    var e = document.createElementNS(SVGNS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  };

  /* Anchors (training nodes) share one marker in every widget: an orange disc with a white cross and a
     white halo. Orange lies outside the blue colour scale of the graph widget, and the cross keeps anchors
     recognisable without colour (and on orange member lines). The marker ignores the pointer. */
  U.ANCHOR = '#eb6834';
  U.anchorCross = function (parent, cx, cy, r) {
    var a = r * 0.55;
    return U.svg('path', { d: 'M' + (cx - a) + ',' + cy + 'H' + (cx + a) + 'M' + cx + ',' + (cy - a) + 'V' + (cy + a),
      stroke: '#fff', 'stroke-width': Math.max(1.6, r * 0.28), 'stroke-linecap': 'round', fill: 'none', 'pointer-events': 'none' }, parent);
  };
  U.anchorMark = function (parent, cx, cy, r) {
    var g = U.svg('g', { class: 'tg-anchor', 'pointer-events': 'none' }, parent);
    U.svg('circle', { cx: cx, cy: cy, r: r, fill: U.ANCHOR, stroke: '#fff', 'stroke-width': 2 }, g);
    U.anchorCross(g, cx, cy, r);
    return g;
  };
  /* The same marker as a legend key (inline SVG). */
  U.anchorKey = function (parent) {
    var s = U.svg('svg', { class: 'tg-key-anchor', width: 16, height: 16, viewBox: '-8 -8 16 16', 'aria-hidden': 'true' }, parent);
    U.anchorMark(s, 0, 0, 6);
    return s;
  };

  /* An <svg> inside a horizontally scrolling wrapper (readable on narrow screens). */
  U.scrollSvg = function (parent, attrs) {
    var wrap = U.el('div', { class: 'tg-scroll' }, parent);
    return U.svg('svg', attrs, wrap);
  };

  /* Pixel position, relative to `host`, of the viewBox point (vx, vy) of `svg` (viewBox width viewW). */
  U.svgPoint = function (svg, host, viewW, vx, vy) {
    var r = svg.getBoundingClientRect(), h = host.getBoundingClientRect(), s = r.width / viewW;
    return { x: r.left - h.left + vx * s, y: r.top - h.top + vy * s };
  };

  U.linear = function (d0, d1, r0, r1) {
    var f = function (x) { return r0 + (x - d0) * (r1 - r0) / (d1 - d0); };
    f.invert = function (r) { return d0 + (r - r0) * (d1 - d0) / (r1 - r0); };
    f.domain = [d0, d1];
    return f;
  };

  U.log = function (d0, d1, r0, r1) {
    var l0 = Math.log10(d0), l1 = Math.log10(d1);
    var f = function (x) { return r0 + (Math.log10(x) - l0) * (r1 - r0) / (l1 - l0); };
    f.domain = [d0, d1];
    return f;
  };

  /* Readable numbers: 3 significant digits, thousands separators, compact exponent for tiny values. */
  U.fmt = function (x, digits) {
    if (x == null || !isFinite(x)) return '–';
    digits = digits || 3;
    var a = Math.abs(x);
    if (a === 0) return '0';
    if (a >= 1e5) return Math.round(x).toLocaleString('en-US');
    if (a >= 100) return (Math.round(x * 10) / 10).toLocaleString('en-US');
    if (a < 1e-3) {
      var e = x.toExponential(1).split('e');
      return e[0] + '×10' + sup(parseInt(e[1], 10));
    }
    return Number(x.toPrecision(digits)).toString();
  };
  function sup(n) {
    var map = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
    return String(n).split('').map(function (c) { return map[c] || c; }).join('');
  }

  /* A tooltip inside `host` (position: relative). rows: [{key, value, color, dash}] */
  U.tooltip = function (host) {
    var tip = U.el('div', { class: 'tg-tip', role: 'status', 'aria-live': 'polite' }, host);
    tip.style.display = 'none';
    return {
      show: function (x, y, title, rows) {
        tip.textContent = '';
        if (title) U.el('div', { class: 'tg-tip-title' }, tip, title);
        rows.forEach(function (r) {
          var row = U.el('div', { class: 'tg-tip-row' }, tip);
          var key = U.el('span', { class: 'tg-tip-key' }, row);
          if (r.color) {
            var sw = U.el('span', { class: 'tg-tip-line' }, key);
            sw.style.borderTopColor = r.color;
            if (r.dash) sw.style.borderTopStyle = 'dashed';
          }
          U.el('span', null, key, r.key);
          U.el('span', { class: 'tg-tip-val' }, row, r.value);
        });
        tip.style.display = 'block';
        var hw = host.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
        var left = x + 14;
        if (left + tw > hw - 4) left = x - tw - 14;
        tip.style.left = Math.max(4, left) + 'px';
        tip.style.top = Math.max(4, y - th / 2) + 'px';
      },
      hide: function () { tip.style.display = 'none'; }
    };
  };

  /* Segmented control. options: [{value, label, title}] */
  U.segmented = function (parent, label, options, value, onChange) {
    var wrap = U.el('div', { class: 'tg-field' }, parent);
    U.el('span', { class: 'tg-field-label' }, wrap, label);
    var group = U.el('div', { class: 'tg-seg', role: 'radiogroup', 'aria-label': label }, wrap);
    var buttons = options.map(function (o) {
      var b = U.el('button', { type: 'button', role: 'radio', class: 'tg-seg-btn' }, group, o.label);
      if (o.title) b.title = o.title;
      b.addEventListener('click', function () { set(o.value); onChange(o.value); });
      b._value = o.value;
      return b;
    });
    function set(v) {
      buttons.forEach(function (b) {
        var on = b._value === v;
        b.classList.toggle('is-on', on);
        b.setAttribute('aria-checked', on ? 'true' : 'false');
      });
    }
    set(value);
    return { set: set, buttons: buttons };
  };

  U.button = function (parent, label, onClick, cls) {
    var b = U.el('button', { type: 'button', class: 'tg-btn' + (cls ? ' ' + cls : '') }, parent, label);
    b.addEventListener('click', onClick);
    return b;
  };

  /* Run cb once the element scrolls near the viewport (saves CPU on long pages). */
  U.whenVisible = function (el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return; }
    var io = new IntersectionObserver(function (entries) {
      if (entries.some(function (e) { return e.isIntersecting; })) { io.disconnect(); cb(); }
    }, { rootMargin: '200px' });
    io.observe(el);
  };

  /* Nice ticks for a linear domain. */
  U.ticks = function (a, b, count) {
    var span = b - a, step = Math.pow(10, Math.floor(Math.log10(span / count)));
    var err = span / count / step;
    if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
    var out = [];
    for (var v = Math.ceil(a / step) * step; v <= b + 1e-9 * span; v += step) out.push(Math.round(v / step) * step);
    return out;
  };

  /* Mount every element with data-widget="name" using factory(el). */
  U.mountAll = function (name, factory) {
    function go() {
      document.querySelectorAll('[data-widget="' + name + '"]').forEach(function (el) {
        if (el._mounted) return;
        el._mounted = true;
        try { factory(el); } catch (err) {
          el.textContent = 'This interactive figure could not start (' + err.message + ').';
          if (root.console) console.error(err);
        }
      });
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', go); else go();
  };

  root.TGUI = U;
})(window);
