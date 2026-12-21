/*
 * tinygnn.js: tiny MLP / GCN ensembles trained in the browser, plus the linear
 * algebra behind the epistemic-variance bound of "Do Deep Ensembles Actually
 * Capture Uncertainty in Graph Neural Networks?" (Section 6 and Appendix F).
 *
 * No dependencies. Exposes window.TinyGNN.
 *
 * Conventions (as in the paper's appendix):
 *   L = D - A                combinatorial Laplacian, E(z) = z^T L z = sum_{edges} (z_i - z_j)^2
 *   S, U                     anchors (labelled nodes) and the remaining nodes
 *   M_alpha = L + alpha P_S  lambda_alpha = lambda_min(M_alpha)
 *   lambda_U = lambda_min(L_UU)   (grounded Laplacian)
 *   R = L_SS - L_SU L_UU^{-1} L_US, E_min(b) = b^T R b, E_min^eps = min over |b_s - y_s| <= eps_s
 *
 * Members are treated as the distribution over trained weights (each with weight 1/M), so
 * every quantity below is the exact value for the empirical ensemble and the theorem holds
 * exactly: V_epi <= intermediate (Poincaré step with the measured disagreement energy) <= theorem bound.
 */
(function (root) {
  'use strict';

  var TG = {};

  /* ------------------------------------------------------------------ RNG */

  TG.rng = function (seed) {
    var s = seed >>> 0;
    function next() {
      s = (s + 0x6D2B79F5) >>> 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    next.normal = function () {
      var u = 0;
      while (u === 0) u = next();
      var v = next();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    return next;
  };

  /* ---------------------------------------------------------------- graphs */

  TG.graph = function (n, edgeList) {
    var seen = new Set(), edges = [], nbr = [];
    for (var i = 0; i < n; i++) nbr.push([]);
    edgeList.forEach(function (e) {
      var a = Math.min(e[0], e[1]), b = Math.max(e[0], e[1]);
      if (a === b) return;
      var key = a * n + b;
      if (seen.has(key)) return;
      seen.add(key);
      edges.push([a, b]);
      nbr[a].push(b);
      nbr[b].push(a);
    });
    return { n: n, edges: edges, nbr: nbr, deg: nbr.map(function (x) { return x.length; }) };
  };

  TG.pathGraph = function (n) {
    var e = [];
    for (var i = 0; i + 1 < n; i++) e.push([i, i + 1]);
    return TG.graph(n, e);
  };

  /* Connected components; returns an Int32Array of component ids. */
  TG.components = function (g) {
    var comp = new Int32Array(g.n).fill(-1), c = 0;
    for (var s = 0; s < g.n; s++) {
      if (comp[s] >= 0) continue;
      var stack = [s];
      comp[s] = c;
      while (stack.length) {
        var u = stack.pop();
        g.nbr[u].forEach(function (v) { if (comp[v] < 0) { comp[v] = c; stack.push(v); } });
      }
      c++;
    }
    comp.count = c;
    return comp;
  };

  /* Hop distance from a set of sources (BFS). */
  TG.hopDistance = function (g, sources) {
    var d = new Int32Array(g.n).fill(-1), q = [];
    sources.forEach(function (s) { d[s] = 0; q.push(s); });
    for (var h = 0; h < q.length; h++) {
      var u = q[h];
      g.nbr[u].forEach(function (v) { if (d[v] < 0) { d[v] = d[u] + 1; q.push(v); } });
    }
    return d;
  };

  /* GCN propagation matrix  D~^{-1/2} (A + I) D~^{-1/2}  in CSR form. */
  TG.gcnNorm = function (g) {
    var n = g.n, dt = g.deg.map(function (d) { return d + 1; });
    var rowPtr = new Int32Array(n + 1), cols = [], vals = [];
    for (var i = 0; i < n; i++) {
      rowPtr[i] = cols.length;
      cols.push(i); vals.push(1 / dt[i]);
      for (var k = 0; k < g.nbr[i].length; k++) {
        var j = g.nbr[i][k];
        cols.push(j); vals.push(1 / Math.sqrt(dt[i] * dt[j]));
      }
    }
    rowPtr[n] = cols.length;
    return { n: n, rowPtr: rowPtr, cols: Int32Array.from(cols), vals: Float64Array.from(vals) };
  };

  /* out (n x c) = P (n x n, CSR, symmetric) times H (n x c). */
  function spmm(P, H, c, out) {
    out.fill(0);
    for (var i = 0; i < P.n; i++) {
      var oi = i * c;
      for (var k = P.rowPtr[i]; k < P.rowPtr[i + 1]; k++) {
        var hj = P.cols[k] * c, v = P.vals[k];
        for (var t = 0; t < c; t++) out[oi + t] += v * H[hj + t];
      }
    }
    return out;
  }
  TG.spmm = spmm;

  /* ---------------------------------------------------------------- models */

  /*
   * kind: 'mlp' (node-wise, ignores the graph) or 'gcn'.
   * dims: [inputDim, hidden..., 1]: one weight matrix per consecutive pair.
   * propLayers: for 'gcn', how many of the first layers propagate over the graph
   * (default: all of them). ReLU between layers, linear output.
   * Glorot-uniform weights, zero biases.
   */
  TG.Model = function (kind, dims, rng, propLayers) {
    this.kind = kind;
    this.propLayers = kind === 'gcn' ? (propLayers == null ? dims.length - 1 : propLayers) : 0;
    this.layers = [];
    for (var l = 0; l + 1 < dims.length; l++) {
      var fin = dims[l], fout = dims[l + 1], a = Math.sqrt(6 / (fin + fout));
      var W = new Float64Array(fin * fout);
      for (var i = 0; i < W.length; i++) W[i] = (2 * rng() - 1) * a;
      this.layers.push({
        fin: fin, fout: fout, W: W, b: new Float64Array(fout),
        gW: new Float64Array(fin * fout), gb: new Float64Array(fout),
        mW: new Float64Array(fin * fout), vW: new Float64Array(fin * fout),
        mb: new Float64Array(fout), vb: new Float64Array(fout)
      });
    }
    this.t = 0;
    this.cache = null;
  };

  TG.Model.prototype._ensureCache = function (n) {
    if (this.cache && this.cache.n === n) return this.cache;
    var c = { n: n, Pin: [], Z: [], A: [], dZ: [], dP: [], dA: [] };
    this.layers.forEach(function (L) {
      c.Pin.push(new Float64Array(n * L.fin));
      c.Z.push(new Float64Array(n * L.fout));
      c.A.push(new Float64Array(n * L.fout));
      c.dZ.push(new Float64Array(n * L.fout));
      c.dP.push(new Float64Array(n * L.fin));
      c.dA.push(new Float64Array(n * L.fin));
    });
    this.cache = c;
    return c;
  };

  /* Forward pass on n rows of X (n x d). P is required for 'gcn'. Returns Float64Array(n). */
  TG.Model.prototype.forward = function (X, n, P) {
    var c = this._ensureCache(n), H = X;
    for (var l = 0; l < this.layers.length; l++) {
      var L = this.layers[l], fin = L.fin, fout = L.fout;
      var Pin = c.Pin[l];
      if (l < this.propLayers) spmm(P, H, fin, Pin); else Pin.set(H.subarray(0, n * fin));
      var Z = c.Z[l], W = L.W, b = L.b;
      for (var i = 0; i < n; i++) {
        var zi = i * fout, pi = i * fin;
        for (var o = 0; o < fout; o++) Z[zi + o] = b[o];
        for (var a = 0; a < fin; a++) {
          var p = Pin[pi + a];
          if (p === 0) continue;
          var wa = a * fout;
          for (var o2 = 0; o2 < fout; o2++) Z[zi + o2] += p * W[wa + o2];
        }
      }
      if (l + 1 < this.layers.length) {
        var A = c.A[l];
        for (var q = 0; q < Z.length; q++) A[q] = Z[q] > 0 ? Z[q] : 0;
        H = A;
      }
    }
    var out = c.Z[this.layers.length - 1];
    return out; // n x 1, aliased to the cache: copy if kept
  };

  /* Backward pass for d(loss)/d(output) = dOut (length n). Accumulates into gW, gb. */
  TG.Model.prototype.backward = function (dOut, n, P) {
    var c = this.cache, nl = this.layers.length;
    this.layers.forEach(function (L) { L.gW.fill(0); L.gb.fill(0); });
    var dZ = c.dZ[nl - 1];
    dZ.set(dOut);
    for (var l = nl - 1; l >= 0; l--) {
      var L = this.layers[l], fin = L.fin, fout = L.fout, Pin = c.Pin[l];
      var gW = L.gW, gb = L.gb, W = L.W;
      for (var i = 0; i < n; i++) {
        var zi = i * fout, pi = i * fin, any = false;
        for (var o = 0; o < fout; o++) { var g = dZ[zi + o]; if (g !== 0) { any = true; gb[o] += g; } }
        if (!any) continue;
        for (var a = 0; a < fin; a++) {
          var p = Pin[pi + a];
          if (p === 0) continue;
          var wa = a * fout;
          for (var o2 = 0; o2 < fout; o2++) gW[wa + o2] += p * dZ[zi + o2];
        }
      }
      if (l === 0) break;
      // dPin = dZ W^T
      var dP = c.dP[l];
      for (var i2 = 0; i2 < n; i2++) {
        var zi2 = i2 * fout, pi2 = i2 * fin;
        for (var a2 = 0; a2 < fin; a2++) {
          var s = 0, wa2 = a2 * fout;
          for (var o3 = 0; o3 < fout; o3++) s += dZ[zi2 + o3] * W[wa2 + o3];
          dP[pi2 + a2] = s;
        }
      }
      var dA = l < this.propLayers ? spmm(P, dP, fin, c.dA[l]) : dP; // P is symmetric
      var Zprev = c.Z[l - 1], dZprev = c.dZ[l - 1];
      for (var q = 0; q < dZprev.length; q++) dZprev[q] = Zprev[q] > 0 ? dA[q] : 0;
      dZ = dZprev;
    }
  };

  TG.Model.prototype.adam = function (lr, wd) {
    var b1 = 0.9, b2 = 0.999, eps = 1e-8;
    this.t += 1;
    var c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    wd = wd || 0;
    this.layers.forEach(function (L) {
      upd(L.W, L.gW, L.mW, L.vW, wd);
      upd(L.b, L.gb, L.mb, L.vb, 0);
    });
    function upd(w, g, m, v, decay) {
      for (var i = 0; i < w.length; i++) {
        var gi = g[i] + decay * w[i];
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        w[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
      }
    }
  };

  /*
   * A deep ensemble: `members` copies of the same architecture, same data, different
   * random initialisations (full batch, no dropout: here the only source of diversity is
   * the initialisation).
   *
   * opts: { kind, depth, hidden, members, X, d, graph, anchors, y, seed, lr }
   *   'mlp', depth k: k weight layers (k - 1 hidden layers of width `hidden`).
   *   'gcn', depth k: k message-passing layers of width `hidden`, then a linear readout,
   *   so a 1-layer GCN is a 2-layer MLP with one neighbourhood-averaging step added.
   * Training minimises the mean squared error on the anchors.
   */
  TG.Ensemble = function (opts) {
    this.opts = opts;
    var g = opts.graph, n = g.n;
    this.n = n;
    this.P = opts.kind === 'gcn' ? TG.gcnNorm(g) : null;
    this.anchors = opts.anchors.slice();
    this.y = opts.y;
    this.lr = opts.lr || 0.01;
    var dims = [opts.d], nHidden = opts.kind === 'gcn' ? opts.depth : opts.depth - 1;
    for (var l = 0; l < nHidden; l++) dims.push(opts.hidden);
    dims.push(1);
    this.members = [];
    for (var m = 0; m < opts.members; m++) {
      this.members.push(new TG.Model(opts.kind, dims, TG.rng((opts.seed | 0) * 7919 + 104729 * (m + 1)),
        opts.kind === 'gcn' ? opts.depth : 0));
    }
    // MLPs are node-wise: train on the anchor rows only (same gradients, much cheaper).
    if (opts.kind === 'mlp') {
      var S = this.anchors, d = opts.d, XS = new Float64Array(S.length * d);
      S.forEach(function (s, i) { XS.set(opts.X.subarray(s * d, (s + 1) * d), i * d); });
      this.XS = XS;
    }
    this.steps = 0;
    this.loss = Infinity;
  };

  TG.Ensemble.prototype.step = function (k) {
    var S = this.anchors, nS = S.length, y = this.y, total = 0;
    for (var it = 0; it < k; it++) {
      total = 0;
      for (var m = 0; m < this.members.length; m++) {
        var mod = this.members[m], out, dOut;
        if (this.opts.kind === 'mlp') {
          out = mod.forward(this.XS, nS, null);
          dOut = new Float64Array(nS);
          for (var i = 0; i < nS; i++) { var r = out[i] - y[S[i]]; total += r * r / nS; dOut[i] = 2 * r / nS; }
          mod.backward(dOut, nS, null);
        } else {
          out = mod.forward(this.opts.X, this.n, this.P);
          dOut = new Float64Array(this.n);
          for (var j = 0; j < nS; j++) { var s = S[j], r2 = out[s] - y[s]; total += r2 * r2 / nS; dOut[s] = 2 * r2 / nS; }
          mod.backward(dOut, this.n, this.P);
        }
        mod.adam(this.lr, 0);
      }
      this.steps++;
    }
    this.loss = total / this.members.length;
    return this.loss;
  };

  /* Predictions of every member at every node: array of Float64Array(n). */
  TG.Ensemble.prototype.predict = function () {
    var self = this;
    return this.members.map(function (mod) {
      return Float64Array.from(mod.forward(self.opts.X, self.n, self.P));
    });
  };

  /* -------------------------------------------------------- linear algebra */

  TG.laplacian = function (g) {
    var n = g.n, L = new Float64Array(n * n);
    g.edges.forEach(function (e) {
      var i = e[0], j = e[1];
      L[i * n + i] += 1; L[j * n + j] += 1;
      L[i * n + j] -= 1; L[j * n + i] -= 1;
    });
    return L;
  };

  TG.energy = function (g, z) {
    var s = 0;
    for (var k = 0; k < g.edges.length; k++) {
      var d = z[g.edges[k][0]] - z[g.edges[k][1]];
      s += d * d;
    }
    return s;
  };

  /* Dense Cholesky A = C C^T (lower). Returns null if A is not positive definite. */
  TG.cholesky = function (A, n) {
    var C = new Float64Array(n * n);
    for (var j = 0; j < n; j++) {
      var s = A[j * n + j];
      for (var k = 0; k < j; k++) s -= C[j * n + k] * C[j * n + k];
      if (!(s > 0)) return null;
      var cjj = Math.sqrt(s);
      C[j * n + j] = cjj;
      for (var i = j + 1; i < n; i++) {
        var t = A[i * n + j];
        for (var k2 = 0; k2 < j; k2++) t -= C[i * n + k2] * C[j * n + k2];
        C[i * n + j] = t / cjj;
      }
    }
    return C;
  };

  TG.cholSolve = function (C, n, b, out) {
    var x = out || new Float64Array(n);
    for (var i = 0; i < n; i++) {
      var s = b[i];
      for (var k = 0; k < i; k++) s -= C[i * n + k] * x[k];
      x[i] = s / C[i * n + i];
    }
    for (var i2 = n - 1; i2 >= 0; i2--) {
      var s2 = x[i2];
      for (var k2 = i2 + 1; k2 < n; k2++) s2 -= C[k2 * n + i2] * x[k2];
      x[i2] = s2 / C[i2 * n + i2];
    }
    return x;
  };

  function shifted(A, n, t) {
    var B = Float64Array.from(A);
    for (var i = 0; i < n; i++) B[i * n + i] -= t;
    return B;
  }

  /*
   * Householder reduction of a dense symmetric matrix to tridiagonal form (eigenvalues
   * only; the lower triangle is used). Returns the diagonal d and the subdiagonal e
   * (e[i] couples i-1 and i; e[0] = 0).
   */
  function tridiagonalize(A, n) {
    var a = Float64Array.from(A), d = new Float64Array(n), e = new Float64Array(n);
    for (var i = n - 1; i > 0; i--) {
      var l = i - 1, h = 0, scale = 0, k, j;
      if (l > 0) {
        for (k = 0; k <= l; k++) scale += Math.abs(a[i * n + k]);
        if (scale === 0) e[i] = a[i * n + l];
        else {
          for (k = 0; k <= l; k++) { a[i * n + k] /= scale; h += a[i * n + k] * a[i * n + k]; }
          var f = a[i * n + l], g = f >= 0 ? -Math.sqrt(h) : Math.sqrt(h);
          e[i] = scale * g; h -= f * g; a[i * n + l] = f - g; f = 0;
          for (j = 0; j <= l; j++) {
            g = 0;
            for (k = 0; k <= j; k++) g += a[j * n + k] * a[i * n + k];
            for (k = j + 1; k <= l; k++) g += a[k * n + j] * a[i * n + k];
            e[j] = g / h;
            f += e[j] * a[i * n + j];
          }
          var hh = f / (h + h);
          for (j = 0; j <= l; j++) {
            f = a[i * n + j]; e[j] = g = e[j] - hh * f;
            for (k = 0; k <= j; k++) a[j * n + k] -= (f * e[k] + g * a[i * n + k]);
          }
        }
      } else e[i] = a[i * n + l];
    }
    e[0] = 0;
    for (var q = 0; q < n; q++) d[q] = a[q * n + q];
    return { d: d, e: e };
  }

  /* Number of eigenvalues of the tridiagonal (d, e) below x (Sturm sequence). */
  function sturmCount(d, e, x) {
    var n = d.length, count = 0, q = d[0] - x;
    if (q < 0) count++;
    for (var i = 1; i < n; i++) {
      if (q === 0) q = 1e-300;
      q = d[i] - x - e[i] * e[i] / q;
      if (q < 0) count++;
    }
    return count;
  }

  /*
   * Smallest eigenvalue of a symmetric positive-definite matrix, CERTIFIED from below:
   * Householder tridiagonalisation + Sturm bisection gives lambda to near machine
   * precision; then a Cholesky factorisation of A - tI for t slightly below it proves
   * t <= lambda_min. Optionally returns the eigenvector (shifted inverse iteration).
   * Returns { value: certified lower bound, estimate, vector }.
   */
  TG.lambdaMin = function (A, n, opts) {
    opts = opts || {};
    if (n === 0) return { value: Infinity, estimate: Infinity, vector: null };
    var T = tridiagonalize(A, n), d = T.d, e = T.e, lo = Infinity, hi = Infinity;
    for (var i = 0; i < n; i++) {
      var r = Math.abs(e[i]) + (i + 1 < n ? Math.abs(e[i + 1]) : 0);
      lo = Math.min(lo, d[i] - r);
      hi = Math.min(hi, d[i] + r);
    }
    lo = Math.min(lo, 0);
    for (var it = 0; it < 300 && hi - lo > 1e-15 * Math.max(Math.abs(hi), 1e-300); it++) {
      var mid = 0.5 * (lo + hi);
      if (sturmCount(d, e, mid) > 0) hi = mid; else lo = mid;
    }
    var est = lo, value = 0;
    // certify (falls back to looser values, and finally to 0, which is always valid)
    var factors = [1e-9, 1e-6, 1e-3, 0.1, 0.5];
    for (var f = 0; f < factors.length; f++) {
      var t = est * (1 - factors[f]);
      if (t > 0 && TG.cholesky(shifted(A, n, t), n)) { value = t; break; }
    }
    var out = { value: value, estimate: est, vector: null };
    if (opts.vector && est > 0) {
      var C = TG.cholesky(shifted(A, n, 0.98 * est), n);
      if (C) {
        var rng = TG.rng(12345), x = new Float64Array(n), y = new Float64Array(n);
        for (var a = 0; a < n; a++) x[a] = rng() + 0.5;
        for (var k = 0; k < 60; k++) {
          TG.cholSolve(C, n, x, y);
          var nrm = 0;
          for (var b = 0; b < n; b++) nrm += y[b] * y[b];
          nrm = Math.sqrt(nrm);
          for (var c = 0; c < n; c++) x[c] = y[c] / nrm;
        }
        out.vector = x;
      }
    }
    return out;
  };

  /* Principal submatrix A[idx, idx]. */
  function sub(A, n, rows, cols) {
    var out = new Float64Array(rows.length * cols.length);
    for (var i = 0; i < rows.length; i++)
      for (var j = 0; j < cols.length; j++) out[i * cols.length + j] = A[rows[i] * n + cols[j]];
    return out;
  }

  /*
   * Everything in the bound that depends only on the graph and the anchors:
   * lambda_U, lambda_alpha on the alpha grid, the Kron reduction R, and the
   * eigenvector of the anchored problem (where disagreement can "hide").
   */
  TG.ALPHA_GRID = (function () {
    var a = [];
    for (var k = 0; k < 49; k++) a.push(Math.pow(10, -4 + 8 * k / 48)); // as in real_world_bounds.py
    return a;
  })();

  TG.spectralContext = function (g, anchors, opts) {
    opts = opts || {};
    var n = g.n, L = TG.laplacian(g);
    var isS = new Uint8Array(n);
    anchors.forEach(function (s) { isS[s] = 1; });
    var S = [], U = [];
    for (var i = 0; i < n; i++) (isS[i] ? S : U).push(i);
    var comp = TG.components(g), anchored = new Uint8Array(comp.count);
    S.forEach(function (s) { anchored[comp[s]] = 1; });
    var allAnchored = true;
    for (var c = 0; c < comp.count; c++) if (!anchored[c]) allAnchored = false;
    var ctx = { n: n, L: L, S: S, U: U, isS: isS, ok: S.length > 0 && allAnchored };
    if (!ctx.ok) return ctx;

    var LUU = sub(L, n, U, U), nU = U.length;
    var lu = TG.lambdaMin(LUU, nU, { vector: true });
    ctx.lambdaU = lu.value;
    // grounded eigenvector, embedded in R^n (zero at anchors)
    var vec = new Float64Array(n);
    if (lu.vector) U.forEach(function (u, k) { vec[u] = lu.vector[k]; });
    ctx.groundedMode = vec;

    // Kron reduction R = L_SS - L_SU L_UU^{-1} L_US
    var CUU = TG.cholesky(LUU, nU), nS = S.length;
    var LUS = sub(L, n, U, S), R = sub(L, n, S, S);
    var col = new Float64Array(nU), sol = new Float64Array(nU);
    for (var j = 0; j < nS; j++) {
      for (var k = 0; k < nU; k++) col[k] = LUS[k * nS + j];
      TG.cholSolve(CUU, nU, col, sol);
      for (var i2 = 0; i2 < nS; i2++) {
        var s = 0;
        for (var k2 = 0; k2 < nU; k2++) s += LUS[k2 * nS + i2] * sol[k2];
        R[i2 * nS + j] -= s;
      }
    }
    ctx.R = R;
    ctx.CUU = CUU;
    ctx.LUS = LUS;

    if (opts.alphas !== false) {
      ctx.alphas = TG.ALPHA_GRID.slice();
      ctx.lambdaAlpha = ctx.alphas.map(function (alpha) {
        var M = Float64Array.from(L);
        S.forEach(function (s) { M[s * n + s] += alpha; });
        return TG.lambdaMin(M, n).value;
      });
    }
    return ctx;
  };

  /* Harmonic extension of values b on the anchors: the minimum-energy interpolant. */
  TG.harmonicExtension = function (ctx, b) {
    var n = ctx.n, nU = ctx.U.length, nS = ctx.S.length, z = new Float64Array(n);
    var rhs = new Float64Array(nU);
    for (var k = 0; k < nU; k++) {
      var s = 0;
      for (var j = 0; j < nS; j++) s += ctx.LUS[k * nS + j] * b[j];
      rhs[k] = -s;
    }
    var zU = TG.cholSolve(ctx.CUU, nU, rhs);
    ctx.S.forEach(function (sIdx, j) { z[sIdx] = b[j]; });
    ctx.U.forEach(function (u, k) { z[u] = zU[k]; });
    return z;
  };

  /*
   * E_min^eps = min b^T R b over the box |b_s - y_s| <= eps_s (projected FISTA).
   * Returns a certified LOWER bound (convexity / Frank-Wolfe gap), as the repo does,
   * so the theorem bound computed from it stays valid.
   */
  TG.minFitEnergy = function (R, y, eps, iters) {
    var m = y.length, lo = new Float64Array(m), hi = new Float64Array(m);
    for (var i = 0; i < m; i++) { lo[i] = y[i] - eps[i]; hi[i] = y[i] + eps[i]; }
    function f(b) {
      var s = 0;
      for (var r = 0; r < m; r++) { var t = 0; for (var c = 0; c < m; c++) t += R[r * m + c] * b[c]; s += b[r] * t; }
      return s;
    }
    function grad(b, g) {
      for (var r = 0; r < m; r++) { var t = 0; for (var c = 0; c < m; c++) t += R[r * m + c] * b[c]; g[r] = 2 * t; }
    }
    // Lipschitz constant 2 lambda_max(R) by power iteration
    var v = new Float64Array(m).fill(1), w = new Float64Array(m), lam = 0;
    for (var it = 0; it < 100; it++) {
      grad(v, w);
      var nw = 0;
      for (var a = 0; a < m; a++) nw += w[a] * w[a];
      nw = Math.sqrt(nw);
      if (nw === 0) break;
      lam = nw / 2;
      for (var a2 = 0; a2 < m; a2++) v[a2] = w[a2] / nw;
    }
    var Lip = 2 * lam * 1.05 + 1e-12;
    var b = Float64Array.from(y), bPrev = Float64Array.from(y), z = Float64Array.from(y), g = new Float64Array(m), tk = 1;
    for (var a3 = 0; a3 < m; a3++) b[a3] = Math.min(hi[a3], Math.max(lo[a3], 0)); // start near zero energy
    bPrev.set(b); z.set(b);
    var best = f(b), bestLB = 0;
    iters = iters || 3000;
    for (var k = 0; k < iters; k++) {
      grad(z, g);
      bPrev.set(b);
      for (var q = 0; q < m; q++) b[q] = Math.min(hi[q], Math.max(lo[q], z[q] - g[q] / Lip));
      var tn = (1 + Math.sqrt(1 + 4 * tk * tk)) / 2;
      for (var q2 = 0; q2 < m; q2++) z[q2] = b[q2] + ((tk - 1) / tn) * (b[q2] - bPrev[q2]);
      tk = tn;
      if (k % 50 === 49 || k === iters - 1) {
        var fb = f(b);
        grad(b, g);
        var lb = fb;
        for (var q3 = 0; q3 < m; q3++) lb += Math.min(g[q3] * (lo[q3] - b[q3]), g[q3] * (hi[q3] - b[q3]));
        best = Math.min(best, fb);
        bestLB = Math.max(bestLB, lb);
        if (best - bestLB <= 1e-9 * Math.max(1, best)) break;
      }
    }
    return { value: Math.max(0, bestLB), upper: best, b: b };
  };

  /*
   * Bound report for an ensemble (preds: array of M prediction vectors over all nodes),
   * anchors' labels yS (aligned with ctx.S). Every expectation is over the M members.
   */
  TG.boundReport = function (g, ctx, yS, preds) {
    var n = g.n, M = preds.length, S = ctx.S, nS = S.length;
    var mean = new Float64Array(n);
    preds.forEach(function (p) { for (var i = 0; i < n; i++) mean[i] += p[i] / M; });
    var V = 0, varNode = new Float64Array(n);
    preds.forEach(function (p) {
      for (var i = 0; i < n; i++) { var e = p[i] - mean[i]; varNode[i] += e * e / M; }
    });
    for (var i = 0; i < n; i++) V += varNode[i];
    var rho = 0;
    preds.forEach(function (p) { rho += TG.energy(g, p) / M; });
    var Ebar = TG.energy(g, mean);
    var D = 0; // disagreement energy E_w[e^T L e]
    preds.forEach(function (p) {
      var e = new Float64Array(n);
      for (var i2 = 0; i2 < n; i2++) e[i2] = p[i2] - mean[i2];
      D += TG.energy(g, e) / M;
    });
    var eps = new Float64Array(nS), eps2 = 0, varS = 0;
    S.forEach(function (s, j) {
      var acc = 0;
      preds.forEach(function (p) { var r = p[s] - yS[j]; acc += r * r / M; });
      eps[j] = Math.sqrt(acc);
      eps2 += acc;
      varS += varNode[s];
    });
    var emin = TG.minFitEnergy(ctx.R, yS, eps);
    var Emin0 = 0, Epin = 0; // y_S^T R y_S (exact interpolation) and fbar_S^T R fbar_S (Corollary)
    for (var r = 0; r < nS; r++) for (var c = 0; c < nS; c++) {
      Emin0 += yS[r] * ctx.R[r * nS + c] * yS[c];
      Epin += mean[S[r]] * ctx.R[r * nS + c] * mean[S[c]];
    }

    var best = { theorem: Infinity, intermediate: Infinity, alphaT: NaN, lamT: NaN, alphaI: NaN, lamI: NaN };
    ctx.alphas.forEach(function (alpha, k) {
      var lam = ctx.lambdaAlpha[k];
      if (!(lam > 0)) return;
      var bt = (Math.max(rho - emin.value, 0) + alpha * eps2) / lam; // as real_world_bounds.py
      var bi = (D + alpha * varS) / lam;
      if (bt < best.theorem) { best.theorem = bt; best.alphaT = alpha; best.lamT = lam; }
      if (bi < best.intermediate) { best.intermediate = bi; best.alphaI = alpha; best.lamI = lam; }
    });
    return {
      M: M, mean: mean, varNode: varNode,
      V_epi: V, rho: rho, E_mean: Ebar, D: D, disagreementShare: rho > 0 ? D / rho : 0,
      eps: eps, eps2: eps2, varAnchors: varS,
      E_min_eps: emin.value, E_min_exact: Emin0,
      spare: rho - emin.value,
      lambdaU: ctx.lambdaU,
      E_pin: Epin,
      // Corollary (hard pinning), valid only if all members agree exactly on the anchors (e_S = 0):
      // (rho - E_min(fbar_S)) / lambda_U, and its form with the measured disagreement energy.
      hardPinning: (rho - Epin) / ctx.lambdaU,
      hardPinningMeasured: D / ctx.lambdaU,
      theorem: best.theorem, alphaTheorem: best.alphaT, lambdaTheorem: best.lamT,
      intermediate: best.intermediate, alphaIntermediate: best.alphaI, lambdaIntermediate: best.lamI
    };
  };

  root.TinyGNN = TG;
  if (typeof module !== 'undefined' && module.exports) module.exports = TG;
})(typeof window !== 'undefined' ? window : globalThis);
