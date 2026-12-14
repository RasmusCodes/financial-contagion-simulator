// @ts-check
/**
 * Pure numerics behind the Math lab cards: ports of fcsim.graph, fcsim.models, fcsim.credit and fcsim.reconstruct,
 * written to reproduce the Python package (web/test/parity.mjs checks them against fcsim.mathlab.reference()).
 * Functions also return their intermediate steps (iterates, rounds, traces) so the cards can show them.
 * Matrices are arrays of row arrays.
 */
import { Xoshiro128, ppnd16 } from "./rng.js";

// ---------------------------------------------------------------- linear algebra
export const zeros = (n, m) => Array.from({ length: n }, () => new Array(m).fill(0));
export const eye = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
export const transpose = (A) => A[0].map((_, j) => A.map((r) => r[j]));
export const matVec = (A, x) => A.map((r) => r.reduce((s, v, j) => s + v * x[j], 0));
export const matMul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const sum = (x) => x.reduce((a, b) => a + b, 0);
const norm2 = (x) => Math.sqrt(x.reduce((a, b) => a + b * b, 0));

/** Gaussian elimination with partial pivoting (copies its inputs). */
export function solve(A, b) {
  const n = b.length;
  const M = A.map((r) => r.slice());
  const y = b.slice();
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    [y[c], y[piv]] = [y[piv], y[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      if (f === 0) continue;
      for (let k = c; k < n; k++) M[r][k] -= f * M[c][k];
      y[r] -= f * y[c];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = y[r];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

export function inverse(A) {
  const n = A.length;
  const cols = eye(n).map((e) => solve(A, e));
  return transpose(cols);
}

// ---------------------------------------------------------------- normal distribution
const SQRT_PI = Math.sqrt(Math.PI);

/** Complementary error function: positive-term series for erf below 3, continued fraction (Lentz) above. */
export function erfc(x) {
  if (x < 0) return 2 - erfc(-x);
  if (x < 3) {
    let term = x, s = x;
    for (let n = 1; n < 500; n++) {
      term *= (2 * x * x) / (2 * n + 1);
      s += term;
      if (term < 1e-17 * s) break;
    }
    return 1 - (2 / SQRT_PI) * Math.exp(-x * x) * s;
  }
  const tiny = 1e-300;
  let f = x, Cc = x, D = 0;
  for (let n = 1; n < 500; n++) {
    const an = n / 2;
    D = x + an * D;
    D = Math.abs(D) < tiny ? tiny : D;
    Cc = x + an / Cc;
    Cc = Math.abs(Cc) < tiny ? tiny : Cc;
    D = 1 / D;
    const delta = Cc * D;
    f *= delta;
    if (Math.abs(delta - 1) < 1e-16) break;
  }
  return Math.exp(-x * x) / SQRT_PI / f;
}
export const normCdf = (z) => 0.5 * erfc(-z / Math.SQRT2);
export const normPdf = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
export const normPpf = (p) => ppnd16(p);

// ---------------------------------------------------------------- centrality (fcsim.graph.centrality)
/** Perron root of a non-negative matrix by shifted power iteration (equals max |eigenvalue| for these graphs). */
export function spectralRadius(W, maxIter = 200000) {
  const n = W.length;
  let x = new Array(n).fill(1 / n), lam = 0;
  for (let k = 0; k < maxIter; k++) {
    const y = matVec(W, x).map((v, i) => v + x[i]);
    const s = sum(y);
    const xn = y.map((v) => v / s);
    const lamNew = s / sum(x) - 1;
    const diff = xn.reduce((a, v, i) => a + Math.abs(v - x[i]), 0);
    x = xn;
    if (diff < 1e-15 && Math.abs(lamNew - lam) < 1e-15 * Math.max(1, lamNew)) { lam = lamNew; break; }
    lam = lamNew;
  }
  return lam;
}

export function eigenvectorCentrality(W, tol = 1e-12, maxIter = 10000) {
  const n = W.length;
  const WT = transpose(W);
  let x = new Array(n).fill(1 / n);
  const path = [x.slice()], err = [];
  for (let k = 0; k < maxIter; k++) {
    let xn = matVec(WT, x).map((v, i) => v + x[i]);
    const nrm = norm2(xn);
    xn = xn.map((v) => v / nrm);
    const e = xn.reduce((a, v, i) => a + Math.abs(v - x[i]), 0);
    err.push(e);
    x = xn;
    path.push(x.slice());
    if (e < n * tol) break;
  }
  return { x, path, err };
}

export function katz(W, alpha, beta = 1) {
  const n = W.length;
  const WT = transpose(W);
  const A = WT.map((r, i) => r.map((v, j) => (i === j ? 1 : 0) - alpha * v));
  let x = solve(A, new Array(n).fill(beta));
  const sgn = Math.sign(sum(x)), nrm = norm2(x);
  return x.map((v) => v / (sgn * nrm));
}

/** Partial sums of the Katz series: walks of length <= k, discounted by alpha per step (normalised like katz()). */
export function katzWalks(W, alpha, K, beta = 1) {
  const n = W.length;
  const WT = transpose(W);
  let term = new Array(n).fill(beta), tot = term.slice();
  const out = [];
  const norm = (v) => { const nr = norm2(v); return v.map((x) => x / nr); };
  out.push(norm(tot));
  for (let k = 1; k <= K; k++) {
    term = matVec(WT, term).map((v) => alpha * v);
    tot = tot.map((v, i) => v + term[i]);
    out.push(norm(tot));
  }
  return out;
}

function transitionMatrix(W, v) {
  return W.map((r) => { const o = sum(r); return o > 0 ? r.map((x) => x / o) : v.slice(); });
}

export function pagerank(W, d = 0.85) {
  const n = W.length;
  const v = new Array(n).fill(1 / n);
  const PT = transpose(transitionMatrix(W, v));
  const A = PT.map((r, i) => r.map((x, j) => (i === j ? 1 : 0) - d * x));
  const x = solve(A, v.map((t) => (1 - d) * t));
  const s = sum(x);
  return x.map((t) => t / s);
}

export function pagerankPath(W, d = 0.85, K = 30) {
  const n = W.length;
  const v = new Array(n).fill(1 / n);
  const PT = transpose(transitionMatrix(W, v));
  let x = v.slice();
  const out = [x.slice()];
  for (let k = 0; k < K; k++) { x = matVec(PT, x).map((t, i) => d * t + (1 - d) * v[i]); out.push(x.slice()); }
  return out;
}

/** HITS: authorities = top eigenvector of W'W (power iteration), hubs = W a; both scaled to sum 1. */
export function hits(W, maxIter = 100000) {
  const WTW = matMul(transpose(W), W);
  const n = W.length;
  let a = new Array(n).fill(1 / Math.sqrt(n));
  for (let k = 0; k < maxIter; k++) {
    let b = matVec(WTW, a);
    const nr = norm2(b);
    b = b.map((x) => x / nr);
    const diff = b.reduce((s, x, i) => s + Math.abs(x - a[i]), 0);
    a = b;
    if (diff < 1e-15) break;
  }
  a = a.map(Math.abs);
  const sa = sum(a);
  a = a.map((x) => x / sa);
  let hb = matVec(W, a);
  const sh = sum(hb);
  hb = hb.map((x) => x / sh);
  return { hub: hb, authority: a };
}

export function adjacency(B) {
  return B.map((r, i) => r.map((v, j) => (v !== 0 && i !== j ? j : -1)).filter((j) => j >= 0));
}

/** One source of Brandes' algorithm: BFS order, path counts sigma and dependencies delta. */
export function brandesSource(adj, s) {
  const n = adj.length;
  const S = [], P = Array.from({ length: n }, () => []);
  const sigma = new Array(n).fill(0), dist = new Array(n).fill(-1);
  sigma[s] = 1; dist[s] = 0;
  const Q = [s];
  let qh = 0;
  while (qh < Q.length) {
    const v = Q[qh++];
    S.push(v);
    for (const w of adj[v]) {
      if (dist[w] < 0) { dist[w] = dist[v] + 1; Q.push(w); }
      if (dist[w] === dist[v] + 1) { sigma[w] += sigma[v]; P[w].push(v); }
    }
  }
  const order = S.slice();
  const delta = new Array(n).fill(0);
  while (S.length) {
    const w = S.pop();
    for (const v of P[w]) delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w]);
  }
  return { order, sigma, delta, dist, pred: P };
}

export function betweenness(B) {
  const adj = adjacency(B);
  const n = adj.length;
  const bc = new Array(n).fill(0);
  for (let s = 0; s < n; s++) {
    const { delta } = brandesSource(adj, s);
    for (let w = 0; w < n; w++) if (w !== s) bc[w] += delta[w];
  }
  return n > 2 ? bc.map((v) => v / ((n - 1) * (n - 2))) : bc;
}

/** Closeness from inward distances (unweighted), Wasserman-Faust scaling, as fcsim.graph.centrality.closeness. */
export function closeness(W) {
  const n = W.length;
  const radj = adjacency(transpose(W));
  return Array.from({ length: n }, (_, u) => {
    const dist = new Array(n).fill(-1);
    dist[u] = 0;
    const Q = [u];
    for (let h = 0; h < Q.length; h++) for (const w of radj[Q[h]]) if (dist[w] < 0) { dist[w] = dist[Q[h]] + 1; Q.push(w); }
    const reach = dist.filter((d) => d >= 0);
    const tot = sum(reach), r = reach.length;
    return tot > 0 && n > 1 ? ((r - 1) / tot) * ((r - 1) / (n - 1)) : 0;
  });
}

/** Tarjan's algorithm (iterative, as fcsim.graph.algorithms) with a trace of every step for the card. */
export function tarjan(adj) {
  const n = adj.length;
  let counter = 0;
  const idx = new Array(n).fill(-1), low = new Array(n).fill(0), onStack = new Array(n).fill(false);
  const stack = [], comps = [], trace = [];
  for (let s = 0; s < n; s++) {
    if (idx[s] !== -1) continue;
    const work = [[s, 0]];
    while (work.length) {
      let [v, pi] = work[work.length - 1];
      if (pi === 0 && idx[v] === -1) {
        idx[v] = low[v] = counter++;
        stack.push(v); onStack[v] = true;
        trace.push({ type: "visit", v, index: idx[v], stack: stack.slice() });
      }
      const children = adj[v];
      let descended = false;
      while (pi < children.length) {
        const w = children[pi++];
        if (idx[w] === -1) { work[work.length - 1] = [v, pi]; work.push([w, 0]); descended = true; break; }
        if (onStack[w] && idx[w] < low[v]) { low[v] = idx[w]; trace.push({ type: "back", v, w, low: low[v] }); }
      }
      if (descended) continue;
      work.pop();
      if (work.length) {
        const u = work[work.length - 1][0];
        if (low[v] < low[u]) { low[u] = low[v]; trace.push({ type: "lift", v: u, from: v, low: low[u] }); }
      }
      if (low[v] === idx[v]) {
        const comp = [];
        for (;;) { const w = stack.pop(); onStack[w] = false; comp.push(w); if (w === v) break; }
        comp.sort((a, b) => a - b);
        comps.push(comp);
        trace.push({ type: "scc", v, comp: comp.slice(), stack: stack.slice() });
      }
    }
  }
  return { comps, trace, index: idx, low };
}

function reach(adj, starts) {
  const seen = new Set(starts), frontier = starts.slice();
  while (frontier.length) { const v = frontier.pop(); for (const w of adj[v]) if (!seen.has(w)) { seen.add(w); frontier.push(w); } }
  return seen;
}

export function bowtie(B) {
  const adj = adjacency(B), radj = adjacency(transpose(B));
  const { comps } = tarjan(adj);
  let core = comps[0];
  for (const c of comps) if (c.length > core.length) core = c;
  const cs = new Set(core);
  const down = reach(adj, core), up = reach(radj, core);
  const n = B.length;
  const out = [...down].filter((v) => !cs.has(v)).sort((a, b) => a - b);
  const inn = [...up].filter((v) => !cs.has(v)).sort((a, b) => a - b);
  const other = [...Array(n).keys()].filter((v) => !cs.has(v) && !down.has(v) && !up.has(v));
  return { core: core.slice().sort((a, b) => a - b), in: inn, out, other };
}

// ---------------------------------------------------------------- clearing (fcsim.models.eisenberg_noe)
function clearingSetup(L, e) {
  const n = e.length;
  const Lz = L.map((r, i) => r.map((v, j) => (i === j ? 0 : v)));
  const pbar = Lz.map((r) => sum(r));
  const Pi = Lz.map((r, i) => r.map((v) => (pbar[i] > 0 ? v / pbar[i] : 0)));
  const PiT = transpose(Pi);
  return { n, Pi, PiT, pbar };
}

/** Fictitious default algorithm with Rogers-Veraart default costs; every step's default set and payments. */
export function fictitiousDefault(L, e, alpha = 1, beta = 1) {
  const { n, Pi, PiT, pbar } = clearingSetup(L, e);
  let D = new Array(n).fill(false);
  const wave = new Array(n).fill(0);
  let p = pbar.slice();
  const steps = [];
  for (let step = 1; step <= n + 1; step++) {
    const inflow = matVec(PiT, p);
    const newD = D.map((d, i) => d || e[i] + inflow[i] < pbar[i] - 1e-12 * Math.max(1, pbar[i]));
    if (step > 1 && newD.every((v, i) => v === D[i])) break;
    newD.forEach((v, i) => { if (v && !D[i]) wave[i] = step; });
    D = newD;
    if (!D.some(Boolean)) break;
    const Di = D.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    const Ni = D.map((v, i) => (v ? -1 : i)).filter((i) => i >= 0);
    const A = Di.map((i, r) => Di.map((j, c) => (r === c ? 1 : 0) - beta * Pi[j][i]));
    const b = Di.map((i) => alpha * e[i] + beta * Ni.reduce((s, j) => s + Pi[j][i] * pbar[j], 0));
    const pD = solve(A, b);
    p = pbar.slice();
    Di.forEach((i, k) => { p[i] = Math.min(pbar[i], Math.max(0, pD[k])); });
    steps.push({ step, defaulted: Di.slice(), p: p.slice() });
  }
  const inflow = matVec(PiT, p);
  return { p, pbar, wave, steps, equity: e.map((v, i) => v + inflow[i] - p[i]) };
}

export function picardPath(L, e, alpha = 1, beta = 1, maxIter = 60) {
  const { PiT, pbar } = clearingSetup(L, e);
  let p = pbar.slice();
  const path = [p.slice()];
  for (let k = 0; k < maxIter; k++) {
    const inflow = matVec(PiT, p);
    p = p.map((_, i) => (e[i] + inflow[i] >= pbar[i] ? pbar[i] : Math.min(pbar[i], Math.max(0, alpha * e[i] + beta * inflow[i]))));
    path.push(p.slice());
    if (Math.max(...p.map((v, i) => Math.abs(v - path[path.length - 2][i]))) < 1e-13) break;
  }
  return path;
}

// ---------------------------------------------------------------- fire sales (fcsim.models.firesales)
export function glt(a, e, M, F, ell) {
  const K = F.length;
  const d = a.map((v, i) => v - e[i]);
  const b = e.map((v, i) => (v > 0 ? d[i] / v : 0));
  const E = sum(e);
  const R = matVec(M, F);
  const direct = a.map((v, i) => -v * R[i]);
  const x = a.map((v, i) => -b[i] * v * R[i]);
  const sales = Array.from({ length: K }, (_, k) => M.reduce((s, row, i) => s + row[k] * x[i], 0));
  const impact = sales.map((v, k) => -ell[k] * v);
  const spill = a.map((v, i) => -(v * M[i].reduce((s, m, k) => s + m * impact[k], 0)));
  const AV = sum(spill) / E;
  const common = Array.from({ length: K }, (_, k) => a.reduce((s, ai, i) => s + ai * M[i][k], 0) * ell[k]);
  const S = M.map((row, i) => row.reduce((s, m, k) => s + m * common[k], 0) * x[i] / E);
  const IV = spill.map((v, i) => (e[i] > 0 ? v / e[i] : Infinity));
  return { AV, S, IV, direct, spill, sales, impact, leverage: b };
}

/** Iterated leverage targeting with linear price impact (fcsim.models.firesales.leverage_targeting_cascade). */
export function leverageCascade(holdings, equity, shock, ell, maxRounds = 100, tol = 1e-10) {
  let H = holdings.map((r) => r.slice());
  let e = equity.slice();
  const N = H.length, K = ell.length;
  const a0 = H.map((r) => sum(r));
  const b0 = e.map((v, i) => (v > 0 ? (a0[i] - v) / v : 0));
  let p = new Array(K).fill(1);
  const loss0 = matVec(H, shock);
  H = H.map((r) => r.map((v, k) => v * (1 + shock[k])));
  p = p.map((v, k) => v * (1 + shock[k]));
  e = e.map((v, i) => v + loss0[i]);
  const defaulted = e.map((v) => v <= 0);
  const rnd = defaulted.map((d) => (d ? 0 : -1));
  const totalSales = new Array(K).fill(0);
  const pathP = [p.slice()], pathE = [e.slice()], pathSales = [new Array(K).fill(0)];
  let r = 0;
  for (r = 1; r <= maxRounds; r++) {
    const a = H.map((row) => sum(row));
    const target = defaulted.map((d, i) => (d ? 0 : (b0[i] + 1) * Math.max(e[i], 0)));
    const x = a.map((v, i) => Math.min(Math.max(v - target[i], 0), v));
    const frac = a.map((v, i) => (v > 0 ? x[i] / v : 0));
    const sold = H.map((row, i) => row.map((v) => v * frac[i]));
    const sales = Array.from({ length: K }, (_, k) => sold.reduce((s, row) => s + row[k], 0));
    sales.forEach((v, k) => { totalSales[k] += v; });
    H = H.map((row, i) => row.map((v, k) => v - sold[i][k]));
    const ret = sales.map((v, k) => -Math.min(ell[k] * v, 0.999));
    const loss = H.map((row, i) => row.reduce((s, v, k) => s + (v + sold[i][k]) * ret[k], 0));
    H = H.map((row) => row.map((v, k) => v * (1 + ret[k])));
    p = p.map((v, k) => v * (1 + ret[k]));
    e = e.map((v, i) => v + loss[i]);
    const fresh = e.map((v, i) => !defaulted[i] && v <= 0);
    fresh.forEach((f, i) => { if (f) { defaulted[i] = true; rnd[i] = r; } });
    pathP.push(p.slice()); pathE.push(e.slice()); pathSales.push(sales.slice());
    if (sum(sales) < tol && !fresh.some(Boolean)) break;
  }
  return { equity: e, defaulted, defaultRound: rnd, prices: p, totalSales, rounds: Math.min(r, maxRounds), pathP, pathE, pathSales };
}

// ---------------------------------------------------------------- cross-holdings (fcsim.models.crossholdings)
export function dependencyMatrix(C) {
  const n = C.length;
  const Cz = C.map((r, i) => r.map((v, j) => (i === j ? 0 : v)));
  const outside = Array.from({ length: n }, (_, j) => 1 - Cz.reduce((s, r) => s + r[j], 0));
  const inv = inverse(Cz.map((r, i) => r.map((v, j) => (i === j ? 1 : 0) - v)));
  return inv.map((r, i) => r.map((v) => outside[i] * v));
}

export function egjCascade(C, q0, q, theta, beta, maxRounds = null) {
  const A = dependencyMatrix(C);
  const n = q0.length;
  const th = Array.isArray(theta) ? theta : new Array(n).fill(theta);
  const bt = Array.isArray(beta) ? beta : new Array(n).fill(beta);
  const v0 = matVec(A, q0);
  const failed = new Array(n).fill(false), rnd = new Array(n).fill(-1);
  const mr = maxRounds ?? n;
  const history = [matVec(A, q)];
  let r = 0;
  for (r = 1; r <= mr; r++) {
    const v = matVec(A, q.map((x, i) => x - bt[i] * (failed[i] ? 1 : 0)));
    const fresh = v.map((x, i) => !failed[i] && x < th[i] * v0[i]);
    if (!fresh.some(Boolean)) break;
    fresh.forEach((f, i) => { if (f) { failed[i] = true; rnd[i] = r; } });
    history.push(matVec(A, q.map((x, i) => x - bt[i] * (failed[i] ? 1 : 0))));
  }
  const v = matVec(A, q.map((x, i) => x - bt[i] * (failed[i] ? 1 : 0)));
  return { v, v0, failed, failureRound: rnd, rounds: Math.min(r, mr), dependency: A, history };
}

// ---------------------------------------------------------------- infectious defaults (fcsim.models.infectious)
export function infectiousGenerator(lam0, beta) {
  const n = lam0.length, m = 1 << n;
  const G = zeros(m, m);
  for (let s = 0; s < m; s++) {
    const r = lam0.map((l, i) => l + lam0.reduce((acc, _, j) => acc + (((s >> j) & 1) && j !== i ? beta[j][i] : 0), 0));
    let tot = 0;
    for (let i = 0; i < n; i++) if (!((s >> i) & 1)) { G[s][s | (1 << i)] += r[i]; tot += r[i]; }
    G[s][s] = -tot;
  }
  return G;
}

/** Distribution at T from the empty set by uniformisation: p(T) = sum_k Poisson(k; qT) p0 (I + G/q)^k. */
export function infectiousExact(lam0, beta, T) {
  const n = lam0.length, m = 1 << n;
  const G = infectiousGenerator(lam0, beta);
  const q = Math.max(...G.map((r, i) => -r[i]), 1e-12);
  const P = G.map((r, i) => r.map((v, j) => (i === j ? 1 : 0) + v / q));
  let vec = new Array(m).fill(0);
  vec[0] = 1;
  const out = new Array(m).fill(0);
  const lam = q * T;
  let w = Math.exp(-lam), cum = 0;
  for (let k = 0; k < 100000; k++) {
    if (k > 0) {
      w *= lam / k;
      const nv = new Array(m).fill(0);
      for (let i = 0; i < m; i++) if (vec[i] !== 0) for (let j = 0; j < m; j++) nv[j] += vec[i] * P[i][j];
      vec = nv;
    }
    for (let j = 0; j < m; j++) out[j] += w * vec[j];
    cum += w;
    if (k > lam && 1 - cum < 1e-16) break;
  }
  const pmf = new Array(n + 1).fill(0), marginal = new Array(n).fill(0);
  for (let s = 0; s < m; s++) {
    let bits = 0;
    for (let i = 0; i < n; i++) if ((s >> i) & 1) { bits++; marginal[i] += out[s]; }
    pmf[bits] += out[s];
  }
  return { pmf, marginal, states: out };
}

function poissonBinomial(p) {
  let pmf = [1];
  for (const q of p) { const nx = new Array(pmf.length + 1).fill(0); pmf.forEach((v, k) => { nx[k] += v * (1 - q); nx[k + 1] += v * q; }); pmf = nx; }
  return pmf;
}

export function infectiousMeanField(lam0, beta, T, steps = 4000) {
  const n = lam0.length;
  const Bz = beta.map((r, i) => r.map((v, j) => (i === j ? 0 : v)));
  const f = (p) => p.map((pi, i) => (1 - pi) * (lam0[i] + p.reduce((s, pj, j) => s + pj * Bz[j][i], 0)));
  let p = new Array(n).fill(0);
  const h = T / steps;
  for (let s = 0; s < steps; s++) {
    const k1 = f(p);
    const k2 = f(p.map((v, i) => v + 0.5 * h * k1[i]));
    const k3 = f(p.map((v, i) => v + 0.5 * h * k2[i]));
    const k4 = f(p.map((v, i) => v + h * k3[i]));
    p = p.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  }
  return { pmf: poissonBinomial(p), marginal: p };
}

/** Gillespie simulation (browser only: its own generator, so compared with the exact answer, not with Python). */
export function infectiousGillespie(lam0, beta, T, nPaths, seed) {
  const rng = new Xoshiro128(seed);
  const n = lam0.length;
  const counts = new Array(n + 1).fill(0);
  for (let p = 0; p < nPaths; p++) {
    const S = new Array(n).fill(false);
    let t = 0, k = 0;
    for (;;) {
      const rates = lam0.map((l, i) => (S[i] ? 0 : l + S.reduce((acc, d, j) => acc + (d && j !== i ? beta[j][i] : 0), 0)));
      const tot = sum(rates);
      if (tot <= 0) break;
      t += -Math.log(1 - rng.random()) / tot;
      if (t > T) break;
      let u = rng.random() * tot, i = 0;
      while (i < n - 1 && (u -= rates[i]) > 0) i++;
      while (S[i]) i++;
      S[i] = true;
      k++;
      if (k === n) break;
    }
    counts[k]++;
  }
  return counts.map((c) => c / nPaths);
}

// ---------------------------------------------------------------- credit (fcsim.credit.models)
export function mertonEquity(V, s, D, r, T) {
  const sq = s * Math.sqrt(T);
  const d1 = (Math.log(V / D) + (r + 0.5 * s * s) * T) / sq;
  const d2 = d1 - sq;
  return { E: V * normCdf(d1) - D * Math.exp(-r * T) * normCdf(d2), d1, d2 };
}

/** Newton's method on the two Merton equations with the analytic Jacobian (fcsim.credit.models.solve_merton). */
export function solveMerton(E, sigmaE, D, r = 0.04, T = 1, mu = null, tol = 1e-12, maxIter = 100) {
  let V = E + D * Math.exp(-r * T);
  let s = (sigmaE * E) / V;
  const sqT = Math.sqrt(T);
  const steps = [{ k: 0, V, s, F1: NaN, F2: NaN }];
  let k = 0;
  for (k = 1; k <= maxIter; k++) {
    const { E: Ev, d1, d2 } = mertonEquity(V, s, D, r, T);
    const Nd1 = normCdf(d1), pd1 = normPdf(d1);
    const F1 = Ev - E, F2 = Nd1 * s * V - sigmaE * E;
    const J = [[Nd1, V * pd1 * sqT], [s * Nd1 + (s * V * pd1) / (V * s * sqT), V * Nd1 + s * V * pd1 * (-d2 / s)]];
    const st = solve(J, [F1, F2]);
    let Vn = V - st[0], sn = s - st[1];
    if (Vn <= 0 || sn <= 0) { Vn = Math.max(V - 0.5 * st[0], 1e-9); sn = Math.max(s - 0.5 * st[1], 1e-9); }
    steps.push({ k, V: Vn, s: sn, F1, F2 });
    if (Math.abs(Vn - V) < tol * Math.max(1, V) && Math.abs(sn - s) < tol) { V = Vn; s = sn; break; }
    V = Vn; s = sn;
  }
  const { d1, d2 } = mertonEquity(V, s, D, r, T);
  const drift = mu === null ? r : mu;
  const dd = (Math.log(V / D) + (drift - 0.5 * s * s) * T) / (s * sqT);
  return { V, sigmaV: s, d1, d2, dd, pd: normCdf(-dd), iterations: Math.min(k, maxIter), steps };
}

export const vasicekConditional = (pd, rho, z) => normCdf((normPpf(pd) - Math.sqrt(rho) * z) / Math.sqrt(1 - rho));
export function lhpCdf(x, pd, rho) {
  const xc = Math.min(Math.max(x, 1e-15), 1 - 1e-15);
  return normCdf((Math.sqrt(1 - rho) * normPpf(xc) - normPpf(pd)) / Math.sqrt(rho));
}
export const lhpQuantile = (q, pd, rho) => normCdf((normPpf(pd) + Math.sqrt(rho) * normPpf(q)) / Math.sqrt(1 - rho));
export function lhpDensity(x, pd, rho) {
  const zx = normPpf(x), zp = normPpf(pd);
  return Math.sqrt((1 - rho) / rho) * Math.exp(0.5 * zx * zx - (Math.sqrt(1 - rho) * zx - zp) ** 2 / (2 * rho));
}

/** Defaults in a finite pool of n obligors per draw of the common factor (the same draws as fcsim.mathlab). */
export function vasicekPool(n, draws, seed, pd, rho) {
  const rng = new Xoshiro128(seed);
  const thr = ppnd16(pd), a = Math.sqrt(rho), b = Math.sqrt(1 - rho);
  const counts = [];
  for (let d = 0; d < draws; d++) {
    const z = rng.normal();
    let c = 0;
    for (let i = 0; i < n; i++) if (a * z + b * rng.normal() <= thr) c++;
    counts.push(c);
  }
  return counts;
}

// ---------------------------------------------------------------- reconstruction (fcsim.reconstruct)
export function maxEntropy(a, lIn, tol = 1e-10, maxIter = 10000) {
  const n = a.length;
  const sa = sum(a);
  let l = lIn.slice();
  if (Math.abs(sum(l) - sa) > 1e-9 * Math.max(Math.abs(sa), 1)) { const sl = sum(l); l = l.map((v) => (v * sa) / sl); }
  let X = a.map((ai, i) => l.map((lj, j) => (i === j || sa <= 0 ? 0 : (ai * lj) / sa)));
  const errors = [];
  const amax = Math.max(1, ...a);
  for (let it = 0; it < maxIter; it++) {
    const rs = X.map((r) => sum(r));
    X = X.map((r, i) => r.map((v) => v * (rs[i] > 0 ? a[i] / rs[i] : 0)));
    const cs = Array.from({ length: n }, (_, j) => X.reduce((s, r) => s + r[j], 0));
    X = X.map((r) => r.map((v, j) => v * (cs[j] > 0 ? l[j] / cs[j] : 0)));
    const err = Math.max(...X.map((r, i) => Math.abs(sum(r) - a[i])));
    errors.push(err);
    if (err < tol * amax) break;
  }
  return { X, errors };
}

const argmax = (x) => x.reduce((bi, v, i) => (v > x[bi] ? i : bi), 0);
const orderDesc = (x) => x.map((v, i) => [v, i]).sort((p, q) => q[0] - p[0] || p[1] - q[1]).map((p) => p[1]);

export function minDensity(aIn, lIn) {
  const a = aIn.slice();
  let l = lIn.slice();
  const sa = sum(a);
  if (Math.abs(sum(l) - sa) > 1e-9 * Math.max(Math.abs(sa), 1)) { const sl = sum(l); l = l.map((v) => (v * sa) / sl); }
  const n = a.length;
  const X = zeros(n, n);
  const eps = 1e-12 * Math.max(1, sa);
  const steps = [];
  for (let it = 0; it < 4 * n * n; it++) {
    if (Math.max(...a) <= eps || Math.max(...l) <= eps) break;
    let i = argmax(a);
    const order = orderDesc(l);
    let j = order.find((k) => k !== i && l[k] > eps);
    if (j === undefined) {
      const i2 = orderDesc(a).find((k) => k !== order[0] && a[k] > eps);
      if (i2 === undefined) break;
      i = i2; j = order[0];
    }
    const x = Math.min(a[i], l[j]);
    X[i][j] += x; a[i] -= x; l[j] -= x;
    steps.push({ i, j, x });
  }
  for (let it = 0; it < n * n; it++) {
    const i = argmax(a.map((v, k) => Math.min(v, l[k])));
    const r = Math.min(a[i], l[i]);
    if (r <= eps) break;
    let bk = -1, bm = -1, best = -Infinity;
    for (let k = 0; k < n; k++) for (let m = 0; m < n; m++) {
      const v = k === i || m === i ? 0 : X[k][m];
      if (v > best) { best = v; bk = k; bm = m; }
    }
    if (best <= eps) break;
    const x = Math.min(r, best);
    X[bk][bm] -= x; X[i][bm] += x; X[bk][i] += x; a[i] -= x; l[i] -= x;
  }
  return { X, steps };
}

export function fitnessProbabilities(a, l, nLinks) {
  const n = a.length;
  const sa = sum(a), sl = sum(l);
  const x = a.map((v) => v / sa), y = l.map((v) => v / sl);
  let lo = -40, hi = 40;
  for (let it = 0; it < 200; it++) {
    const mid = 0.5 * (lo + hi), z = Math.exp(mid);
    let Lk = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) Lk += (z * x[i] * y[j]) / (1 + z * x[i] * y[j]);
    if (Lk < nLinks) lo = mid; else hi = mid;
  }
  const z = Math.exp(0.5 * (lo + hi));
  return a.map((_, i) => l.map((__, j) => (i === j ? 0 : (z * x[i] * y[j]) / (1 + z * x[i] * y[j]))));
}

/** Furfine / Gai-Kapadia threshold cascade with every round's default set (fcsim.models.threshold). */
export function thresholdCascade(A, K, initial, lgd = 1) {
  const n = A.length;
  const defaulted = initial.slice();
  const rnd = defaulted.map((d) => (d ? 0 : -1));
  const lossesOf = () => A.map((r) => r.reduce((s, v, j) => s + (defaulted[j] ? v * lgd : 0), 0));
  let losses = lossesOf(), r = 0;
  const history = [defaulted.slice()];
  while (r < n) {
    const fresh = defaulted.map((d, i) => !d && losses[i] >= K[i]);
    if (!fresh.some(Boolean)) break;
    r++;
    fresh.forEach((f, i) => { if (f) { defaulted[i] = true; rnd[i] = r; } });
    losses = lossesOf();
    history.push(defaulted.slice());
  }
  return { defaulted, defaultRound: rnd, losses, rounds: r, history };
}
