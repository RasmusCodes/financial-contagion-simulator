// @ts-check
import { lineChart } from "../charts.js";
import { Xoshiro128 } from "../rng.js";
import { clear, fmt, h, slider, table } from "../ui.js";
import { M, card, spanCard } from "./mathkit.js";
import * as More from "./mathlab2.js";

// ---------------------------------------------------------------- small exact solvers used by the cards
function picard(L, e, iters = 40) {
  const n = e.length;
  const pbar = L.map((r) => r.reduce((a, b) => a + b, 0));
  const Pi = L.map((r, i) => r.map((v) => (pbar[i] > 0 ? v / pbar[i] : 0)));
  let p = pbar.slice();
  const path = [p.slice()];
  for (let k = 0; k < iters; k++) {
    const inflow = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) inflow[j] += Pi[i][j] * p[i];
    p = p.map((_, i) => Math.min(pbar[i], e[i] + inflow[i]));
    path.push(p.slice());
  }
  return { path, pbar };
}

function fda(L, e) {
  // fictitious default algorithm (Eisenberg-Noe) for small n with Gaussian elimination
  const n = e.length;
  const pbar = L.map((r) => r.reduce((a, b) => a + b, 0));
  const Pi = L.map((r, i) => r.map((v) => (pbar[i] > 0 ? v / pbar[i] : 0)));
  let p = pbar.slice();
  const D = new Array(n).fill(false), wave = new Array(n).fill(0);
  for (let step = 1; step <= n + 1; step++) {
    const inflow = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) inflow[j] += Pi[i][j] * p[i];
    let changed = false;
    for (let i = 0; i < n; i++) if (!D[i] && e[i] + inflow[i] < pbar[i] - 1e-12) { D[i] = true; wave[i] = step; changed = true; }
    if (!changed) break;
    const idx = D.map((d, i) => (d ? i : -1)).filter((i) => i >= 0);
    const m = idx.length;
    const A = idx.map((i, r) => idx.map((j, c) => (r === c ? 1 : 0) - Pi[j][i]));
    const b = idx.map((i) => e[i] + [...Array(n).keys()].filter((j) => !D[j]).reduce((s, j) => s + Pi[j][i] * pbar[j], 0));
    for (let c = 0; c < m; c++) { // Gaussian elimination with partial pivoting
      let piv = c;
      for (let r = c + 1; r < m; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
      [A[c], A[piv]] = [A[piv], A[c]]; [b[c], b[piv]] = [b[piv], b[c]];
      for (let r = c + 1; r < m; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k < m; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; }
    }
    const x = new Array(m).fill(0);
    for (let r = m - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < m; k++) s -= A[r][k] * x[k]; x[r] = s / A[r][r]; }
    p = pbar.slice();
    idx.forEach((i, k) => { p[i] = Math.max(0, Math.min(pbar[i], x[k])); });
  }
  return { p, wave, pbar };
}

function debtrankRun(Lam, h0, variant, steps = 30) {
  const n = h0.length;
  let h = h0.slice(), prev = new Array(n).fill(0);
  const hist = [h.slice()];
  let state = h0.map((v) => (v > 0 ? 1 : 0));
  for (let t = 0; t < steps; t++) {
    let nh;
    if (variant === "original") {
      if (!state.includes(1)) { hist.push(h.slice()); continue; }
      nh = h.map((v, i) => Math.min(1, v + state.reduce((s, st, j) => s + (st === 1 ? Math.min(1, Lam[i][j]) * h[j] : 0), 0)));
      state = state.map((st, i) => (st === 1 ? 2 : st === 0 && nh[i] > 0 ? 1 : st));
    } else {
      const dh = h.map((v, i) => v - prev[i]);
      nh = h.map((v, i) => Math.min(variant === "linear" ? Infinity : 1, v + Lam[i].reduce((s, l, j) => s + l * dh[j], 0)));
      prev = h;
    }
    h = nh;
    hist.push(h.slice());
  }
  return hist;
}

function poissonPk(z) {
  const kmax = Math.ceil(z + 12 * Math.sqrt(z + 1) + 20);
  const pk = [Math.exp(-z)];
  for (let k = 1; k <= kmax; k++) pk.push(pk[k - 1] * z / k);
  return pk;
}

function gkAnalytic(z, A, K) {
  const pk = poissonPk(z);
  let br = 0;
  pk.forEach((p, j) => { if (j >= 1 && A / j >= K * (1 - 1e-12)) br += j * p; });
  if (br <= 1 || z <= 0) return 0;
  const w = br / z;
  let u = 0;
  for (let it = 0; it < 10000; it++) { const un = 1 - w + w * Math.exp(-z * (1 - u)); if (Math.abs(un - u) < 1e-13) { u = un; break; } u = un; }
  return 1 - Math.exp(-z * (1 - u));
}

function erGiant(z) {
  if (z <= 1) return 0;
  let S = 0.5;
  for (let i = 0; i < 5000; i++) { const s2 = 1 - Math.exp(-z * S); if (Math.abs(s2 - S) < 1e-14) return s2; S = s2; }
  return S;
}

function newmanZiff(n, z0, runs, seed) {
  const rng = new Xoshiro128(seed);
  const p = z0 / (n - 1);
  const edges = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (rng.random() < p) edges.push([i, j]);
  const M = edges.length;
  const S = new Float64Array(M + 1);
  for (let r = 0; r < runs; r++) {
    const parent = Int32Array.from({ length: n }, (_, i) => i), size = new Int32Array(n).fill(1);
    const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    const order = Array.from({ length: M }, (_, i) => i);
    for (let i = M - 1; i > 0; i--) { const j = Math.floor(rng.random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    let largest = 1;
    S[0] += 1 / n;
    for (let m = 0; m < M; m++) {
      let [a, b] = edges[order[m]];
      a = find(a); b = find(b);
      if (a !== b) { if (size[a] < size[b]) [a, b] = [b, a]; parent[b] = a; size[a] += size[b]; largest = Math.max(largest, size[a]); }
      S[m + 1] += largest / n;
    }
  }
  for (let m = 0; m <= M; m++) S[m] /= runs;
  const lgam = (x) => { // Lanczos log-gamma
    const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
      12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgam(1 - x);
    x -= 1; let a = c[0]; const t = x + g + 0.5;
    for (let i = 1; i < g + 2; i++) a += c[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  };
  const grid = Array.from({ length: 41 }, (_, k) => k / 40);
  const giant = grid.map((phi) => {
    if (phi <= 0) return S[0];
    if (phi >= 1) return S[M];
    const lw = Array.from({ length: M + 1 }, (_, m) => lgam(M + 1) - lgam(m + 1) - lgam(M - m + 1) + m * Math.log(phi) + (M - m) * Math.log1p(-phi));
    const mx = Math.max(...lw);
    let num = 0, den = 0;
    for (let m = 0; m <= M; m++) { const w = Math.exp(lw[m] - mx); num += w * S[m]; den += w; }
    return num / den;
  });
  return { grid, giant, edges: M };
}

// ---------------------------------------------------------------- cards
const SECTIONS = [["net", "Networks"], ["clear", "Clearing and cascades"], ["fire", "Fire sales and cross-holdings"],
  ["perc", "Percolation"], ["prod", "Production networks"], ["markov", "Markov chains"], ["credit", "Credit risk"],
  ["recon", "Reconstructing networks"]];

export function mathView(panel, store) {
  const nav = h("div.cs-mathnav", { role: "navigation", "aria-label": "Math lab sections" });
  panel.append(h("p", { style: { marginBottom: "10px" } },
    "Each card is a small, exactly solvable version of an algorithm in the package, recomputed in your browser as you move the controls, with its intermediate steps shown. Derivations: docs/math/ in the repository."), nav);
  const grids = {};
  for (const [id, title] of SECTIONS) {
    const head = h("h3.cs-mathsec", { id: `cs-math-${id}` }, title);
    grids[id] = h("div.cs-mathgrid");
    const chip = h("button.cs-chip", { type: "button" }, title);
    chip.addEventListener("click", () => head.scrollIntoView({ behavior: "smooth", block: "start" }));
    nav.append(chip);
    panel.append(head, grids[id]);
  }
  // cards that need the example inputs in data/math.json fill their slots once it has loaded
  const slot = (wide = false) => h(`div.cs-card${wide ? ".cs-span" : ""}`, {}, h("p.cs-loading", {}, "Loading…"));
  const s = { cent: slot(true), comp: slot(true), rv: slot(true), glt: slot(true), egj: slot(true), logm: slot(true), inf: slot(),
    merton: slot(), vas: slot(), recon: slot(true) };
  grids.net.append(s.cent, s.comp);
  grids.clear.append(enCard(), debtrankCard(), s.rv);
  grids.fire.append(s.glt, s.egj);
  grids.perc.append(percolationCard(), gkCard(store));
  grids.prod.append(leontiefCard());
  grids.markov.append(markovCard(store), s.inf, s.logm);
  grids.credit.append(s.merton, s.vas);
  grids.recon.append(s.recon);
  store.json("data/math.json").then((mj) => {
    const ex = mj.examples;
    const put = (el, make) => {
      try { el.replaceWith(make()); } catch (e) { el.replaceWith(h("div.cs-card", {}, h("p.cs-error", {}, `Card failed: ${e.message}`))); }
    };
    put(s.cent, () => More.centralityCard(ex.centrality));
    put(s.comp, () => More.componentsCard(ex.components));
    put(s.rv, () => More.rvCard(ex.clearing));
    put(s.glt, () => More.gltCard(ex.firesale));
    put(s.egj, () => More.egjCard(ex.crosshold));
    put(s.inf, () => More.infectiousCard(ex.infectious));
    put(s.logm, () => More.logmCard(mj.logm));
    put(s.merton, () => More.mertonCard(ex.merton));
    put(s.vas, () => More.vasicekCard(ex.vasicek));
    put(s.recon, () => More.reconCard(ex.recon));
  }).catch((e) => {
    for (const el of Object.values(s)) el.replaceWith(h("div.cs-card", {}, h("p.cs-error", {}, `Math lab data unavailable: ${e.message}`)));
  });
  return {};
}

function enCard() {
  const L = [[0, 6, 4, 0], [2, 0, 5, 3], [3, 3, 0, 4], [5, 2, 3, 0]];
  const e = [1.0, 3.0, 4.0, 6.0];
  const names = ["Bank A", "Bank B", "Bank C", "Bank D"];
  const chart = h("div"), tbl = h("div"), note = h("p.cs-note");
  const sl = slider("Outside assets of bank A", { min: 0, max: 10, step: 0.1, value: e[0], format: (v) => v.toFixed(1), onInput: (v) => { e[0] = v; draw(); } });
  const sl2 = slider("Outside assets of bank B", { min: 0, max: 10, step: 0.1, value: e[1], format: (v) => v.toFixed(1), onInput: (v) => { e[1] = v; draw(); } });
  function draw() {
    const { path, pbar } = picard(L, e, 30);
    const f = fda(L, e);
    lineChart(chart, { x: path.map((_, k) => k), series: names.map((nm, i) => ({ name: nm, values: path.map((p) => p[i]) })),
      xFormat: (v) => `iteration ${v}`, yFormat: (v) => v.toFixed(1), height: 210, markers: false });
    clear(tbl);
    tbl.append(table([{ label: "Bank", key: "n" }, { label: "Owes", key: "o", num: true }, { label: "Pays", key: "p", num: true },
      { label: "Default", key: "d" }], names.map((nm, i) => ({ n: nm, o: pbar[i].toFixed(2), p: f.p[i].toFixed(2),
      d: f.wave[i] === 0 ? "no" : f.wave[i] === 1 ? "fundamental" : `contagious (step ${f.wave[i]})` }))));
    const tot = e.reduce((a, b) => a + b, 0);
    note.textContent = `Picard iterates fall monotonically to the same clearing vector the fictitious-default algorithm finds exactly. Total net worth after clearing = total outside assets = ${tot.toFixed(1)} (Eisenberg-Noe has no deadweight losses).`;
  }
  draw();
  return card("Clearing payments (Eisenberg-Noe)", M("<mi>p</mi><mo>=</mo><mo>min</mo><mo>(</mo><mover><mi>p</mi><mo>‾</mo></mover><mo>,</mo><mspace width='0.3em'/><mi>e</mi><mo>+</mo><msup><mi>Π</mi><mo>⊤</mo></msup><mi>p</mi><mo>)</mo>"),
    sl.el, sl2.el, chart, tbl, note);
}

function debtrankCard() {
  let w = 0.6, h0 = 0.5;
  const chart = h("div"), chart2 = h("div"), note = h("p.cs-note");
  const s1 = slider("Leverage weight on each link (cycle of 3)", { min: 0.1, max: 1.5, step: 0.05, value: w, format: (v) => v.toFixed(2), onInput: (v) => { w = v; draw(); } });
  const s2 = slider("Initial loss of node 1", { min: 0.05, max: 1, step: 0.05, value: h0, format: (v) => fmt.pct(v, 0), onInput: (v) => { h0 = v; draw(); } });
  function draw() {
    const Lam = [[0, 0, w], [w, 0, 0], [0, w, 0]];
    const o = debtrankRun(Lam, [h0, 0, 0], "original", 12);
    const d = debtrankRun(Lam, [h0, 0, 0], "differential", 12);
    const x = o.map((_, k) => k);
    lineChart(chart, { x, series: [0, 1, 2].map((i) => ({ name: `node ${i + 1}`, values: o.map((r) => r[i]) })), xFormat: (v) => `step ${v}`, yFormat: (v) => fmt.pct(v, 0), height: 180, yMin: 0, yMax: 1 });
    lineChart(chart2, { x, series: [0, 1, 2].map((i) => ({ name: `node ${i + 1}`, values: d.map((r) => r[i]) })), xFormat: (v) => `step ${v}`, yFormat: (v) => fmt.pct(v, 0), height: 180, yMin: 0, yMax: 1 });
    const g = 1 / (1 - w ** 3);
    note.textContent = w < 1
      ? `Spectral radius ρ(Λ) = ${w.toFixed(2)} < 1, so without the 100% cap the differential model converges to (I − Λ)⁻¹h(0) = ` +
        `${fmt.pct(h0 * g, 0)}, ${fmt.pct(h0 * w * g, 0)}, ${fmt.pct(h0 * w * w * g, 0)} for nodes 1-3 (capped values shown in the chart).`
      : `Spectral radius ρ(Λ) = ${w.toFixed(2)} ≥ 1: the linear series diverges - only the cap at 100% stops the differential cascade.`;
  }
  draw();
  return card("DebtRank: propagate once, or every increment?", M("<msub><mi>h</mi><mi>i</mi></msub><mo>(</mo><mi>t</mi><mo>+</mo><mn>1</mn><mo>)</mo><mo>=</mo><mo>min</mo><mo>(</mo><mn>1</mn><mo>,</mo><msub><mi>h</mi><mi>i</mi></msub><mo>(</mo><mi>t</mi><mo>)</mo><mo>+</mo><munder><mo>∑</mo><mi>j</mi></munder><msub><mi>Λ</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mi>Δ</mi><msub><mi>h</mi><mi>j</mi></msub><mo>)</mo>"),
    s1.el, s2.el, h("h4", {}, "Original (each node passes distress on once)"), chart, h("h4", {}, "Differential (every increment echoes)"), chart2, note);
}

function percolationCard() {
  let n = 800, z0 = 6;
  const chart = h("div"), note = h("p.cs-note");
  const run = h("button.cs-btn", { type: "button" }, "Simulate");
  const s1 = slider("Nodes", { min: 200, max: 2000, step: 100, value: n, format: String, onInput: (v) => { n = v; } });
  const s2 = slider("Mean degree before percolation", { min: 1.5, max: 12, step: 0.5, value: z0, format: (v) => v.toFixed(1), onInput: (v) => { z0 = v; } });
  run.addEventListener("click", draw);
  function draw() {
    const t0 = performance.now();
    const nz = newmanZiff(n, z0, 8, 20261128);
    const theory = nz.grid.map((phi) => erGiant(phi * z0));
    lineChart(chart, { x: nz.grid, series: [{ name: "Newman-Ziff (8 runs)", values: nz.giant }, { name: "Theory S = 1 − e^(−φzS)", values: theory, dash: true }],
      xFormat: (v) => `φ = ${v.toFixed(2)}`, yFormat: (v) => fmt.pct(v, 0), height: 220, yMin: 0, yMax: 1 });
    note.textContent = `Giant component appears at φ = 1/z = ${(1 / z0).toFixed(3)}. ${nz.edges} edges, every occupation level from one pass with union-find (${(performance.now() - t0).toFixed(0)} ms).`;
  }
  draw();
  return card("Percolation: when does the giant component appear?", M("<mi>u</mi><mo>=</mo><mn>1</mn><mo>−</mo><mi>φ</mi><mo>+</mo><mi>φ</mi><msub><mi>G</mi><mn>1</mn></msub><mo>(</mo><mi>u</mi><mo>)</mo><mo>,</mo><mspace width='1em'/><mi>S</mi><mo>=</mo><mn>1</mn><mo>−</mo><msub><mi>G</mi><mn>0</mn></msub><mo>(</mo><mi>u</mi><mo>)</mo>"),
    s1.el, s2.el, run, chart, note);
}

function gkCard(store) {
  let A = 0.2, K = 0.04;
  const chart = h("div"), note = h("p.cs-note");
  const s1 = slider("Interbank assets (share of assets)", { min: 0.05, max: 0.4, step: 0.01, value: A, format: (v) => fmt.pct(v, 0), onInput: (v) => { A = v; draw(); } });
  const s2 = slider("Capital (share of assets)", { min: 0.01, max: 0.12, step: 0.005, value: K, format: (v) => fmt.pct(v, 1), onInput: (v) => { K = v; draw(); } });
  let mc = null;
  store.json("data/research.json").then((r) => { mc = r.s1; draw(); }).catch(() => {});
  function draw() {
    const zs = Array.from({ length: 49 }, (_, k) => 0.25 + k * 0.25);
    const series = [{ name: "analytic (your parameters)", values: zs.map((z) => gkAnalytic(z, A, K)) }];
    if (mc && Math.abs(A - 0.2) < 1e-9 && Math.abs(K - 0.04) < 1e-9) {
      series.push({ name: "simulated (n = 1000)", values: zs.map((z) => { const r = mc.find((x) => Math.abs(x.z - z) < 1e-9); return r ? r.p_global_mc : NaN; }) });
    }
    lineChart(chart, { x: zs, series, xFormat: (v) => `z = ${v}`, yFormat: (v) => fmt.pct(v, 0), height: 220, yMin: 0, yMax: 1, markers: series.length > 1 });
    note.textContent = `A bank fails after one counterparty default when A/j ≥ K, i.e. with j ≤ ${Math.floor(A / K + 1e-9)} debtors. Simulated points appear at the baseline (20%, 4%).`;
  }
  draw();
  return card("The contagion window (Gai-Kapadia)", M("<mi>Pr</mi><mo>(</mo><mtext>global cascade</mtext><mo>)</mo><mo>=</mo><mn>1</mn><mo>−</mo><msup><mi>e</mi><mrow><mo>−</mo><mi>z</mi><mo>(</mo><mn>1</mn><mo>−</mo><mi>u</mi><mo>)</mo></mrow></msup><mo>,</mo><mspace width='0.6em'/><mi>u</mi><mo>=</mo><mn>1</mn><mo>−</mo><mi>w</mi><mo>+</mo><mi>w</mi><msup><mi>e</mi><mrow><mo>−</mo><mi>z</mi><mo>(</mo><mn>1</mn><mo>−</mo><mi>u</mi><mo>)</mo></mrow></msup>"),
    s1.el, s2.el, chart, note);
}

function markovCard(store) {
  const chart = h("div"), note = h("p.cs-note"), gch = h("div");
  let grade = 4;
  let N = 10, p = 0.48;
  const sel = h("select", { "aria-label": "Rating" });
  store.json("data/math.json").then((mj) => {
    const sp = mj.sp;
    sp.states.slice(0, -1).forEach((s, i) => sel.append(h("option", { value: String(i), selected: i === grade }, s)));
    sel.addEventListener("change", () => { grade = Number(sel.value); draw(sp); });
    draw(sp);
  }).catch(() => { note.textContent = "Rating data unavailable."; });
  function draw(sp) {
    const hz = Array.from({ length: 10 }, (_, k) => k + 1);
    lineChart(chart, { x: hz, series: [
      { name: "2025 one-year matrix, powered", values: sp.cum_pd_from_1y[grade] },
      { name: "annualised 10-year cohort", values: sp.cum_pd_annualised[grade] },
      { name: "observed 10-year cohort", values: hz.map((t) => (t === 10 ? sp.cohort_10y_pd[grade] : t === 3 ? sp.cohort_3y_pd[grade] : NaN)) },
    ], xFormat: (v) => `${v} years`, yFormat: (v) => fmt.pct(v, 1), height: 220, markers: true });
    note.textContent = `${sp.states[grade]}: the 2025 one-year cohort alone is too small for rare moves (all 4 AAA issuers stayed AAA, so AAA looks absorbing). The 10-year matrix has a negative eigenvalue (${sp.eig_P10[0]}), so no exact one-year generator exists; the regularised root is shown.`;
    gr();
  }
  const sN = slider("Gambler's ruin: target N", { min: 4, max: 30, step: 1, value: N, format: String, onInput: (v) => { N = v; gr(); } });
  const sp2 = slider("Probability of a step up", { min: 0.3, max: 0.7, step: 0.01, value: p, format: (v) => v.toFixed(2), onInput: (v) => { p = v; gr(); } });
  function gr() {
    // fundamental-matrix absorption probabilities by Gaussian elimination vs the closed form
    const n = N - 1;
    const A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0) - (j === i + 1 ? p : j === i - 1 ? 1 - p : 0)));
    const b = Array.from({ length: n }, (_, i) => (i === n - 1 ? p : 0));
    for (let c = 0; c < n; c++) { for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; } }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < n; k++) s -= A[r][k] * x[k]; x[r] = s / A[r][r]; }
    const q = 1 - p, rr = q / p;
    const closed = x.map((_, k) => (Math.abs(p - 0.5) < 1e-12 ? (k + 1) / N : (1 - rr ** (k + 1)) / (1 - rr ** N)));
    lineChart(gch, { x: x.map((_, k) => k + 1), series: [{ name: "B = N R (solved)", values: x }, { name: "closed form", values: closed, dash: true }],
      xFormat: (v) => `start at ${v}`, yFormat: (v) => fmt.pct(v, 0), height: 180, yMin: 0, yMax: 1 });
  }
  return card("Absorbing Markov chains", M("<mi>N</mi><mo>=</mo><msup><mrow><mo>(</mo><mi>I</mi><mo>−</mo><mi>Q</mi><mo>)</mo></mrow><mrow><mo>−</mo><mn>1</mn></mrow></msup><mo>,</mo><mspace width='0.6em'/><mi>B</mi><mo>=</mo><mi>N</mi><mi>R</mi><mo>,</mo><mspace width='0.6em'/><mi>t</mi><mo>=</mo><mi>N</mi><mn>𝟏</mn>"),
    h("div.cs-ctl", {}, h("label", {}, "Rating (S&P Form NRSRO Exhibit 1)"), sel), chart, note, h("h4", {}, "Known answer: gambler's ruin"), sN.el, sp2.el, gch);
}

function leontiefCard() {
  let a = 0.3;
  const chart = h("div"), note = h("p.cs-note");
  const s1 = slider("Chips needed per $ of electronics", { min: 0.05, max: 0.95, step: 0.05, value: a, format: (v) => v.toFixed(2), onInput: (v) => { a = v; draw(); } });
  function draw() {
    // three industries: chips, electronics, autos; A[i][j] = input from i per $ of j
    const A = [[0.05, a, 0.08], [0.02, 0.1, 0.15], [0, 0.02, 0.1]];
    const rho = spectral3(A);
    const f = [0, 0, 1]; // $1 of final demand for autos
    let term = f.slice(), total = f.slice();
    const rounds = [[...total]];
    for (let k = 0; k < 14; k++) {
      term = [0, 1, 2].map((i) => [0, 1, 2].reduce((s, j) => s + A[i][j] * term[j], 0));
      total = total.map((v, i) => v + term[i]);
      rounds.push([...total]);
    }
    lineChart(chart, { x: rounds.map((_, k) => k), series: ["chips", "electronics", "autos"].map((nm, i) => ({ name: nm, values: rounds.map((r) => r[i]) })),
      xFormat: (v) => `round ${v}`, xTicks: [0, 2, 4, 6, 8, 10, 12, 14], yFormat: (v) => `$${v.toFixed(3)}`, height: 210 });
    note.textContent = `Output needed per $1 of car demand; each round adds the inputs of the previous round. Spectral radius of A = ${rho.toFixed(3)} (< 1, so the series converges to (I − A)⁻¹f). Direct chip input of autos: $0.08; with the network: $${rounds[rounds.length - 1][0].toFixed(3)}.`;
  }
  function spectral3(A) { let v = [1, 1, 1], lam = 0; for (let k = 0; k < 200; k++) { const w = [0, 1, 2].map((i) => A[i].reduce((s, x, j) => s + x * v[j], 0)); lam = Math.hypot(...w) / Math.hypot(...v); v = w.map((x) => x / Math.hypot(...w)); } return lam; }
  draw();
  // the only card in its section: full width, with the chart beside the controls
  return spanCard("Input-output multipliers (Leontief)", h("div.cs-grid2e", {},
    h("div.cs-stack", {}, M("<mi>x</mi><mo>=</mo><msup><mrow><mo>(</mo><mi>I</mi><mo>−</mo><mi>A</mi><mo>)</mo></mrow><mrow><mo>−</mo><mn>1</mn></mrow></msup><mi>f</mi><mo>=</mo><mo>(</mo><mi>I</mi><mo>+</mo><mi>A</mi><mo>+</mo><msup><mi>A</mi><mn>2</mn></msup><mo>+</mo><mo>…</mo><mo>)</mo><mi>f</mi>"),
      s1.el, note), chart));
}
