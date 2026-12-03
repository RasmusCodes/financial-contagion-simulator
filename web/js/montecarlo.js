// @ts-check
/**
 * Portable Monte Carlo (Gaussian factor copula + contagion engine), bit-compatible with
 * src/fcsim/simulate/portable.py: same generator, same draw order (global factor, sector factors, one
 * idiosyncratic normal per node, path by path), same thresholds (AS241).
 */
import { emptyShock, runEngine } from "./engine.js";
import { Xoshiro128, ppnd16 } from "./rng.js";

/** Per-agent PD, asset volatility and sector index from the agents' node records (mirrors mc_meta_from_payload). */
export function metaFromAgents(agents) {
  const sectors = [...new Set(agents.map((n) => n.sector || ""))];
  return { pd: agents.map((n) => (n.attrs && Number.isFinite(n.attrs.pd) ? n.attrs.pd : NaN)),
    asset_vol: agents.map((n) => (n.attrs && Number.isFinite(n.attrs.asset_vol) ? n.attrs.asset_vol : NaN)),
    sector: agents.map((n) => sectors.indexOf(n.sector || "")) };
}

export function wilson(k, n, z = 1.959963984540054) {
  if (n === 0) return [NaN, NaN];
  const p = k / n, den = 1 + z * z / n;
  const centre = (p + z * z / (2 * n)) / den;
  const half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den;
  return [k === 0 ? 0 : Math.max(0, centre - half), k === n ? 1 : Math.min(1, centre + half)];
}

/**
 * @param inp engine inputs (prepare())
 * @param cfg {n_paths, seed, mode: "pd"|"asset", rho_global, rho_sector, pd_default, asset_vol_default,
 *             systemic_threshold}
 * @param meta {pd: number[], asset_vol: number[], sector: number[]} per engine agent
 * @param baseShock optional deterministic shock applied on every path
 */
export function runMonteCarlo(inp, prm, cfg, meta, baseShock = null, onProgress = null) {
  const n = inp.n, K = inp.K, N = cfg.n_paths;
  const rng = new Xoshiro128(cfg.seed);
  const sector = meta.sector || new Array(n).fill(0);
  let S = 1;
  for (const s of sector) S = Math.max(S, s + 1);
  const rg = cfg.rho_global, rs = cfg.rho_sector, ri = Math.sqrt(1 - rg - rs);
  const sg = Math.sqrt(rg), ss = Math.sqrt(rs);
  const finite = new Uint8Array(n);
  let E0sum = 0;
  for (let i = 0; i < n; i++) {
    finite[i] = Number.isFinite(inp.equity[i]) && !inp.no_default[i] ? 1 : 0;
    if (finite[i]) E0sum += inp.equity[i];
  }
  const thr = new Float64Array(n), vol = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const pd = meta.pd && Number.isFinite(meta.pd[i]) ? meta.pd[i] : cfg.pd_default;
    thr[i] = ppnd16(Math.min(Math.max(pd, 1e-8), 0.999));
    vol[i] = meta.asset_vol && Number.isFinite(meta.asset_vol[i]) ? meta.asset_vol[i] : cfg.asset_vol_default;
  }
  const nDef = new Int32Array(N), nCont = new Int32Array(N), nFund = new Int32Array(N);
  const loss = new Float64Array(N), freq = new Float64Array(n), ffreq = new Float64Array(n);
  const X = new Float64Array(n), zs = new Float64Array(S);
  for (let p = 0; p < N; p++) {
    const zg = rng.normal();
    for (let s = 0; s < S; s++) zs[s] = rng.normal();
    for (let i = 0; i < n; i++) X[i] = sg * zg + ss * zs[sector[i]] + ri * rng.normal();
    const sh = baseShock ? cloneShock(baseShock) : emptyShock(n, K);
    const fund = new Uint8Array(n);
    if (cfg.mode === "asset") {
      for (let i = 0; i < n; i++) {
        if (!finite[i]) continue;
        sh.equity_hit[i] += -vol[i] * X[i] * inp.total_assets[i];
        if (sh.initial_default[i] || inp.equity[i] - sh.equity_hit[i] <= 0) fund[i] = 1;
      }
    } else {
      for (let i = 0; i < n; i++) if (finite[i] && X[i] <= thr[i]) { fund[i] = 1; sh.initial_default[i] = 1; }
    }
    const res = runEngine(inp, sh, prm, false);
    let d = 0, f = 0, c = 0, l = 0;
    for (let i = 0; i < n; i++) {
      if (!finite[i]) continue;
      if (res.defaulted[i]) { d++; freq[i]++; if (!fund[i]) c++; }
      if (fund[i]) { f++; ffreq[i]++; }
      l += Math.min(Math.max(res.loss[i], 0), inp.equity[i]);
    }
    nDef[p] = d; nFund[p] = f; nCont[p] = c; loss[p] = E0sum > 0 ? l / E0sum : 0;
    if (onProgress && (p + 1) % 50 === 0) onProgress(p + 1);
  }
  for (let i = 0; i < n; i++) { freq[i] /= N; ffreq[i] /= N; }
  return { n_defaults: nDef, contagion_defaults: nCont, fundamental_defaults: nFund, equity_loss_pct: loss,
    node_default_freq: freq, node_fundamental_freq: ffreq, config: cfg };
}

function cloneShock(s) {
  return { initial_default: Uint8Array.from(s.initial_default), equity_hit: Float64Array.from(s.equity_hit),
    capacity_cut: Float64Array.from(s.capacity_cut), liquidity_outflow: Float64Array.from(s.liquidity_outflow),
    asset_return: Float64Array.from(s.asset_return), label: s.label };
}

export function summarize(mc, threshold = 0.1) {
  const N = mc.n_defaults.length;
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const sd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / Math.max(a.length - 1, 1)); };
  const ci = (a) => { const m = mean(a), se = sd(a) / Math.sqrt(a.length); return { mean: m, se, lo: m - 1.96 * se, hi: m + 1.96 * se }; };
  const cont = Array.from(mc.contagion_defaults);
  const loss = Array.from(mc.equity_loss_pct);
  const kAny = cont.filter((x) => x > 0).length;
  const kSys = loss.filter((x) => x >= threshold).length;
  const sorted = loss.slice().sort((a, b) => a - b);
  const q = (pp) => sorted[Math.min(N - 1, Math.floor(pp * N))];
  const tail = sorted.slice(Math.floor(0.95 * N));
  const atLeast = {};
  for (const k of [1, 2, 5, 10]) { const c = cont.filter((x) => x >= k).length; atLeast[k] = { p: c / N, ci: wilson(c, N) }; }
  return {
    n_paths: N, mean_defaults: ci(Array.from(mc.n_defaults)), mean_contagion_defaults: ci(cont),
    mean_equity_loss_pct: ci(loss), p_any_contagion: { p: kAny / N, ci: wilson(kAny, N) },
    p_systemic_event: { p: kSys / N, ci: wilson(kSys, N), threshold }, loss_q95: q(0.95), loss_q99: q(0.99),
    expected_shortfall_95: tail.length ? mean(tail) : NaN, p_cascade_at_least: atLeast,
    contagion_multiplier: Array.from(mc.n_defaults).reduce((a, b) => a + b, 0) /
      Math.max(Array.from(mc.fundamental_defaults).reduce((a, b) => a + b, 0), 1),
  };
}

export function pairedDifference(a, b, field = "equity_loss_pct") {
  const x = Array.from(a[field]), y = Array.from(b[field]);
  const d = x.map((v, i) => y[i] - v);
  const m = d.reduce((s, v) => s + v, 0) / d.length;
  const vd = d.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(d.length - 1, 1);
  const vx = varOf(x), vy = varOf(y);
  const se = Math.sqrt(vd / d.length);
  return { mean: m, se, lo: m - 1.96 * se, hi: m + 1.96 * se,
    variance_reduction_vs_independent: vx + vy > 0 ? 1 - vd / (vx + vy) : NaN };
}

function varOf(a) {
  const m = a.reduce((s, v) => s + v, 0) / a.length;
  return a.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(a.length - 1, 1);
}
