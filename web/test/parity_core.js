// Parity checks of the browser engine against Python reference values (shared by Node and browser runners).
import { applyIntervention, applyShocks, prepare, runEngine, systemSummary, systemicImportance } from "../js/engine.js";
import { metaFromAgents, runMonteCarlo, summarize } from "../js/montecarlo.js";
import * as MC from "../js/mathcore.js";
import { Xoshiro128, ppnd16 } from "../js/rng.js";

const close = (a, b, rel = 1e-9, abs = 1e-9) => {
  if (a === null || b === null || a === undefined || b === undefined) return a === b || (a === null && !Number.isFinite(b));
  if (!Number.isFinite(a) || !Number.isFinite(b)) return a === b || (Number.isNaN(a) && Number.isNaN(b));
  return Math.abs(a - b) <= abs + rel * Math.abs(b);
};

export function runParity(payloads, vectors) {
  const out = [];
  const check = (name, ok, detail = "") => out.push({ name, ok: !!ok, detail });
  for (const [seed, v] of Object.entries(vectors.rng)) {
    const r = new Xoshiro128(Number(seed));
    const u = v.u32.map(() => r.nextU32());
    check(`rng u32 seed ${seed}`, u.every((x, k) => x === v.u32[k]), u.join(","));
    const r2 = new Xoshiro128(Number(seed));
    const z = v.normal.map(() => r2.normal());
    check(`rng normal seed ${seed}`, z.every((x, k) => close(x, v.normal[k], 1e-12, 1e-14)));
  }
  check("ppnd16", vectors.ppnd16.every(([p, q]) => close(ppnd16(p), q, 1e-13, 1e-15)));
  const inputs = {};
  for (const [file, p] of Object.entries(payloads)) inputs[file] = prepare(p.engine);
  const metaOf = (p) => p.agents.map((k) => p.nodes[k]);
  for (const c of vectors.engine) {
    const p = payloads[c.file];
    let inp = inputs[c.file];
    if (c.intervention) inp = applyIntervention(inp, c.intervention[0], c.intervention[1]);
    const prm = { ...p.params, ...(c.params || {}) };
    const st = applyShocks(inp, metaOf(p), c.shocks, prm, p.nodes.filter((n) => n.kind === "asset_class"));
    const res = runEngine(inp, st, prm, false);
    const R = c.result;
    const bad = [];
    for (let i = 0; i < inp.n; i++) {
      if (res.defaulted[i] !== R.defaulted[i]) bad.push(`defaulted[${i}]`);
      if (res.default_round[i] !== R.default_round[i]) bad.push(`round[${i}]`);
      if (res.cause[i] !== R.cause[i]) bad.push(`cause[${i}] ${res.cause[i]} vs ${R.cause[i]}`);
      if (R.equity[i] !== null && !close(res.equity[i], R.equity[i], 1e-9, 1e-6)) bad.push(`equity[${i}] ${res.equity[i]} vs ${R.equity[i]}`);
      if (!close(res.capacity[i], R.capacity[i], 1e-9, 1e-12)) bad.push(`capacity[${i}]`);
      if (!close(res.activity[i], R.activity[i], 1e-9, 1e-12)) bad.push(`activity[${i}]`);
      if (!close(res.unmet_liquidity[i], R.unmet[i], 1e-9, 1e-6)) bad.push(`unmet[${i}]`);
    }
    for (let k = 0; k < R.prices.length; k++) if (!close(res.prices[k], R.prices[k], 1e-9, 1e-12)) bad.push(`price[${k}]`);
    if (res.rounds !== R.rounds) bad.push(`rounds ${res.rounds} vs ${R.rounds}`);
    const sys = systemSummary(inp, res, st);
    for (const k of ["n_defaults", "contagion_defaults", "rounds"]) if (sys[k] !== R.system[k]) bad.push(`system.${k}`);
    for (const k of ["equity_loss_pct", "defaulted_assets_pct", "liquidity_shortfall", "fire_sale_volume"])
      if (!close(sys[k], R.system[k], 1e-9, 1e-6)) bad.push(`system.${k} ${sys[k]} vs ${R.system[k]}`);
    check(`engine ${c.file} :: ${c.label}`, bad.length === 0, bad.slice(0, 4).join("; "));
  }
  for (const s of vectors.si) {
    const p = payloads[s.file];
    const si = systemicImportance(inputs[s.file], p.params);
    const okk = ["impact_equity_loss_pct", "impact_defaults", "impact_mean_rel_loss", "impact_max_rel_loss", "vulnerability"].every((k) =>
      s[k].every((v, i) => (v === null ? Number.isNaN(si[k][i]) : close(si[k][i], v, 1e-9, 1e-9))));
    check(`systemic importance ${s.file}`, okk);
  }
  for (const m of vectors.mc) {
    const p = payloads[m.file];
    const mc = runMonteCarlo(inputs[m.file], p.params, m.cfg, m.meta);
    const same = Array.from(mc.n_defaults).every((v, i) => v === m.n_defaults[i]) &&
      Array.from(mc.contagion_defaults).every((v, i) => v === m.contagion_defaults[i]) &&
      Array.from(mc.equity_loss_pct).every((v, i) => close(v, m.equity_loss_pct[i], 1e-9, 1e-12)) &&
      (!m.node_fundamental_freq || Array.from(mc.node_fundamental_freq).every((v, i) => close(v, m.node_fundamental_freq[i], 1e-12, 1e-12)));
    check(`monte carlo ${m.file} mode=${m.cfg.mode} seed=${m.cfg.seed}`, same);
    if (m.summary) {
      const s = summarize(mc, m.cfg.systemic_threshold ?? 0.1), R = m.summary, bad = [];
      for (const k of ["mean_defaults", "mean_contagion_defaults", "mean_equity_loss_pct"])
        for (const f of ["mean", "se", "lo", "hi"]) if (!close(s[k][f], R[k][f], 1e-9, 1e-12)) bad.push(`${k}.${f}`);
      for (const k of ["p_any_contagion", "p_systemic_event"]) {
        if (!close(s[k].p, R[k].p, 1e-12, 1e-12)) bad.push(`${k}.p`);
        if (!s[k].ci.every((v, i) => close(v, R[k].ci[i], 1e-9, 1e-12))) bad.push(`${k}.ci`);
      }
      for (const k of ["loss_q95", "loss_q99", "expected_shortfall_95", "contagion_multiplier"])
        if (!close(s[k], R[k], 1e-9, 1e-12)) bad.push(k);
      for (const k of ["1", "2", "5", "10"]) if (!close(s.p_cascade_at_least[k].p, R.p_cascade_at_least[k].p, 1e-12, 1e-12)) bad.push(`at_least.${k}`);
      check(`monte carlo summary ${m.file} mode=${m.cfg.mode}`, bad.length === 0, bad.join("; "));
    }
  }
  for (const [file, meta] of Object.entries(vectors.mc_meta || {})) {
    const p = payloads[file];
    const js = metaFromAgents(metaOf(p));
    const ok = ["pd", "asset_vol"].every((k) => js[k].every((v, i) => (meta[k][i] === null ? Number.isNaN(v) : close(v, meta[k][i], 1e-15, 0))))
      && js.sector.every((v, i) => v === meta.sector[i]);
    check(`monte carlo inputs ${file}`, ok);
  }
  if (vectors.math) mathParity(vectors.math, check);
  return out;
}

/** Math lab algorithms (web/js/mathcore.js) against fcsim.mathlab.reference(). */
function mathParity({ examples: ex, reference: R }, check) {
  const vecClose = (a, b, rel = 1e-9, abs = 1e-12) => a.length === b.length && a.every((v, i) => close(v, b[i], rel, abs));
  const matClose = (A, B, rel = 1e-9, abs = 1e-12) => A.length === B.length && A.every((r, i) => vecClose(r, B[i], rel, abs));
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

  const W = ex.centrality.W, c = R.centrality;
  const rho = MC.spectralRadius(W);
  check("math: spectral radius", close(rho, c.rho, 1e-11, 1e-12), `${rho} vs ${c.rho}`);
  const ev = MC.eigenvectorCentrality(W);
  check("math: eigenvector centrality", vecClose(ev.x, c.eigenvector) && ev.err.length === c.eigenvector_iterations,
    `${ev.err.length} vs ${c.eigenvector_iterations} iterations`);
  check("math: Katz", Object.entries(c.katz).every(([f, x]) => vecClose(MC.katz(W, Number(f) / c.rho), x)));
  check("math: PageRank", Object.entries(c.pagerank).every(([d, x]) => vecClose(MC.pagerank(W, Number(d)), x, 1e-11)));
  const ht = MC.hits(W);
  check("math: HITS", vecClose(ht.hub, c.hub, 1e-8) && vecClose(ht.authority, c.authority, 1e-8));
  check("math: betweenness", vecClose(MC.betweenness(W), c.betweenness, 1e-12));
  check("math: closeness", vecClose(MC.closeness(W), c.closeness, 1e-12));

  const n = ex.components.names.length;
  const B = MC.zeros(n, n);
  for (const [i, j] of ex.components.edges) B[i][j] = 1;
  const tj = MC.tarjan(MC.adjacency(B));
  check("math: Tarjan components", same(tj.comps, R.components.scc), JSON.stringify(tj.comps));
  check("math: bow-tie", same(MC.bowtie(B), R.components.bowtie));
  const adj = MC.adjacency(B);
  check("math: Brandes per source", R.components.sources.every((src, s) => {
    const b = MC.brandesSource(adj, s);
    return same(b.order, src.order) && vecClose(b.sigma, src.sigma, 1e-12) && vecClose(b.delta, src.delta, 1e-12);
  }) && vecClose(MC.betweenness(B), R.components.betweenness, 1e-12));

  const cl = ex.clearing;
  check("math: clearing with default costs", R.clearing.every((r) => {
    const e = cl.e.slice();
    e[3] = r.eD;
    const f = MC.fictitiousDefault(cl.L, e, r.alpha, r.beta);
    const path = MC.picardPath(cl.L, e, r.alpha, r.beta);
    return vecClose(f.p, r.p) && same(f.wave, r.wave) && vecClose(f.equity, r.equity, 1e-9, 1e-9)
      && vecClose(path[path.length - 1], r.picard_last) && path.length === r.picard_steps;
  }));

  const fs = ex.firesale;
  const a = fs.holdings.map((row) => row.reduce((s, v) => s + v, 0));
  const M = fs.holdings.map((row, i) => row.map((v) => v / a[i]));
  check("math: GLT fire sales", R.firesale.every((r) => {
    const F = [0, r.shock, 0], ell = fs.ell.map((v) => v * r.scale);
    const g = MC.glt(a, fs.equity, M, F, ell);
    return close(g.AV, r.AV) && vecClose(g.S, r.S) && vecClose(g.IV, r.IV) && vecClose(g.direct, r.direct)
      && vecClose(g.spill, r.spill) && vecClose(g.sales, r.sales) && vecClose(g.impact, r.impact);
  }));
  check("math: leverage-targeting cascade", R.firesale.every((r) => {
    const F = [0, r.shock, 0], ell = fs.ell.map((v) => v * r.scale);
    const k = MC.leverageCascade(fs.holdings, fs.equity, F, ell, fs.max_rounds);
    return k.rounds === r.cascade.rounds && same(k.defaultRound, r.cascade.default_round)
      && matClose(k.pathP, r.cascade.prices, 1e-9, 1e-12) && matClose(k.pathE, r.cascade.equity, 1e-9, 1e-9);
  }));

  const ch = ex.crosshold;
  check("math: cross-holdings dependency matrix", matClose(MC.dependencyMatrix(ch.C), R.crosshold.dependency));
  check("math: cross-holdings cascade", R.crosshold.rows.every((r) => {
    const q = ch.q0.slice();
    q[0] *= 1 - r.shock;
    const g = MC.egjCascade(ch.C, ch.q0, q, r.theta, r.beta);
    return vecClose(g.v, r.v) && vecClose(g.v0, r.v0) && same(g.failureRound, r.failure_round) && g.rounds === r.rounds;
  }));

  const inf = ex.infectious;
  check("math: infectious defaults, exact chain", R.infectious.every((r) => {
    const beta = inf.pattern.map((row) => row.map((v) => v * r.b));
    const x = MC.infectiousExact(inf.lam0, beta, r.T);
    return vecClose(x.pmf, r.exact_pmf, 1e-9, 1e-13) && vecClose(x.marginal, r.exact_marginal, 1e-9, 1e-13);
  }));
  check("math: infectious defaults, mean field", R.infectious.every((r) => {
    const beta = inf.pattern.map((row) => row.map((v) => v * r.b));
    const x = MC.infectiousMeanField(inf.lam0, beta, r.T);
    return vecClose(x.pmf, r.mf_pmf, 1e-9, 1e-13) && vecClose(x.marginal, r.mf_marginal, 1e-9, 1e-13);
  }));

  check("math: Merton by Newton", R.merton.every((r) => {
    const [E, sE, D, rr, T] = r.in;
    const f = MC.solveMerton(E, sE, D, rr, T);
    return close(f.V, r.V, 1e-10) && close(f.sigmaV, r.sigma_V, 1e-10) && close(f.dd, r.dd, 1e-9)
      && close(f.pd, r.pd, 1e-8, 1e-15) && Math.abs(f.iterations - r.iterations) <= 1;
  }));
  const vs = ex.vasicek;
  check("math: Vasicek", R.vasicek.rows.every((r) =>
    vecClose(vs.z.map((z) => MC.vasicekConditional(r.pd, r.rho, z)), r.cond, 1e-9, 1e-15)
    && vecClose(vs.x.map((x) => MC.lhpCdf(x, r.pd, r.rho)), r.cdf, 1e-9, 1e-15)
    && vecClose(vs.q.map((q) => MC.lhpQuantile(q, r.pd, r.rho)), r.quantiles, 1e-9, 1e-15)));
  const pl = vs.pool;
  check("math: Vasicek finite pool (same draws)", same(MC.vasicekPool(pl.n, pl.draws, pl.seed, pl.pd, pl.rho), R.vasicek.pool_counts));

  const X = ex.recon.X;
  const ra = X.map((row) => row.reduce((s, v) => s + v, 0));
  const la = X[0].map((_, j) => X.reduce((s, row) => s + row[j], 0));
  const me = MC.maxEntropy(ra, la).X, md = MC.minDensity(ra, la).X;
  check("math: maximum entropy (RAS)", matClose(me, R.recon.max_entropy, 1e-8, 1e-9));
  check("math: minimum density", matClose(md, R.recon.min_density, 1e-9, 1e-9));
  const nl = X.flat().filter((v) => v > 0).length;
  check("math: fitness link probabilities", matClose(MC.fitnessProbabilities(ra, la, nl), R.recon.fitness_p, 1e-9, 1e-12));
  check("math: cascades on reconstructed networks", Object.entries(R.recon.cascades).every(([kappa, res]) => {
    const K = ra.map((v) => Number(kappa) * v);
    const count = (Mx) => ra.map((_, i) => MC.thresholdCascade(Mx, K, ra.map((__, k) => k === i)).defaulted.filter(Boolean).length - 1);
    return same(count(X), res.true) && same(count(me), res.max_entropy) && same(count(md), res.min_density);
  }));
}
