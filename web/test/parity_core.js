// Parity checks of the browser engine against Python reference values (shared by Node and browser runners).
import { applyIntervention, applyShocks, prepare, runEngine, systemSummary, systemicImportance } from "../js/engine.js";
import { metaFromAgents, runMonteCarlo, summarize } from "../js/montecarlo.js";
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
  return out;
}
