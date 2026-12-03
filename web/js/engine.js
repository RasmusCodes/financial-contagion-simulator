// @ts-check
/**
 * Multi-channel contagion engine - a line-by-line port of src/fcsim/simulate/engine.py (_run_engine).
 * The order of steps inside a round is part of the specification; web/test/parity.mjs checks that this port
 * reproduces the Python engine on every exported network.
 *
 * Matrices are dense, row-major Float64Arrays: M[i * n + j].
 */

export const CHANNELS = ["credit", "funding", "supply", "demand", "equity", "fire_sale"];
const LOSS_KEYS = ["initial", "credit", "operating", "equity", "fire_sale"];

/** @typedef {{n:number,K:number,ids:string[],names:string[],kind:string[],equity:Float64Array,total_assets:Float64Array,
 * liquid:Float64Array,revenue:Float64Array,margin:Float64Array,runnable:Float64Array,no_default:Uint8Array,
 * default_capacity:Float64Array,inventory_weeks:Float64Array,A:Float64Array,F:Float64Array,S:Float64Array,C:Float64Array,
 * Dm:Float64Array,H:Float64Array,holdings:Float64Array,depth:Float64Array,asset_names:string[]}} Inputs */

/** Default parameters (fcsim.simulate.engine.EngineParams). */
export function defaultParams() {
  return { lgd: 0.6, horizon_years: 0.25, disruption_weeks: 13.0, replacement: 0.0, technology: "linear",
    rollover_loss: 1.0, run_trigger: 0.5, run_rate: 0.0, receivable_days: 45.0, default_drawn_share: 0.5,
    default_input_share: 0.05, default_criticality: 0.5, depth_scale: 1.0, channels: CHANNELS.slice(), max_rounds: 60,
    tol: 1e-9 };
}

const num = (v) => (v === null || v === undefined ? Infinity : v);

/** Build typed engine inputs from the payload's `engine` block (sparse triplets -> dense). */
export function prepare(engine) {
  const n = engine.ids.length;
  const K = engine.asset_names.length;
  const dense = (trip, rows, cols) => {
    const M = new Float64Array(rows * cols);
    for (const [i, j, v] of trip) M[i * cols + j] = v;
    return M;
  };
  const arr = (a, fill = 0) => Float64Array.from(a.map((v) => (v === null || v === undefined ? fill : v)));
  return {
    n, K, ids: engine.ids, names: engine.names, kind: engine.kind,
    equity: Float64Array.from(engine.equity.map(num)),
    total_assets: arr(engine.total_assets), liquid: arr(engine.liquid), revenue: arr(engine.revenue),
    margin: arr(engine.margin), runnable: arr(engine.runnable),
    no_default: Uint8Array.from(engine.no_default.map((b) => (b ? 1 : 0))),
    // immune = can never default (governments); unknown-equity nodes are no_default but can be forced into default
    immune: Uint8Array.from((engine.immune || engine.no_default.map(() => false)).map((b) => (b ? 1 : 0))),
    default_capacity: arr(engine.default_capacity), inventory_weeks: arr(engine.inventory_weeks),
    A: dense(engine.A, n, n), F: dense(engine.F, n, n), S: dense(engine.S, n, n), C: dense(engine.C, n, n),
    Dm: dense(engine.Dm, n, n), H: dense(engine.H, n, n), holdings: dense(engine.holdings, n, K),
    depth: Float64Array.from(engine.depth.map(num)), asset_names: engine.asset_names,
  };
}

/** Deep copy of inputs (interventions never mutate the original). */
export function cloneInputs(inp) {
  const out = { ...inp };
  for (const k of ["equity", "total_assets", "liquid", "revenue", "margin", "runnable", "default_capacity",
    "inventory_weeks", "A", "F", "S", "C", "Dm", "H", "holdings", "depth"]) out[k] = Float64Array.from(inp[k]);
  out.no_default = Uint8Array.from(inp.no_default);
  out.immune = Uint8Array.from(inp.immune);
  return out;
}

export function emptyShock(n, K, label = "") {
  return { initial_default: new Uint8Array(n), equity_hit: new Float64Array(n), capacity_cut: new Float64Array(n),
    liquidity_outflow: new Float64Array(n), asset_return: new Float64Array(K), label };
}

const clip01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

/**
 * Run the engine. Returns per-node results, per-round history and parents of each default.
 * @param {Inputs} inp
 */
export function runEngine(inp, shock, prm, recordHistory = true) {
  const p = { ...defaultParams(), ...(prm || {}) };
  const ch = new Set(p.channels);
  const n = inp.n, K = inp.K;
  const E0 = inp.equity;
  const fin = new Uint8Array(n);
  for (let i = 0; i < n; i++) fin[i] = Number.isFinite(E0[i]) ? 1 : 0;
  const E = new Float64Array(n);
  for (let i = 0; i < n; i++) E[i] = E0[i] - shock.equity_hit[i];
  const loss = { initial: Float64Array.from(shock.equity_hit), credit: new Float64Array(n),
    operating: new Float64Array(n), equity: new Float64Array(n), fire_sale: new Float64Array(n) };
  const own = new Float64Array(n);
  for (let i = 0; i < n; i++) own[i] = clip01(1 - shock.capacity_cut[i]);
  let cap = Float64Array.from(own);
  let dem = new Float64Array(n).fill(1);
  let act = new Float64Array(n);
  for (let i = 0; i < n; i++) act[i] = Math.min(cap[i], dem[i]);
  const liq = Float64Array.from(inp.liquid);
  const need = Float64Array.from(shock.liquidity_outflow);
  let unmet = new Float64Array(n);
  const unmetRecord = new Float64Array(n);
  const soldVal = new Float64Array(n);
  const Hh = Float64Array.from(inp.holdings);
  const price = new Float64Array(K).fill(1);
  let anyRet = false;
  for (let k = 0; k < K; k++) if (shock.asset_return[k] !== 0) anyRet = true;
  if (K && anyRet) {
    for (let i = 0; i < n; i++) {
      let dl = 0;
      for (let k = 0; k < K; k++) dl += Hh[i * K + k] * shock.asset_return[k];
      E[i] += dl;
      loss.initial[i] -= dl;
      for (let k = 0; k < K; k++) Hh[i * K + k] *= 1 + shock.asset_return[k];
    }
    for (let k = 0; k < K; k++) price[k] *= 1 + shock.asset_return[k];
  }
  const defaulted = new Uint8Array(n);
  const rnd = new Int32Array(n).fill(-1);
  const cause = new Array(n).fill("");
  for (let i = 0; i < n; i++) {
    if (shock.initial_default[i] && !inp.immune[i]) { defaulted[i] = 1; rnd[i] = 0; cause[i] = "initial"; }
  }
  const creditApplied = new Uint8Array(n), fundingApplied = new Uint8Array(n), runStarted = new Uint8Array(n);
  const opApplied = new Float64Array(n);
  let relApplied = new Float64Array(n);
  const bite = new Float64Array(n);
  const dw = Math.max(p.disruption_weeks, 1e-9);
  for (let i = 0; i < n; i++) bite[i] = clip01(1 - inp.inventory_weeks[i] / dw);
  const scaleOp = new Float64Array(n);
  for (let i = 0; i < n; i++) scaleOp[i] = inp.revenue[i] * inp.margin[i] * p.horizon_years;
  const E0safe = new Float64Array(n);
  let eScale = 1;
  let anyFin = false;
  for (let i = 0; i < n; i++) {
    E0safe[i] = E0[i] > 0 && fin[i] ? E0[i] : NaN;
    if (fin[i]) { anyFin = true; eScale = Math.max(eScale, Math.abs(E0[i])); }
  }
  if (!anyFin) eScale = 1;
  const peck = [...Array(K).keys()].sort((a, b) => {
    const da = Number.isFinite(inp.depth[a]) ? inp.depth[a] : 1e300, db = Number.isFinite(inp.depth[b]) ? inp.depth[b] : 1e300;
    return db - da || a - b;
  });
  const parents = {};
  const history = [];
  const snap = (r) => {
    if (recordHistory) history.push({ round: r, defaulted: Uint8Array.from(defaulted), equity: Float64Array.from(E),
      activity: Float64Array.from(act), capacity: Float64Array.from(cap), prices: Float64Array.from(price),
      unmet: Float64Array.from(unmet) });
  };
  snap(0);
  let r = 0;
  const capEff = new Float64Array(n), actEff = new Float64Array(n);
  for (r = 1; r <= p.max_rounds; r++) {
    const Estart = Float64Array.from(E);
    const actStart = Float64Array.from(act);
    for (let i = 0; i < n; i++) {
      const m = defaulted[i] ? inp.default_capacity[i] : 1;
      capEff[i] = cap[i] * m;
      actEff[i] = act[i] * m;
    }
    // (1) production network
    if (ch.has("supply")) {
      const nc = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let hit = 0;
        if (p.technology === "linear") {
          for (let j = 0; j < n; j++) hit += inp.S[i * n + j] * inp.C[i * n + j] * (1 - capEff[j]);
        } else {
          for (let j = 0; j < n; j++) if (inp.S[i * n + j] > 0) hit = Math.max(hit, inp.C[i * n + j] * (1 - capEff[j]));
        }
        nc[i] = own[i] * (1 - clip01(hit * bite[i]));
      }
      cap = nc;
    }
    if (ch.has("demand")) {
      const nd = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += inp.Dm[i * n + j] * (1 - actEff[j]);
        nd[i] = 1 - (1 - p.replacement) * clip01(s);
      }
      dem = nd;
    }
    const na = new Float64Array(n);
    for (let i = 0; i < n; i++) na[i] = Math.min(cap[i], dem[i]);
    act = na;
    // (2) operating losses
    for (let i = 0; i < n; i++) {
      const ae = act[i] * (defaulted[i] ? inp.default_capacity[i] : 1);
      const target = scaleOp[i] * (1 - ae);
      const d = Math.max(target - opApplied[i], 0);
      E[i] -= d; loss.operating[i] += d; opApplied[i] += d;
    }
    // (3) credit losses from newly defaulted obligors
    const newly = [];
    for (let j = 0; j < n; j++) if (defaulted[j] && !creditApplied[j]) newly.push(j);
    if (ch.has("credit") && newly.length) {
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (const j of newly) s += inp.A[i * n + j];
        const dl = p.lgd * s;
        E[i] -= dl; loss.credit[i] += dl;
      }
    }
    for (const j of newly) creditApplied[j] = 1;
    // (4) equity stakes
    if (ch.has("equity")) {
      const rel = new Float64Array(n);
      for (let j = 0; j < n; j++) {
        let v = defaulted[j] ? 1 : clip01((E0[j] - E[j]) / E0safe[j]);
        if (Number.isNaN(v)) v = 0;
        rel[j] = v;
      }
      const drel = new Float64Array(n);
      for (let j = 0; j < n; j++) drel[j] = Math.max(rel[j] - relApplied[j], 0);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += inp.H[i * n + j] * drel[j];
        E[i] -= s; loss.equity[i] += s;
      }
      const ra = new Float64Array(n);
      for (let j = 0; j < n; j++) ra[j] = Math.max(relApplied[j], rel[j]);
      relApplied = ra;
    }
    // (5) liquidity
    const newLenders = [];
    for (let j = 0; j < n; j++) if (defaulted[j] && !fundingApplied[j]) newLenders.push(j);
    if (ch.has("funding") && newLenders.length) {
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (const j of newLenders) s += inp.F[i * n + j];
        need[i] += p.rollover_loss * s;
      }
    }
    for (const j of newLenders) fundingApplied[j] = 1;
    if (p.run_rate > 0) {
      for (let i = 0; i < n; i++) {
        let fr = (E0[i] - E[i]) / E0safe[i];
        if (Number.isNaN(fr)) fr = 0;
        if (!runStarted[i] && fr >= p.run_trigger) { need[i] += p.run_rate * inp.runnable[i]; runStarted[i] = 1; }
      }
    }
    for (let i = 0; i < n; i++) { const u = Math.min(liq[i], need[i]); liq[i] -= u; need[i] -= u; }
    let anyNeed = false;
    for (let i = 0; i < n; i++) if (need[i] > p.tol) anyNeed = true;
    if (ch.has("fire_sale") && K && anyNeed) {
      // pecking order: deepest markets first (stable by class index), as in the Python engine
      const salesK = new Float64Array(K);
      for (let i = 0; i < n; i++) {
        if (!(need[i] > p.tol)) continue;
        let rem = need[i], sell = 0;
        for (const k of peck) {
          if (rem <= 0) break;
          const take = Math.min(Hh[i * K + k], rem);
          salesK[k] += take; Hh[i * K + k] -= take; rem -= take; sell += take;
        }
        soldVal[i] += sell;
        need[i] -= sell;
      }
      const ret = new Float64Array(K);
      for (let k = 0; k < K; k++) {
        const dep = inp.depth[k] * p.depth_scale;
        const imp = dep > 0 ? salesK[k] / dep : 0;
        ret[k] = -Math.min(imp, 0.95);
      }
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let k = 0; k < K; k++) s += Hh[i * K + k] * ret[k];
        const dl = -s;
        E[i] -= dl; loss.fire_sale[i] += dl;
        for (let k = 0; k < K; k++) Hh[i * K + k] *= 1 + ret[k];
      }
      for (let k = 0; k < K; k++) price[k] *= 1 + ret[k];
    }
    unmet = new Float64Array(n);
    for (let i = 0; i < n; i++) { unmet[i] = need[i] > p.tol ? need[i] : 0; unmetRecord[i] = Math.max(unmetRecord[i], unmet[i]); }
    // (6) defaults
    const newD = [];
    for (let i = 0; i < n; i++) {
      const insolvent = fin[i] && E[i] <= p.tol * Math.max(1, Math.abs(fin[i] ? E0[i] : 0));
      const illiquid = unmet[i] > p.tol;
      if (!defaulted[i] && !inp.no_default[i] && (insolvent || illiquid)) newD.push([i, insolvent]);
    }
    for (const [i, insolvent] of newD) {
      if (insolvent) {
        let best = LOSS_KEYS[0];
        for (const k of LOSS_KEYS) if (loss[k][i] > loss[best][i]) best = k;
        cause[i] = best;
      } else cause[i] = "liquidity";
      parents[i] = parentsOf(i, inp, p, ch, defaulted, capEff, actEff, scaleOp, bite, relApplied);
    }
    for (const [i] of newD) { defaulted[i] = 1; rnd[i] = r; }
    for (let i = 0; i < n; i++) if (defaulted[i]) need[i] = 0;
    snap(r);
    let moved = 0;
    for (let i = 0; i < n; i++) {
      if (fin[i]) moved = Math.max(moved, Math.abs(E[i] - Estart[i]) / eScale);
      moved = Math.max(moved, Math.abs(act[i] - actStart[i]));
    }
    if (!newD.length && moved < p.tol) break;
  }
  if (r > p.max_rounds) r = p.max_rounds;
  const lossOut = new Float64Array(n);
  for (let i = 0; i < n; i++) lossOut[i] = fin[i] ? E0[i] - E[i] : 0;
  return { equity: E, loss: lossOut, loss_by_channel: loss, defaulted, default_round: rnd, cause, capacity: cap,
    demand: dem, activity: act, unmet_liquidity: unmetRecord, fire_sold: soldVal, prices: price, rounds: r,
    parents, history };
}

function parentsOf(i, inp, p, ch, defaulted, capEff, actEff, scaleOp, bite, relApplied, top = 3) {
  const n = inp.n;
  const c = [];
  if (ch.has("credit")) for (let j = 0; j < n; j++) if (defaulted[j] && inp.A[i * n + j] > 0) c.push([j, "credit", p.lgd * inp.A[i * n + j]]);
  if (ch.has("supply")) for (let j = 0; j < n; j++) if (inp.S[i * n + j] > 0 && capEff[j] < 1)
    c.push([j, "supply", scaleOp[i] * inp.S[i * n + j] * inp.C[i * n + j] * (1 - capEff[j]) * bite[i]]);
  if (ch.has("demand")) for (let j = 0; j < n; j++) if (inp.Dm[i * n + j] > 0 && actEff[j] < 1)
    c.push([j, "demand", scaleOp[i] * (1 - p.replacement) * inp.Dm[i * n + j] * (1 - actEff[j])]);
  if (ch.has("equity")) for (let j = 0; j < n; j++) if (inp.H[i * n + j] > 0 && relApplied[j] > 0)
    c.push([j, "equity", inp.H[i * n + j] * relApplied[j]]);
  if (ch.has("funding")) for (let j = 0; j < n; j++) if (defaulted[j] && inp.F[i * n + j] > 0)
    c.push([j, "funding", p.rollover_loss * inp.F[i * n + j]]);
  const f = c.filter((x) => x[2] > 0);
  f.sort((a, b) => b[2] - a[2]);
  return f.slice(0, top);
}

/** System-level summary (EngineResult.system in Python). */
export function systemSummary(inp, res, shock) {
  const n = inp.n;
  let E0sum = 0, lossSum = 0, nNodes = 0, nDef = 0, nInit = 0, defAssets = 0, finAssets = 0, short = 0, sold = 0;
  const byCh = { initial: 0, credit: 0, operating: 0, equity: 0, fire_sale: 0 };
  const byRound = new Array(res.rounds + 1).fill(0);
  for (let i = 0; i < n; i++) {
    const finite = Number.isFinite(inp.equity[i]) && !inp.no_default[i];
    const counted = finite || (shock.initial_default[i] && !inp.immune[i]);
    short += res.unmet_liquidity[i];
    sold += res.fire_sold[i];
    if (counted && res.defaulted[i]) {
      nDef++;
      defAssets += inp.total_assets[i];
      if (res.default_round[i] >= 0) byRound[res.default_round[i]]++;
      if (shock.initial_default[i]) nInit++;
    }
    if (!finite) continue;
    nNodes++;
    E0sum += inp.equity[i];
    finAssets += inp.total_assets[i];
    const eq = Number.isFinite(inp.equity[i]) ? inp.equity[i] : 0;
    lossSum += Math.min(Math.max(res.loss[i], 0), eq);
    for (const k of Object.keys(byCh)) byCh[k] += res.loss_by_channel[k][i];
  }
  let minPrice = 1;
  for (const v of res.prices) minPrice = Math.min(minPrice, v);
  return { n_nodes: nNodes, n_defaults: nDef, initial_defaults: nInit, contagion_defaults: nDef - nInit,
    defaults_by_round: nDef ? byRound : [0], equity_loss: lossSum, equity_loss_pct: E0sum > 0 ? lossSum / E0sum : 0,
    defaulted_assets: defAssets, defaulted_assets_pct: finAssets > 0 ? defAssets / finAssets : 0,
    liquidity_shortfall: short, fire_sale_volume: sold, min_price: minPrice, rounds: res.rounds,
    loss_by_channel: byCh };
}

// --------------------------------------------------------------------------- shocks (fcsim.simulate.shocks)
export const SHOCK_TYPES = {
  bank_failure: "Selected banks fail at t = 0; creditors lose LGD x exposure, borrowers lose funding.",
  corporate_bankruptcy: "Selected companies default; they keep operating at their default capacity (Chapter 11).",
  supplier_disruption: "Selected suppliers lose a share of capacity (severity) for the disruption window.",
  liquidity_shock: "A share (severity) of runnable funding is withdrawn from the selected nodes (all if none).",
  interest_rate_shock: "Parallel rate rise of bp basis points: duration losses and higher interest on floating debt.",
  commodity_shock: "The price of a commodity moves by severity (e.g. -0.3 or +0.5) over the horizon.",
  semiconductor_shortage: "Every node in the semiconductor sectors loses severity of capacity.",
  credit_market_freeze: "Maturing debt cannot be rolled over: severity x short-term debt must be paid.",
};

/** Combine shocks into initial conditions. `agentsMeta[i]` = {sector, attrs} for engine agent i;
 * `assetMeta[k]` = asset-class node k (attrs.rate_duration reprices it in an interest-rate shock). */
export function applyShocks(inp, agentsMeta, shocks, prm, assetMeta = []) {
  const p = { ...defaultParams(), ...(prm || {}) };
  const n = inp.n;
  const st = emptyShock(n, inp.K, shocks.map((s) => s.label || s.type).join(" + "));
  const idx = new Map(inp.ids.map((id, k) => [id, k]));
  const own = new Float64Array(n).fill(1);
  for (const s of shocks) {
    if (!(s.type in SHOCK_TYPES)) throw new Error(`unknown shock type ${s.type}`);
    const tgt = new Uint8Array(n);
    let anyT = false;
    for (const t of s.targets || []) if (idx.has(t)) { tgt[idx.get(t)] = 1; anyT = true; }
    const sev = s.severity === undefined ? 1 : s.severity;
    const mask = (i) => (anyT ? tgt[i] : 1);
    for (let i = 0; i < n; i++) {
      const a = agentsMeta[i].attrs || {};
      switch (s.type) {
        case "bank_failure": case "corporate_bankruptcy": if (tgt[i]) st.initial_default[i] = 1; break;
        case "supplier_disruption": if (tgt[i]) own[i] *= 1 - clip01(sev); break;
        case "semiconductor_shortage": {
          const sec = s.sector || "semiconductors";
          if (agentsMeta[i].sector === sec || tgt[i]) own[i] *= 1 - clip01(sev);
          break;
        }
        case "liquidity_shock": if (mask(i)) st.liquidity_outflow[i] += clip01(sev) * inp.runnable[i]; break;
        case "interest_rate_shock":
          if (mask(i)) st.equity_hit[i] += (a.rate_sensitivity || 0) * inp.total_assets[i] * ((s.bp || 0) / 100) +
            (a.floating_debt || 0) * ((s.bp || 0) / 10000) * p.horizon_years;
          break;
        case "commodity_shock": {
          const ex = (a.commodity_exposure || {})[s.commodity] || 0;
          if (mask(i)) st.equity_hit[i] += -ex * sev * inp.revenue[i] * p.horizon_years;
          break;
        }
        case "credit_market_freeze": if (mask(i)) st.liquidity_outflow[i] += clip01(sev) * (a.short_term_debt || 0); break;
        default: break;
      }
    }
    if (s.type === "interest_rate_shock") {
      for (let k = 0; k < inp.K; k++) {
        const rd = assetMeta[k]?.attrs?.rate_duration;
        if (rd) st.asset_return[k] += -rd * ((s.bp || 0) / 100);
      }
    }
  }
  for (let i = 0; i < n; i++) {
    st.capacity_cut[i] = 1 - own[i];
    if (inp.immune[i]) st.initial_default[i] = 0;
  }
  return st;
}

// --------------------------------------------------------------------------- interventions
export const INTERVENTIONS = {
  capital_uniform: "Raise every defaultable node's equity by the same proportion.",
  capital_targeted: "Spend the same extra capital on the top-k nodes by systemic impact.",
  exposure_cap: "Cap each credit exposure at a share of the creditor's equity.",
  compression: "Net bilateral exposures (portfolio compression).",
  liquidity_backstop: "Lender of last resort: liquid assets raised by a share of runnable funding.",
  dual_sourcing: "Halve the criticality of every supply link to the targeted suppliers.",
  inventory_buffer: "Add weeks of inventory at every company.",
  deposit_guarantee: "Runnable funding of banks set to zero (blanket guarantee).",
};

export function applyIntervention(inp, kind, o = {}) {
  const out = cloneInputs(inp);
  const n = inp.n;
  const finite = (i) => Number.isFinite(out.equity[i]) && !out.no_default[i];
  const amount = o.amount ?? 0, cap = o.cap ?? 0.25, k = o.k ?? 5, factor = o.factor ?? 0.5, weeks = o.weeks ?? 4;
  if (kind === "capital_uniform") {
    for (let i = 0; i < n; i++) if (finite(i)) out.equity[i] *= 1 + amount;
  } else if (kind === "capital_targeted") {
    const rank = o.ranking;
    if (!rank) throw new Error("capital_targeted needs a ranking");
    let budget = 0;
    for (let i = 0; i < n; i++) if (finite(i)) budget += out.equity[i] * amount;
    const order = [...Array(n).keys()].filter(finite)
      .sort((a, b) => (Number.isNaN(rank[b]) ? -Infinity : rank[b]) - (Number.isNaN(rank[a]) ? -Infinity : rank[a])).slice(0, k);
    let w = 0;
    for (const i of order) w += out.equity[i];
    for (const i of order) out.equity[i] += budget * out.equity[i] / w;
  } else if (kind === "exposure_cap") {
    for (let i = 0; i < n; i++) {
      const lim = finite(i) ? cap * out.equity[i] : Infinity;
      for (let j = 0; j < n; j++) out.A[i * n + j] = Math.min(out.A[i * n + j], lim);
    }
  } else if (kind === "compression") {
    const A = Float64Array.from(out.A);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out.A[i * n + j] = Math.max(A[i * n + j] - A[j * n + i], 0);
  } else if (kind === "liquidity_backstop") {
    for (let i = 0; i < n; i++) if (finite(i)) out.liquid[i] += amount * out.runnable[i];
  } else if (kind === "dual_sourcing") {
    const cols = (o.targets || []).map((t) => inp.ids.indexOf(t)).filter((j) => j >= 0);
    for (let i = 0; i < n; i++) for (const j of cols) out.C[i * n + j] *= factor;
  } else if (kind === "inventory_buffer") {
    for (let i = 0; i < n; i++) if (out.kind[i] === "company") out.inventory_weeks[i] += weeks;
  } else if (kind === "deposit_guarantee") {
    for (let i = 0; i < n; i++) if (out.kind[i] === "bank") out.runnable[i] = 0;
  } else throw new Error(`unknown intervention ${kind}`);
  return out;
}

/** Impact (losses caused to others) and vulnerability (losses suffered) of single-node defaults. */
export function systemicImportance(inp, prm) {
  const n = inp.n;
  const impactLoss = new Float64Array(n), impactDefaults = new Float64Array(n), vuln = new Float64Array(n);
  const impactMean = new Float64Array(n), impactMax = new Float64Array(n);
  const finite = new Uint8Array(n);
  const E0 = new Float64Array(n);
  let nonImmune = 0;
  for (let i = 0; i < n; i++) {
    finite[i] = Number.isFinite(inp.equity[i]) && !inp.no_default[i] ? 1 : 0;
    E0[i] = finite[i] ? inp.equity[i] : 0;
    if (!inp.immune[i]) nonImmune++;
  }
  for (let i = 0; i < n; i++) {
    if (inp.immune[i]) { impactLoss[i] = NaN; impactDefaults[i] = NaN; impactMean[i] = NaN; impactMax[i] = NaN; continue; }
    const sh = emptyShock(n, inp.K);
    sh.initial_default[i] = 1;
    const res = runEngine(inp, sh, prm, false);
    let lc = 0, base = 0, d = 0, relSum = 0, relMax = 0, cnt = 0;
    for (let j = 0; j < n; j++) {
      if (!finite[j] || j === i) continue;
      const l = Math.min(Math.max(res.loss[j], 0), E0[j]);
      const rel = E0[j] > 0 ? l / E0[j] : 0;
      lc += l; base += E0[j]; relSum += rel; relMax = Math.max(relMax, rel); cnt++;
      if (res.defaulted[j]) d++;
      vuln[j] += rel;
    }
    impactLoss[i] = lc / Math.max(base, 1e-12);
    impactDefaults[i] = d;
    impactMean[i] = cnt ? relSum / cnt : 0;
    impactMax[i] = cnt ? relMax : 0;
  }
  for (let j = 0; j < n; j++) vuln[j] /= Math.max(nonImmune - 1, 1);
  return { impact_equity_loss_pct: impactLoss, impact_defaults: impactDefaults, impact_mean_rel_loss: impactMean,
    impact_max_rel_loss: impactMax, vulnerability: vuln };
}
