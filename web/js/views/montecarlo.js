// @ts-check
import { barChart, hbarChart, histogram, lineChart } from "../charts.js";
import { metaFromAgents, runMonteCarlo, summarize } from "../montecarlo.js";
import { clear, download, fmt, h, slider, tile, toCSV } from "../ui.js";

/** Run Monte Carlo in a module worker when available, else on the main thread (still correct, just blocking). */
export function mcRun(store, inp, params, cfg, baseShock, onProgress) {
  const meta = mcMeta(store);
  return new Promise((resolve, reject) => {
    let w = null;
    try { w = new Worker(new URL("../worker.js", import.meta.url), { type: "module" }); } catch { w = null; }
    if (!w) {
      try { resolve(runMonteCarlo(inp, params, cfg, meta, baseShock, onProgress && ((k) => onProgress(k / cfg.n_paths)))); } catch (e) { reject(e); }
      return;
    }
    const id = Math.random();
    w.onmessage = (ev) => {
      const d = ev.data;
      if (d.id !== id) return;
      if (d.progress !== undefined) onProgress?.(d.progress);
      else if (d.done) { w.terminate(); resolve(d.mc); }
      else if (d.error) { w.terminate(); reject(new Error(d.error)); }
    };
    w.onerror = (e) => {
      w.terminate();
      try { resolve(runMonteCarlo(inp, params, cfg, meta, baseShock, null)); } catch (err) { reject(err || e); }
    };
    w.postMessage({ id, inp, params, cfg, meta, baseShock });
  });
}

export function mcMeta(store) {
  return metaFromAgents(store.agentMeta);
}

export function montecarloView(panel, store) {
  const cfg = { n_paths: 1000, seed: 20261127, mode: "pd", rho_global: 0.15, rho_sector: 0.1, pd_default: 0.02,
    asset_vol_default: 0.08, systemic_threshold: 0.1 };
  let useShock = false;
  const out = h("div.cs-stack");
  const prog = h("div.cs-progress", {}, h("div"));
  const runBtn = h("button.cs-btn.cs-btn--primary", { type: "button" }, "Run Monte Carlo");
  const modeSel = h("select", { "aria-label": "Random draws" }, h("option", { value: "pd" }, "Fundamental defaults (each node's PD)"),
    h("option", { value: "asset" }, "Asset-value shocks (each node's asset volatility)"));
  modeSel.addEventListener("change", () => { cfg.mode = modeSel.value; });
  const seedIn = h("input", { type: "number", value: cfg.seed, "aria-label": "Seed" });
  seedIn.addEventListener("input", () => { cfg.seed = Number(seedIn.value) >>> 0; });
  const shockCb = h("input", { type: "checkbox" });
  shockCb.addEventListener("change", () => { useShock = shockCb.checked; });
  const ctl = [
    slider("Paths", { min: 200, max: 5000, step: 100, value: cfg.n_paths, format: String, onInput: (v) => { cfg.n_paths = v; } }),
    slider("Global factor correlation", { min: 0, max: 0.6, step: 0.01, value: cfg.rho_global, format: (v) => v.toFixed(2), onInput: (v) => { cfg.rho_global = v; } }),
    slider("Sector factor correlation", { min: 0, max: 0.35, step: 0.01, value: cfg.rho_sector, format: (v) => v.toFixed(2), onInput: (v) => { cfg.rho_sector = v; } }),
    slider("PD where none is given", { min: 0.001, max: 0.2, step: 0.001, value: cfg.pd_default, format: (v) => fmt.pct(v, 1), onInput: (v) => { cfg.pd_default = v; } }),
    slider("Asset volatility where none is given", { min: 0.01, max: 0.4, step: 0.01, value: cfg.asset_vol_default, format: (v) => fmt.pct(v, 0), onInput: (v) => { cfg.asset_vol_default = v; } }),
    slider("Systemic event: equity lost at least", { min: 0.01, max: 0.5, step: 0.01, value: cfg.systemic_threshold, format: (v) => fmt.pct(v, 0), onInput: (v) => { cfg.systemic_threshold = v; } }),
  ];
  panel.append(h("div.cs-grid2", {}, out, h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Monte Carlo set-up")),
    h("div.cs-stack", {}, h("div.cs-ctl", {}, h("label", {}, "Random draws"), modeSel), ...ctl.map((c) => c.el),
      h("div.cs-ctl", {}, h("label", {}, "Seed (same seed = same draws)"), seedIn),
      h("label", { style: { fontSize: "13px" } }, shockCb, " Add the last Simulate scenario on every path"),
      runBtn, prog,
      h("p.cs-note", {}, "Latent X = √ρg·Z + √ρs·Z(sector) + √(1−ρg−ρs)·ε; a node defaults fundamentally when X ≤ Φ⁻¹(PD), then the contagion engine runs. Draws use xoshiro128**, so Python reproduces any run exactly (fcsim.simulate.portable).")))));
  out.append(h("div.cs-card", {}, h("h3", {}, "Distribution of outcomes"), h("p", { style: { marginTop: "6px" } },
    "Correlated fundamental shocks, then contagion. Intervals are 95%: Wilson for probabilities, normal for means.")));

  runBtn.addEventListener("click", async () => {
    runBtn.disabled = true;
    const bar = /** @type {HTMLElement} */ (prog.firstChild);
    bar.style.width = "0%";
    const t0 = performance.now();
    try {
      const base = useShock && store.sim ? store.sim.shock : null;
      const mc = await mcRun(store, store.inp, store.payload.params, { ...cfg }, base, (f) => { bar.style.width = `${(f * 100).toFixed(0)}%`; });
      bar.style.width = "100%";
      render(mc, performance.now() - t0);
    } catch (e) {
      clear(out);
      out.append(h("p.cs-error", {}, String(e.message || e)));
    }
    runBtn.disabled = false;
  });

  function render(mc, ms) {
    clear(out);
    const sm = summarize(mc, cfg.systemic_threshold);
    out.append(h("div.cs-tiles", {},
      tile("Any contagion", fmt.pct(sm.p_any_contagion.p), `95% CI ${fmt.ci(...sm.p_any_contagion.ci)}`),
      tile("Contagion defaults", fmt.num(sm.mean_contagion_defaults.mean, 2), `per path, ± ${fmt.num(1.96 * sm.mean_contagion_defaults.se, 2)}`),
      tile("Systemic event", fmt.pct(sm.p_systemic_event.p), `≥ ${fmt.pct(cfg.systemic_threshold, 0)} equity lost · CI ${fmt.ci(...sm.p_systemic_event.ci)}`),
      tile("Equity lost, 99th pct", fmt.pct(sm.loss_q99), `ES95 ${fmt.pct(sm.expected_shortfall_95)}`),
      tile("Contagion multiplier", fmt.num(sm.contagion_multiplier, 2), "all defaults / fundamental"),
      tile("Paths", fmt.int(sm.n_paths), `${(ms / 1000).toFixed(1)} s, seed ${cfg.seed}`)));
    const hist = h("div");
    histogram(hist, { values: mc.equity_loss_pct, lo: 0, hi: Math.max(0.05, ...Array.from(mc.equity_loss_pct)), bins: 30, format: (v) => fmt.pct(v, 0),
      markers: [{ x: sm.loss_q95, label: "95%" }, { x: sm.loss_q99, label: "99%" }], title: "distribution of system equity lost" });
    const ks = Object.keys(sm.p_cascade_at_least);
    const cas = h("div");
    barChart(cas, { categories: ks.map((k) => `≥ ${k}`), series: [{ name: "probability", values: ks.map((k) => sm.p_cascade_at_least[k].p),
      lo: ks.map((k) => sm.p_cascade_at_least[k].ci[0]), hi: ks.map((k) => sm.p_cascade_at_least[k].ci[1]) }], yFormat: (v) => fmt.pct(v, 0), height: 200 });
    out.append(h("div.cs-grid2e", {}, h("div.cs-card", {}, h("h3", {}, "System equity lost"), hist),
      h("div.cs-card", {}, h("h3", {}, "Contagion defaults beyond the fundamental ones"), cas)));
    const loss = Array.from(mc.equity_loss_pct);
    const step = Math.max(1, Math.floor(loss.length / 120));
    const xs = [], mean = [], lo = [], hi = [];
    let s1 = 0, s2 = 0;
    for (let i = 0; i < loss.length; i++) {
      s1 += loss[i]; s2 += loss[i] * loss[i];
      const k = i + 1;
      if (k % step === 0 || k === loss.length) {
        const m = s1 / k, v = Math.max(s2 / k - m * m, 0), se = Math.sqrt(v / Math.max(k - 1, 1));
        xs.push(k); mean.push(m); lo.push(m - 1.96 * se); hi.push(m + 1.96 * se);
      }
    }
    const conv = h("div");
    lineChart(conv, { x: xs, series: [{ name: "running mean", values: mean, band: [lo, hi] }], xFormat: (v) => fmt.int(v), yFormat: (v) => fmt.pct(v, 1), height: 200 });
    const p = store.payload;
    const rows = p.agents.map((k, a) => ({ name: p.nodes[k].name, total: mc.node_default_freq[a], fund: mc.node_fundamental_freq[a] }))
      .filter((r) => r.total > 0).sort((x, y) => y.total - x.total).slice(0, 15);
    const nb = h("div");
    hbarChart(nb, { labels: rows.map((r) => r.name), values: rows.map((r) => r.total), format: (v) => fmt.pct(v, 1),
      extra: rows.map((r) => `fundamental ${fmt.pct(r.fund, 1)} · contagion adds ${fmt.pct(r.total - r.fund, 1)}`) });
    const dl = h("button.cs-btn", { type: "button" }, "Download paths (CSV)");
    dl.addEventListener("click", () => download(`mc_${store.payload.id}_seed${cfg.seed}.csv`, toCSV(Array.from(mc.equity_loss_pct).map((v, i) => ({
      path: i, equity_loss_pct: v, defaults: mc.n_defaults[i], fundamental: mc.fundamental_defaults[i], contagion: mc.contagion_defaults[i] })),
    ["path", "equity_loss_pct", "defaults", "fundamental", "contagion"])));
    out.append(h("div.cs-grid2e", {}, h("div.cs-card", {}, h("h3", {}, "Convergence"), h("p.cs-note", {}, "Running mean of equity lost with its 95% band."), conv),
      h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Default probability by node"), dl), h("p.cs-note", {}, "Including contagion (hover for the fundamental part)."), nb)));
  }
  store.on("network", () => { clear(out); out.append(h("div.cs-card", {}, h("h3", {}, "Distribution of outcomes"),
    h("p", { style: { marginTop: "6px" } }, "Run the Monte Carlo for this network."))); });
  return {};
}
