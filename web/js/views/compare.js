// @ts-check
import { barChart } from "../charts.js";
import { INTERVENTIONS, applyIntervention, applyShocks, runEngine, systemSummary, systemicImportance } from "../engine.js";
import { pairedDifference, summarize } from "../montecarlo.js";
import { clear, fmt, h, slider, table, tile } from "../ui.js";
import { mcRun } from "./montecarlo.js";

const LABEL = { capital_uniform: "Uniform capital increase", capital_targeted: "Capital targeted at the most systemic",
  exposure_cap: "Large-exposure cap", compression: "Portfolio compression (netting)", liquidity_backstop: "Lender of last resort",
  dual_sourcing: "Dual sourcing of a supplier", inventory_buffer: "Inventory buffer", deposit_guarantee: "Blanket deposit guarantee" };

export function compareView(panel, store) {
  const o = { kind: "capital_uniform", amount: 0.25, cap: 0.25, k: 5, weeks: 4, factor: 0.5, paths: 1000 };
  const form = h("div.cs-stack");
  const out = h("div.cs-stack");
  panel.append(h("div.cs-grid2", {}, out, form));

  function build() {
    clear(form);
    const kindSel = h("select", { "aria-label": "Intervention" }, Object.keys(INTERVENTIONS).map((k) => h("option", { value: k, selected: k === o.kind }, LABEL[k])));
    kindSel.addEventListener("change", () => { o.kind = kindSel.value; build(); });
    const ctl = [];
    if (o.kind === "capital_uniform" || o.kind === "capital_targeted")
      ctl.push(slider("Extra capital (share of current equity)", { min: 0.05, max: 1, step: 0.05, value: o.amount, format: (v) => fmt.pct(v, 0), onInput: (v) => { o.amount = v; } }).el);
    if (o.kind === "capital_targeted") ctl.push(slider("Number of targeted nodes", { min: 1, max: 20, step: 1, value: o.k, format: String, onInput: (v) => { o.k = v; } }).el);
    if (o.kind === "exposure_cap") ctl.push(slider("Cap (share of the creditor's equity)", { min: 0.05, max: 1, step: 0.05, value: o.cap, format: (v) => fmt.pct(v, 0), onInput: (v) => { o.cap = v; } }).el);
    if (o.kind === "liquidity_backstop") ctl.push(slider("Liquidity (share of runnable funding)", { min: 0.05, max: 1, step: 0.05, value: o.amount, format: (v) => fmt.pct(v, 0), onInput: (v) => { o.amount = v; } }).el);
    if (o.kind === "inventory_buffer") ctl.push(slider("Extra inventory (weeks)", { min: 1, max: 26, step: 1, value: o.weeks, format: String, onInput: (v) => { o.weeks = v; } }).el);
    if (o.kind === "dual_sourcing") {
      ctl.push(slider("Remaining criticality", { min: 0, max: 1, step: 0.05, value: o.factor, format: (v) => fmt.pct(v, 0), onInput: (v) => { o.factor = v; } }).el);
      const sel = store.selected >= 0 ? store.payload.nodes[store.selected] : null;
      ctl.push(h("p.cs-note", {}, sel ? `Supplier: ${sel.name} (the selected node)` : "Select the supplier in the Network tab."));
    }
    const pathsS = slider("Monte Carlo paths", { min: 200, max: 4000, step: 100, value: o.paths, format: String, onInput: (v) => { o.paths = v; } });
    const det = h("button.cs-btn", { type: "button", disabled: !store.sim }, store.sim ? "Compare on the last scenario" : "Run a scenario in Simulate first");
    det.addEventListener("click", () => deterministic());
    const mc = h("button.cs-btn.cs-btn--primary", { type: "button" }, "Compare with Monte Carlo (common random numbers)");
    mc.addEventListener("click", () => monteCarlo(mc));
    form.append(h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Intervention")),
      h("div.cs-stack", {}, h("div.cs-ctl", {}, h("label", {}, "Policy"), kindSel), h("p.cs-note", {}, INTERVENTIONS[o.kind]), ...ctl,
        pathsS.el, det, mc,
        h("p.cs-note", {}, "Both runs use the same random draws, so the difference has far lower variance than two independent runs; the reported saving is 1 − Var(B − A) / (Var A + Var B)."))));
  }

  function intervened() {
    const opt = { amount: o.amount, cap: o.cap, k: o.k, weeks: o.weeks, factor: o.factor };
    if (o.kind === "capital_targeted") {
      store.si = store.si || systemicImportance(store.inp, store.payload.params);
      opt.ranking = store.si.impact_equity_loss_pct;
    }
    if (o.kind === "dual_sourcing") opt.targets = store.selected >= 0 ? [store.payload.nodes[store.selected].id] : [];
    return applyIntervention(store.inp, o.kind, opt);
  }

  const cost = (b) => {
    let c = 0;
    for (let i = 0; i < b.n; i++) if (Number.isFinite(b.equity[i]) && Number.isFinite(store.inp.equity[i])) c += b.equity[i] - store.inp.equity[i];
    return c;
  };

  function deterministic() {
    const sim = store.sim;
    if (!sim) return;
    const inp2 = intervened();
    const st = applyShocks(inp2, store.agentMeta, sim.shocks, sim.params, store.assetMeta);
    const res2 = runEngine(inp2, st, sim.params, false);
    const s2 = systemSummary(inp2, res2, st), s1 = sim.sys;
    clear(out);
    out.append(h("div.cs-tiles", {}, tile("Defaults", `${s1.n_defaults} → ${s2.n_defaults}`, `in the cascade ${s1.contagion_defaults} → ${s2.contagion_defaults}`),
      tile("Equity lost", `${fmt.pct(s1.equity_loss_pct)} → ${fmt.pct(s2.equity_loss_pct)}`),
      tile("Liquidity shortfall", `${fmt.musd(s1.liquidity_shortfall)} → ${fmt.musd(s2.liquidity_shortfall)}`),
      tile("Extra capital used", fmt.musd(cost(inp2)))));
    const box = h("div");
    barChart(box, { categories: ["defaults", "contagion defaults"], series: [{ name: "baseline", values: [s1.n_defaults, s1.contagion_defaults] },
      { name: LABEL[o.kind], values: [s2.n_defaults, s2.contagion_defaults] }], yFormat: (v) => String(Math.round(v)), height: 220 });
    out.append(h("div.cs-card", {}, h("h3", {}, `Last scenario: ${sim.shock.label}`), box));
  }

  async function monteCarlo(btn) {
    btn.disabled = true;
    clear(out);
    const prog = h("div.cs-progress", {}, h("div"));
    out.append(h("div.cs-card", {}, h("h3", {}, "Running both arms…"), prog));
    const bar = /** @type {HTMLElement} */ (prog.firstChild);
    const cfg = { n_paths: o.paths, seed: 20261128, mode: "pd", rho_global: 0.15, rho_sector: 0.1, pd_default: 0.02,
      asset_vol_default: 0.08 };
    try {
      const inp2 = intervened();
      const a = await mcRun(store, store.inp, store.payload.params, cfg, null, (f) => { bar.style.width = `${(f * 50).toFixed(0)}%`; });
      const b = await mcRun(store, inp2, store.payload.params, cfg, null, (f) => { bar.style.width = `${(50 + f * 50).toFixed(0)}%`; });
      const sa = summarize(a), sb = summarize(b);
      const dl = pairedDifference(a, b, "equity_loss_pct"), dc = pairedDifference(a, b, "contagion_defaults");
      clear(out);
      out.append(h("div.cs-tiles", {},
        tile("Equity lost (mean)", `${fmt.pct(sa.mean_equity_loss_pct.mean, 2)} → ${fmt.pct(sb.mean_equity_loss_pct.mean, 2)}`,
          `difference ${fmt.pct(dl.mean, 2)} (${fmt.ci(dl.lo, dl.hi, (x) => fmt.pct(x, 2))})`),
        tile("Contagion defaults", `${fmt.num(sa.mean_contagion_defaults.mean)} → ${fmt.num(sb.mean_contagion_defaults.mean)}`,
          `difference ${fmt.num(dc.mean)} (${fmt.num(dc.lo)} to ${fmt.num(dc.hi)})`),
        tile("Any contagion", `${fmt.pct(sa.p_any_contagion.p)} → ${fmt.pct(sb.p_any_contagion.p)}`),
        tile("Variance saved by CRN", fmt.pct(dl.variance_reduction_vs_independent, 0), "for the equity-loss difference"),
        tile("Extra capital", fmt.musd(cost(inp2)))));
      const rows = [
        { m: "Mean equity lost", a: fmt.pct(sa.mean_equity_loss_pct.mean, 2), b: fmt.pct(sb.mean_equity_loss_pct.mean, 2) },
        { m: "99th percentile of equity lost", a: fmt.pct(sa.loss_q99), b: fmt.pct(sb.loss_q99) },
        { m: "Expected shortfall (95%)", a: fmt.pct(sa.expected_shortfall_95), b: fmt.pct(sb.expected_shortfall_95) },
        { m: "P(any contagion)", a: fmt.pct(sa.p_any_contagion.p), b: fmt.pct(sb.p_any_contagion.p) },
        { m: "P(systemic event)", a: fmt.pct(sa.p_systemic_event.p), b: fmt.pct(sb.p_systemic_event.p) },
        { m: "Contagion multiplier", a: fmt.num(sa.contagion_multiplier), b: fmt.num(sb.contagion_multiplier) },
      ];
      out.append(h("div.cs-card", {}, h("h3", {}, `${LABEL[o.kind]} vs baseline, ${o.paths} paths each, same draws`),
        table([{ label: "Metric", key: "m" }, { label: "Baseline", key: "a", num: true }, { label: "With intervention", key: "b", num: true }], rows)));
    } catch (e) {
      clear(out);
      out.append(h("p.cs-error", {}, String(e.message || e)));
    }
    btn.disabled = false;
  }

  store.on("network", () => { build(); clear(out); intro(); });
  store.on("select", () => build());
  store.on("sim", () => build());
  function intro() {
    out.append(h("div.cs-card", {}, h("h3", {}, "Which interventions reduce cascades?"),
      h("p", { style: { marginTop: "6px" } }, "Apply a policy to this network and compare it with the baseline, either on the last Simulate scenario or across Monte Carlo paths with common random numbers. The Research tab has the same comparison on synthetic networks with equal capital budgets.")));
  }
  build();
  intro();
  return {};
}
