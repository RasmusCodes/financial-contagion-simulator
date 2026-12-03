// @ts-check
import { clear, fmt, h, tile } from "../ui.js";

/** Landing tab: what this is, the headline results (read from research.json), and ways in. */
export function overviewView(panel, store) {
  const box = h("div.cs-stack");
  panel.append(box);
  render();

  async function render() {
    clear(box);
    let R = null;
    try { R = await store.json("data/research.json"); } catch { /* the rest still works */ }
    box.append(h("div.cs-card", {},
      h("h3", {}, "How failures spread through banks, credit and supply chains"),
      h("p", { style: { marginTop: "6px" } },
        "Every network here is built from public data: FDIC Call Reports for US banks, BIS statistics for cross-border bank claims, "
        + "and SEC filings for supplier, customer, contract and lender relationships (each with its verbatim sentence). "
        + "The simulator runs six channels at once - credit losses, lost funding, input shortages, lost demand, marked-down "
        + "equity stakes and fire sales - and every number on these pages is computed in your browser by the same engine "
        + "as the Python package."),
      h("p.cs-note", { style: { marginTop: "6px" } }, "Research only; nothing here is investment advice.")));
    if (R) {
      const a = R.study_a, b = R.study_b, c = R.study_c, d = R.study_d, s3 = R.s3 || [];
      const tiles = [];
      if (a) tiles.push(tile("2023 bank run", "Network adds nothing", `t = ${a.main.tests.A1.t.toFixed(2)}, ${a.main.tests.A2.t.toFixed(2)}, ${a.main.tests.A3.t.toFixed(2)} for the three network measures (${a.main.n} banks)`));
      if (b) tiles.push(tile("2008-11 failures", `AUC ${b.baseline.auc_test.toFixed(3)} → ${b.baseline_plus_N1.auc_test.toFixed(3)}`, `fire-sale exposure helps, but ${fmt.num(b.exploratory.N1_beyond_direct.diff, 3)} of it is network spillover`));
      if (c) tiles.push(tile("Supplier contagion", fmt.pct(c.main.car_m1_p1.mean, 2), `3-day return when a customer files (t ${c.main.car_m1_p1.t.toFixed(2)}); placebo ${fmt.pct(c.placebo.car_m1_p1.mean, 2)}`));
      if (d) tiles.push(tile("Missing links", "Ranking survives", `max-entropy DebtRank vs truth: median ρ ${d.summary.D4_ME_ranking.median_spearman.toFixed(2)}; levels biased in ${d.summary.n_quarters}/${d.summary.n_quarters} quarters`));
      const best = s3.filter((r) => r.regime === "fragile").sort((x, y) => y.mean_spearman - x.mean_spearman)[0];
      if (best) tiles.push(tile("Centrality vs contagion", best.measure.replace("_", "-"), `best out-of-sample rank correlation ${best.mean_spearman.toFixed(2)} (synthetic networks)`));
      box.append(h("div.cs-tiles", {}, tiles));
    }
    const go = (file, tab) => h("button.cs-btn", { type: "button", on: { click: async () => { await store.setNetwork(file); store.showTab(tab); } } });
    box.append(h("div.cs-grid3", {},
      h("div.cs-card", {}, h("h3", {}, "US banks, end of 2022"),
        h("p", { style: { margin: "6px 0 10px" } }, "Mark the 2022 rate rise to market, let depositors run on banks that lost half their equity, and watch fire sales spread."),
        Object.assign(go("us-banks-2022.json", "simulate"), { textContent: "Open the scenario" })),
      h("div.cs-card", {}, h("h3", {}, "Cross-border bank claims"),
        h("p", { style: { margin: "6px 0 10px" } }, "Twenty-four national banking systems and their claims on each other (BIS). Who is exposed to whom?"),
        Object.assign(go("bis-banks.json", "network"), { textContent: "Explore the network" })),
      h("div.cs-card", {}, h("h3", {}, "The mathematics"),
        h("p", { style: { margin: "6px 0 10px" } }, "Clearing payments, DebtRank, percolation thresholds, absorbing Markov chains and input-output multipliers, each interactive."),
        h("button.cs-btn", { type: "button", on: { click: () => store.showTab("math") } }, "Open the math lab"))));
    box.append(h("div.cs-card", {}, h("h3", {}, "What each tab does"),
      h("ul", { style: { margin: "8px 0 0 18px", padding: 0, fontSize: "13.5px" } },
        h("li", {}, h("b", {}, "Network"), " - pan, zoom and click nodes; every relationship shows its evidence level and source sentence."),
        h("li", {}, h("b", {}, "Simulate"), " - eight shock types, six channels, round-by-round propagation with who-hit-whom."),
        h("li", {}, h("b", {}, "Monte Carlo"), " - correlated defaults, loss distribution, probabilities with Wilson intervals, convergence."),
        h("li", {}, h("b", {}, "Interventions"), " - capital, exposure caps, compression, liquidity, sourcing; compared on the same random draws."),
        h("li", {}, h("b", {}, "Research"), " - the pre-registered tests on real data and the synthetic experiments, including the ones that failed."),
        h("li", {}, h("b", {}, "Data"), " - every dataset with its source, retrieval time and SHA-256; downloads."))));
  }
  return {};
}
