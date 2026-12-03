// @ts-check
import { barChart, hbarChart, lineChart, seriesColor } from "../charts.js";
import { clear, download, fmt, h, table, toCSV } from "../ui.js";

const REPO = "https://github.com/RasmusCodes/financial-contagion-simulator";

function verdictBadge(e) {
  const v = (e.verdict || "").toLowerCase();
  const cls = v.startsWith("supported") ? "pass" : v.includes("not supported") || v.startsWith("none") ? "fail" : "explore";
  return h(`span.cs-badge.cs-badge--${cls}`, {}, e.verdict || "see results");
}

function section(id, title, kids, e) {
  return h("div.cs-card", { id: `cs-r-${id}` },
    h("div.cs-card__head", {}, h("h3", {}, title), e ? verdictBadge(e) : null,
      e?.preregistered ? h("span.cs-badge.cs-badge--verified", {}, "pre-registered")
        : e && (e.kind || "") !== (e.verdict || "") ? h("span.cs-badge", {}, e.kind) : null,
      e ? h("a.cs-note", { href: `${REPO}/tree/main/results/${e.id}`, target: "_blank", rel: "noopener" }, "files") : null),
    h("div.cs-stack", {}, ...kids));
}

export function researchView(panel, store) {
  const box = h("div.cs-stack");
  panel.append(box);
  store.json("data/research.json").then(render).catch((e) => box.append(h("p.cs-error", {}, `Research data unavailable: ${e.message}`)));

  function render(R) {
    clear(box);
    const ex = Object.fromEntries(R.experiments.map((e) => [e.id, e]));
    box.append(h("div.cs-card", {}, h("h3", {}, "Experiments"),
      h("p.cs-note", { style: { margin: "4px 0 8px" } }, "Real-data studies were pre-registered (docs/PREREGISTRATION.md, committed before any outcome data was downloaded); synthetic experiments have known data-generating processes. Every verdict below is computed from the stored numbers."),
      table([{ label: "Experiment", render: (e) => h("a", { href: `#cs-r-${e.id}`, on: { click: (ev) => { ev.preventDefault(); document.getElementById(`cs-r-${e.id}`)?.scrollIntoView({ behavior: "smooth" }); } } }, e.title) },
        { label: "Type", key: "kind" }, { label: "Verdict", render: verdictBadge }, { label: "Run", render: (e) => (e.created_at_utc || "").slice(0, 10) },
        { label: "Commit", render: (e) => (e.commit || "").slice(0, 7) }], R.experiments)));
    if (R.study_a) box.append(studyA(R.study_a, ex["FCS-A-us-banks-2023"]));
    if (R.study_b) box.append(studyB(R.study_b, ex["FCS-B-us-banks-2008"]));
    if (R.study_c) box.append(studyC(R.study_c, ex["FCS-C-supplier-contagion"]));
    if (R.study_d) box.append(studyD(R.study_d, R.study_d_real_capital, ex["FCS-D-bis-reconstruction"]));
    if (R.industrial) box.append(industrial(R.industrial, R.industrial_missing, ex["FCS-I-industrial-systemic"]));
    if (R.s1?.length) box.append(s1(R.s1, ex["FCS-S1-gai-kapadia-window"]));
    if (R.s2?.length) box.append(s2(R.s2, ex["FCS-S2-network-structure"]));
    if (R.s3?.length) box.append(s3(R.s3, ex["FCS-S3-centrality-predicts-contagion"]));
    if (R.s4?.length) box.append(s4(R.s4, ex["FCS-S4-interventions"]));
  }

  function studyA(a, e) {
    const names = { log_assets: "size", uninsured_share: "uninsured share", unrealized_sec_loss_ta: "unrealised losses",
      equity_ta: "equity / assets", cash_ta: "cash / assets", N1_glt_iv: "N1 fire-sale vulnerability",
      N2_overlap_centrality: "N2 overlap centrality", N3_interbank_debtrank: "N3 interbank DebtRank" };
    const base = Object.entries(a.main.baseline).filter(([k]) => !k.startsWith("_") && k !== "const");
    const cats = [...base.map(([k]) => names[k] || k), ...Object.values(a.main.tests).map((t) => names[t.feature] || t.feature)];
    const ts = [...base.map(([, v]) => v.t), ...Object.values(a.main.tests).map((t) => t.t)];
    const tch = h("div");
    barChart(tch, { categories: cats, series: [{ name: "t-statistic (HC3)", values: ts }], yFormat: (v) => v.toFixed(1), height: 240, rotate: true });
    const dch = h("div");
    const dec = a.deciles || {};
    const keys = ["uninsured_share", "unrealized_sec_loss_ta", "N1_glt_iv", "N2_overlap_centrality"].filter((k) => dec[k]);
    if (keys.length) lineChart(dch, { x: dec[keys[0]].map((d) => d.decile), series: keys.map((k) => ({ name: names[k], values: dec[k].map((d) => d.mean_g) })),
      xFormat: (v) => `decile ${v}`, yFormat: (v) => fmt.pct(v, 1), height: 230, markers: true });
    const sup = Object.entries(a.main.tests).filter(([, t]) => t.supported).map(([k]) => k);
    const fr = (a.failed_ranks || []).map((r) => ({ name: r.NAME, unins: r.uninsured_share_pctile, unreal: r.unrealized_sec_loss_ta_pctile,
      n1: r.N1_glt_iv_pctile, n2: r.N2_overlap_centrality_pctile, m1: r.M1_run_fragility_pctile, size: r.log_assets_pctile }));
    return section(e?.id || "A", "A. US banks in 2023: did network position predict who was hit?", [
      h("p", {}, `${a.main.n} banks with at least $1bn of assets, features from 2022-12-31, outcome = deposit growth in 2023Q1. ` +
        `${sup.length ? "Supported: " + sup.join(", ") : "None of the three network measures adds to the balance sheet after Holm's correction"} ` +
        `(network t-statistics ${Object.values(a.main.tests).map((t) => t.t.toFixed(2)).join(", ")}; baseline R² ${(a.main.baseline._r2 * 100).toFixed(1)}%). ` +
        `Uninsured deposits and unrealised securities losses carry the signal. Run fragility vs uninsured share alone: Spearman difference ${a.secondary.m1_vs_uninsured.diff.toFixed(3)} ` +
        `(95% CI ${a.secondary.m1_vs_uninsured.lo.toFixed(3)} to ${a.secondary.m1_vs_uninsured.hi.toFixed(3)}), so the structural measure did not beat the simple ratio.`),
      h("div.cs-grid2e", {}, h("div", {}, h("h4", {}, "Coefficients (one regression each)"), tch),
        h("div", {}, h("h4", {}, "Mean deposit growth by feature decile"), dch)),
      h("h4", {}, `The ${fr.length} failed banks in the sample: percentile among all banks (1.00 = most fragile)`),
      table([{ label: "Bank", key: "name" }, { label: "Size", render: (r) => r.size.toFixed(2), num: true },
        { label: "Uninsured", render: (r) => r.unins.toFixed(2), num: true }, { label: "Unrealised loss", render: (r) => r.unreal.toFixed(2), num: true },
        { label: "N1", render: (r) => r.n1.toFixed(2), num: true }, { label: "N2", render: (r) => r.n2.toFixed(2), num: true },
        { label: "M1 run", render: (r) => r.m1.toFixed(2), num: true }], fr),
      h("p.cs-note", {}, `Placebo (2018Q4 → 2019Q1): t = ${Object.values(a.placebo.tests).map((t) => t.t.toFixed(2)).join(", ")}. Three failures are too few for inference; AUCs are descriptive (size alone: ${a.failures.auc.log_assets.auc.toFixed(3)}).`),
    ], e);
  }

  function studyB(b, e) {
    const ch = h("div");
    const ex = b.exploratory;
    barChart(ch, { categories: ["balance sheet", "+ direct loss / equity", "+ fire-sale vulnerability (N1)", "+ both"],
      series: [{ name: "test AUC", values: [ex.baseline.auc_test, ex.baseline_plus_direct.auc_test, ex.baseline_plus_N1.auc_test, ex.baseline_plus_direct_plus_N1.auc_test] }],
      yFormat: (v) => v.toFixed(2), height: 220 });
    return section(e?.id || "B", "B. Bank failures 2008-2011: chronological train / test", [
      h("p", {}, `Trained on ${b.n_train} banks (2007Q4, ${b.fail_train} failures in 2008-09), tested on ${b.n_test} banks (2009Q4, ${b.fail_test} failures in 2010-11). ` +
        `Adding GLT fire-sale vulnerability raises the test AUC from ${b.baseline.auc_test.toFixed(3)} to ${b.baseline_plus_N1.auc_test.toFixed(3)} ` +
        `(difference ${b.B1.diff.toFixed(3)}, 95% CI ${b.B1.lo.toFixed(3)} to ${b.B1.hi.toFixed(3)}) - B1 is ${b.B1.supported ? "supported" : "not supported"}. ` +
        `But a non-network term with the same form (own losses / equity) delivers ${ex.direct_vs_baseline.diff.toFixed(3)} of it; the spillover adds ${ex.N1_beyond_direct.diff.toFixed(3)} beyond that (exploratory).`),
      ch], e);
  }

  function studyC(c, e) {
    const m = c.main, p = c.placebo;
    const ch = h("div");
    barChart(ch, { categories: ["event window [-1, +1]", "placebo, one year earlier"], series: [{ name: "mean CAR", values: [m.car_m1_p1.mean, p.car_m1_p1.mean],
      lo: [m.car_m1_p1.mean - 1.96 * m.car_m1_p1.se_cluster, p.car_m1_p1.mean - 1.96 * p.car_m1_p1.se_cluster],
      hi: [m.car_m1_p1.mean + 1.96 * m.car_m1_p1.se_cluster, p.car_m1_p1.mean + 1.96 * p.car_m1_p1.se_cluster] }], yFormat: (v) => fmt.pct(v, 1), height: 200 });
    const bd = h("div");
    if (c.by_dependence?.length) barChart(bd, { categories: c.by_dependence.map((r) => r.bucket), series: [{ name: "mean CAR [-1, +1]", values: c.by_dependence.map((r) => r.mean) }],
      yFormat: (v) => fmt.pct(v, 1), height: 200 });
    return section(e?.id || "C", "C. Supply chains: do suppliers suffer when a customer files for bankruptcy?", [
      h("p", {}, `${m.n_events} customer bankruptcies (8-K Item 1.03, 2004-2024) with ${m.n_pairs} supplier links (Compustat customer segments via WRDS). ` +
        `Mean 3-day market-adjusted return ${fmt.pct(m.car_m1_p1.mean, 2)} (t ${m.car_m1_p1.t.toFixed(2)}, one-sided p ${m.car_m1_p1.p_one_sided_lt0.toFixed(3)}, Holm ${m.C1.p_holm.toFixed(3)}): C1 ${m.C1.supported ? "supported" : "not supported"}. ` +
        `Slope on dependence ${m.C2_slope ? m.C2_slope.slope.toFixed(3) : "–"} (t ${m.C2_slope ? m.C2_slope.t.toFixed(2) : "–"}): C2 ${m.C2?.supported ? "supported" : "not supported"}. ` +
        `The same pairs a year earlier show ${fmt.pct(p.car_m1_p1.mean, 2)} (t ${p.car_m1_p1.t.toFixed(2)}), so the drop is not specific to the filing. ` +
        `Link check: ${c.link_handcheck ? `${c.link_handcheck.correct} of ${c.link_handcheck.n} customer links correct, ${c.link_handcheck.ambiguous} ambiguous` : "n/a"}. Only aggregates are published (licensed data).`),
      h("div.cs-grid2e", {}, h("div", {}, h("h4", {}, "Mean abnormal return with 95% CI (clustered by event)"), ch),
        h("div", {}, h("h4", {}, "By the customer's share of supplier sales"), bd))], e);
  }

  function studyD(d, d2, e) {
    const q = d.quarters;
    const ch = h("div"), sp = h("div");
    // One colour per method in both charts (colour follows the entity, not its position in the list).
    const col = { truth: seriesColor(0), me: seriesColor(1), md: seriesColor(2), fe: seriesColor(3) };
    lineChart(ch, { x: q.map((_, k) => k), xTicks: q.map((_, k) => k).filter((k) => k % 8 === 0), xFormat: (k) => q[Math.round(k)]?.period || "",
      series: [{ name: "true network", color: col.truth, values: q.map((r) => r.true_mean_defaults) },
        { name: "max entropy", color: col.me, values: q.map((r) => r.ME_mean_defaults) },
        { name: "min density", color: col.md, values: q.map((r) => r.MD_mean_defaults) },
        { name: "fitness ensemble", color: col.fe, values: q.map((r) => r.FE_mean_defaults) }],
      yFormat: (v) => v.toFixed(1), height: 240 });
    lineChart(sp, { x: q.map((_, k) => k), xTicks: q.map((_, k) => k).filter((k) => k % 8 === 0), xFormat: (k) => q[Math.round(k)]?.period || "",
      series: [{ name: "max entropy", color: col.me, values: q.map((r) => r.ME_debtrank_spearman) },
        { name: "min density", color: col.md, values: q.map((r) => r.MD_debtrank_spearman) },
        { name: "fitness ensemble", color: col.fe, values: q.map((r) => r.FE_debtrank_spearman) }], yFormat: (v) => v.toFixed(2), height: 200, yMax: 1 });
    const s = d.summary;
    return section(e?.id || "D", "D. Missing links: reconstructing the BIS cross-border bank network", [
      h("p", {}, `True bilateral claims among reporting banking systems, ${s.n_quarters} quarters (${s.first} - ${s.last}). With only each system's totals: ` +
        `maximum entropy understates defaults per single trigger in ${s.D1_ME_underestimates.sign_test.k} of ${s.D1_ME_underestimates.sign_test.n_nonzero} quarters (mean ${s.D1_ME_underestimates.block_bootstrap.mean.toFixed(2)}), ` +
        `minimum density overstates it in ${s.D2_MD_overestimates.sign_test.k} of ${s.D2_MD_overestimates.sign_test.n_nonzero} (mean +${s.D2_MD_overestimates.block_bootstrap.mean.toFixed(2)}), ` +
        `the fitness ensemble is ${s.D3_FE_beats_ME.supported ? "better" : "worse"} than maximum entropy at DebtRank (D3 ${s.D3_FE_beats_ME.supported ? "supported" : "not supported"}), ` +
        `and maximum-entropy rankings stay close to the truth (median Spearman ${s.D4_ME_ranking.median_spearman.toFixed(3)}, top-5 overlap ${fmt.pct(s.D4_ME_ranking.mean_top5_overlap, 0)}).` +
        (d2 ? ` With reported capital instead of the stylised buffer (exploratory, from 2013): same signs, smaller errors (${d2.summary.D1_ME_underestimates.block_bootstrap.mean.toFixed(3)} / +${d2.summary.D2_MD_overestimates.block_bootstrap.mean.toFixed(3)} defaults).` : "")),
      h("h4", {}, "Mean defaults after one banking system fails (capital = half its interbank claims)"), ch,
      h("h4", {}, "Rank correlation of DebtRank with the true network"), sp], e);
  }

  function industrial(I, miss, e) {
    const kids = [h("p", {}, "Each bar is the average share of equity the other companies lose when that one company defaults, " +
      "under the base parameters. Rank stability is the mean Kendall τ between this ranking and the rankings under a " +
      "24-point grid of parameters the filings do not disclose: loss given default 40-80%, how long lost revenue keeps hitting " +
      "profits (3-6 months), a supplier's input share where none is disclosed (5-15%) and the share of an input that cannot be " +
      "replaced in time (0.3-0.7).")];
    for (const [, r] of Object.entries(I.networks || {})) {
      const ch = h("div");
      const top = r.top.slice(0, 8);
      hbarChart(ch, { labels: top.map((t) => t.name), values: top.map((t) => t.impact), format: (v) => fmt.pct(v, 1),
        extra: top.map(() => `rank stability (Kendall τ across parameters) ${fmt.num(r.rank_stability, 2)}`) });
      kids.push(h("div", {}, h("h4", {}, `${r.title}: equity others lose when each node fails (rank stability τ ${fmt.num(r.rank_stability, 2)})`), ch));
    }
    if (miss) kids.push(h("p", {}, miss.summary_text || ""));
    return section(e?.id || "I", "Industrial networks: who is systemically important?", kids, e);
  }

  function s1(rows, e) {
    const ch = h("div");
    lineChart(ch, { x: rows.map((r) => r.z), series: [{ name: "analytic", values: rows.map((r) => r.p_global_analytic) },
      { name: "simulated", values: rows.map((r) => r.p_global_mc), band: [rows.map((r) => r.p_global_mc - 1.96 * r.p_global_mc_se), rows.map((r) => r.p_global_mc + 1.96 * r.p_global_mc_se)] },
      { name: "extent when global", values: rows.map((r) => r.extent_given_global), dash: true }], xFormat: (v) => `z = ${v}`, yFormat: (v) => fmt.pct(v, 0), height: 240, markers: true, yMin: 0, yMax: 1 });
    const inside = rows.filter((r) => r.p_global_analytic > 0);
    const gap = Math.max(...inside.map((r) => Math.abs(r.p_global_analytic - r.p_global_mc)));
    const edge = rows.filter((r) => r.p_global_analytic === 0 && r.p_global_mc > 0.05);
    return section(e?.id || "S1", "S1. The contagion window", [h("p", {}, `Directed random networks, 1,000 banks, interbank assets 20% and capital 4% of assets. Inside the window the generating-function result and 300 simulations per point agree within ${fmt.pct(gap, 1)}. ` +
      (edge.length ? `At z = ${edge.map((r) => r.z).join(", ")} the first-order theory says zero but ${edge.map((r) => fmt.pct(r.p_global_mc, 0)).join(", ")} of shocks still wipe out ${fmt.pct(edge[0].extent_given_global, 0)} of banks: rare but total collapses (robust-yet-fragile).` : "")), ch], e);
  }

  function s2(rows, e) {
    const crs = [...new Set(rows.map((r) => r.capital_ratio))];
    const structs = [...new Set(rows.map((r) => r.structure))];
    const ch = h("div");
    barChart(ch, { categories: structs.map((s) => s.replace("_", "-")), series: crs.map((c) => ({ name: `capital ${fmt.pct(c, 0)}`, values: structs.map((s) => rows.find((r) => r.structure === s && r.capital_ratio === c).p_any_contagion) })),
      yFormat: (v) => fmt.pct(v, 0), height: 240 });
    const ch2 = h("div");
    barChart(ch2, { categories: structs.map((s) => s.replace("_", "-")), series: crs.map((c) => ({ name: `capital ${fmt.pct(c, 0)}`, values: structs.map((s) => rows.find((r) => r.structure === s && r.capital_ratio === c).es95_lost_assets) })),
      yFormat: (v) => fmt.pct(v, 0), height: 240 });
    const r4 = rows.filter((r) => r.capital_ratio === crs[0]).sort((a, b) => a.p_any_contagion - b.p_any_contagion);
    return section(e?.id || "S2", "S2. How network structure changes systemic risk", [h("p", {}, `Same balance sheets, six structures, 4,000 draws of correlated fundamental defaults (same draws for every structure). ` +
      `At ${fmt.pct(crs[0], 0)} capital the probability of any contagion ranges from ${fmt.pct(r4[0].p_any_contagion, 1)} (${r4[0].structure.replace("_", "-")}) to ${fmt.pct(r4[r4.length - 1].p_any_contagion, 1)} (${r4[r4.length - 1].structure.replace("_", "-")}).`),
      h("div.cs-grid2e", {}, h("div", {}, h("h4", {}, "Probability of any contagion"), ch), h("div", {}, h("h4", {}, "Expected shortfall (95%) of assets lost"), ch2))], e);
  }

  function s3(rows, e) {
    const regs = [...new Set(rows.map((r) => r.regime))];
    const ms = [...new Set(rows.map((r) => r.measure))];
    const ch = h("div");
    barChart(ch, { categories: ms.map((m) => m.replace("_", " ")), series: regs.map((g) => ({ name: g, values: ms.map((m) => rows.find((r) => r.regime === g && r.measure === m)?.mean_spearman ?? NaN),
      lo: ms.map((m) => { const r = rows.find((x) => x.regime === g && x.measure === m); return r ? r.mean_spearman - 1.96 * r.se : NaN; }),
      hi: ms.map((m) => { const r = rows.find((x) => x.regime === g && x.measure === m); return r ? r.mean_spearman + 1.96 * r.se : NaN; }) })),
    yFormat: (v) => v.toFixed(2), height: 250, rotate: true });
    const best = regs.map((g) => rows.filter((r) => r.regime === g).sort((a, b) => b.mean_spearman - a.mean_spearman)[0]);
    const csv = h("button.cs-btn", { type: "button", on: { click: () => download("s3_centrality.csv", toCSV(rows, Object.keys(rows[0]))) } }, "Download CSV");
    return section(e?.id || "S3", "S3. Does centrality predict contagion?", [h("p", {}, `Trained on 200 random networks, tested on 200 new ones: rank correlation between each measure and the losses a node's default causes. ` +
      best.map((b) => `${b.regime}: best is ${b.measure.replace("_", " ")} (${b.mean_spearman.toFixed(2)})`).join("; ") + ". Sophisticated centralities do not beat the simplest exposure measure, and a learned combination does not either."), ch, csv], e);
  }

  function s4(rows, e) {
    const structs = [...new Set(rows.map((r) => r.structure))];
    const ints = [...new Set(rows.map((r) => r.intervention))].filter((x) => x !== "baseline");
    const ch = h("div");
    barChart(ch, { categories: ints.map((x) => x.replace(/_/g, " ")), series: structs.map((s) => ({ name: s.replace("_", "-"),
      values: ints.map((x) => rows.find((r) => r.structure === s && r.intervention === x).diff_vs_baseline),
      lo: ints.map((x) => rows.find((r) => r.structure === s && r.intervention === x).diff_lo),
      hi: ints.map((x) => rows.find((r) => r.structure === s && r.intervention === x).diff_hi) })),
    yFormat: (v) => v.toFixed(0), height: 260, rotate: true });
    const lines = structs.map((s) => {
      const cap = rows.filter((r) => r.structure === s && r.intervention.startsWith("capital")).sort((a, b) => a.diff_vs_baseline - b.diff_vs_baseline)[0];
      return `${s.replace("_", "-")}: best capital rule ${cap.intervention.replace(/_/g, " ")}`;
    });
    return section(e?.id || "S4", "S4. Which interventions reduce cascades? (equal capital budgets)", [h("p", {}, `Change in mean contagion defaults vs baseline, same random draws. ${lines.join("; ")}. Targeting is not reliably better than uniform buffers: it depends on the structure and on the targeting measure. Exposure caps remove almost all contagion here, but they constrain lending rather than add capital.`), ch], e);
  }
  return {};
}
