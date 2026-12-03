// @ts-check
import { hbarChart } from "../charts.js";
import { systemicImportance } from "../engine.js";
import { GraphView, KIND_LABEL, shapeLegend } from "../graph.js";
import { clear, esc, fmt, h, verificationBadge } from "../ui.js";

export const VERB = { loan: "lends to", interbank: "lends to", credit_facility: "provides a credit facility to",
  bond_holding: "holds bonds of", equity_holding: "holds shares of", deposit: "keeps deposits at", supply: "supplies",
  contract: "provides capacity / services to", guarantee: "guarantees obligations of", ownership: "owns",
  government_support: "supports", asset_holding: "holds", io_flow: "sells inputs to" };
const GROUPS = { credit: ["loan", "interbank", "credit_facility", "bond_holding", "deposit", "guarantee"],
  supply: ["supply", "contract", "io_flow"], equity: ["equity_holding", "ownership"], assets: ["asset_holding"],
  support: ["government_support"] };
const VERIFIED = new Set(["filed_quantified", "filed_named", "official_statistics"]);
const ATTRS = [["total_assets", "Total assets", fmt.musd], ["equity", "Equity / capital", fmt.musd],
  ["revenue", "Revenue", fmt.musd], ["liquid_assets", "Liquid assets", fmt.musd], ["runnable_funding", "Runnable funding", fmt.musd],
  ["short_term_debt", "Debt due within a year", fmt.musd], ["uninsured_share", "Uninsured share of deposits", fmt.pct],
  ["unrealized_securities_loss", "Unrealised securities loss", fmt.musd], ["rate_sensitivity", "Loss per +100bp / assets", (v) => fmt.pct(v, 2)],
  ["contribution_margin", "Contribution margin", fmt.pct], ["inventory_weeks", "Inventory (weeks)", (v) => fmt.num(v, 1)],
  ["interbank_claims", "Claims on network", fmt.musd], ["interbank_liabilities", "Liabilities to network", fmt.musd],
  ["market_depth", "Market depth (price impact)", fmt.musd], ["shock_2022", "2022 mark-to-market shock", fmt.pct], ["pd", "Default probability", fmt.pct]];

/** Strongest exposure paths into node `target` through the credit channel: who loses if it defaults. */
export function exposurePaths(store, target, top = 8) {
  const inp = store.inp, n = inp.n;
  const a = store.agentOfNode.get(target);
  if (a === undefined) return [];
  const cost = (i, j) => {
    const e = inp.equity[i];
    if (!Number.isFinite(e) || e <= 0) return Infinity;
    const lam = Math.min(1, inp.A[i * n + j] / e);
    return lam > 0 ? -Math.log(lam) : Infinity;
  };
  const dist = new Float64Array(n).fill(Infinity), next = new Int32Array(n).fill(-1), done = new Uint8Array(n);
  dist[a] = 0;
  for (let it = 0; it < n; it++) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!done[i] && (u < 0 || dist[i] < dist[u])) u = i;
    if (u < 0 || !Number.isFinite(dist[u])) break;
    done[u] = 1;
    for (let i = 0; i < n; i++) {
      if (done[i]) continue;
      const c = cost(i, u);
      if (dist[u] + c < dist[i]) { dist[i] = dist[u] + c; next[i] = u; }
    }
  }
  const out = [];
  for (let i = 0; i < n; i++) {
    if (i === a || !Number.isFinite(dist[i])) continue;
    const path = [i];
    while (path[path.length - 1] !== a && path.length <= n) path.push(next[path[path.length - 1]]);
    out.push({ agent: i, strength: Math.exp(-dist[i]), path: path.map((x) => store.payload.agents[x]) });
  }
  out.sort((x, y) => y.strength - x.strength);
  return out.slice(0, top);
}

export function networkView(panel, store) {
  const canvasWrap = h("div.cs-canvas-wrap");
  const inspector = h("div.cs-stack");
  let colorMode = "kind";
  let verMode = "all";
  const groupOn = { credit: true, supply: true, equity: true, assets: false, support: true };
  const graph = new GraphView(canvasWrap, {
    onSelect: (i) => store.select(i),
    tipExtra: (i) => {
      if (colorMode === "impact" && store.si) {
        const a = store.agentOfNode.get(i);
        return a === undefined ? "" : `If it defaults, the others lose ${fmt.pct(store.si.impact_mean_rel_loss[a], 2)} of equity on average`;
      }
      return "";
    },
  });
  const search = h("input", { type: "search", placeholder: "Find a node…", "aria-label": "Find a node", list: "cs-node-list" });
  const dl = h("datalist", { id: "cs-node-list" });
  search.addEventListener("change", () => {
    const i = store.payload.nodes.findIndex((n) => n.name.toLowerCase() === search.value.toLowerCase());
    if (i >= 0) store.select(i);
  });
  const colorSel = h("select", { "aria-label": "Colour nodes by" },
    h("option", { value: "kind" }, "Node type"), h("option", { value: "impact" }, "Systemic impact (computed)"),
    h("option", { value: "sim" }, "Last simulation"));
  colorSel.addEventListener("change", () => { colorMode = colorSel.value; if (colorMode === "impact" && !store.si) computeSI(); applyColors(); });
  const verSel = h("select", { "aria-label": "Edges by verification" },
    h("option", { value: "all" }, "All relationships"), h("option", { value: "verified" }, "Verified only (filings, official data)"),
    h("option", { value: "nohyp" }, "Hide hypothetical"));
  verSel.addEventListener("change", () => { verMode = verSel.value; applyFilter(); });
  const groupBoxes = h("div.cs-row", {}, Object.keys(GROUPS).map((g) => {
    const cb = h("input", { type: "checkbox", checked: groupOn[g] });
    cb.addEventListener("change", () => { groupOn[g] = cb.checked; applyFilter(); });
    return h("label", { style: { fontSize: "12.5px" } }, cb, ` ${g}`);
  }));
  const legendBox = h("div");
  const summary = h("p.cs-note");
  panel.append(
    h("div.cs-row", { style: { marginBottom: "10px" } },
      h("div.cs-ctl", {}, h("label", {}, "Find"), search, dl),
      h("div.cs-ctl", {}, h("label", {}, "Colour by"), colorSel),
      h("div.cs-ctl", {}, h("label", {}, "Evidence"), verSel),
      h("div.cs-ctl", {}, h("label", {}, "Channels shown"), groupBoxes),
      h("button.cs-btn", { type: "button", on: { click: () => graph.resetView() } }, "Reset view")),
    h("div.cs-grid2", {}, h("div", {}, canvasWrap, legendBox, summary), inspector));

  function applyFilter() {
    const allowed = new Set(Object.entries(GROUPS).filter(([g]) => groupOn[g]).flatMap(([, t]) => t));
    graph.edgeFilter = (e) => allowed.has(e.type) && (verMode === "all" || (verMode === "verified" ? VERIFIED.has(e.ver) : e.ver !== "hypothetical"));
    graph.draw();
  }

  function computeSI() {
    store.si = systemicImportance(store.inp, store.payload.params);
  }

  function applyColors() {
    const c = graph.col;
    const p = store.payload;
    clear(legendBox);
    graph.nodeMark = null;
    if (colorMode === "impact" && store.si) {
      const v = store.si.impact_mean_rel_loss;
      const mx = Math.max(1e-12, ...Array.from(v).filter(Number.isFinite));
      graph.nodeColor = (i) => {
        const a = store.agentOfNode.get(i);
        if (a === undefined || !Number.isFinite(v[a])) return c.rule;
        return c.seq[Math.min(4, Math.floor(5 * v[a] / mx * 0.999))];
      };
      legendBox.append(h("div.cs-legend", {}, h("span", {}, "Equity loss its default causes, low → high"),
        ...c.seq.map((col) => h("i", { style: { background: col } })), h("span", {}, "grey = cannot default here")));
    } else if (colorMode === "sim" && store.sim) {
      const res = store.sim.res;
      graph.nodeColor = (i) => {
        const a = store.agentOfNode.get(i);
        if (a === undefined) return c.rule;
        if (res.defaulted[a]) return c.critical;
        const e0 = store.inp.equity[a];
        if (!Number.isFinite(e0) || e0 <= 0) return c.rule;
        const loss = Math.min(1, Math.max(0, res.loss[a] / e0));
        return c.seq[Math.min(4, Math.floor(loss * 5 * 0.999))];
      };
      graph.nodeMark = (i) => { const a = store.agentOfNode.get(i); return a !== undefined && res.defaulted[a] ? "default" : null; };
      legendBox.append(h("div.cs-legend", {}, h("span", {}, "Equity lost 0% → 100%"), ...c.seq.map((col) => h("i", { style: { background: col } })),
        h("span", {}, h("i", { style: { background: c.critical } }), "✕ defaulted")));
    } else {
      graph.nodeColor = null;
      const kinds = [...new Set(p.nodes.map((n) => n.kind))];
      legendBox.append(shapeLegend(kinds));
    }
    legendBox.append(h("div.cs-legend", {}, h("span", {}, "Edges: solid = filing / official data, long dash = derived or unnamed counterparty, short dash = hypothetical")));
    graph.draw();
  }

  function renderInspector(i) {
    clear(inspector);
    const p = store.payload;
    if (i < 0) {
      inspector.append(h("div.cs-card", {}, h("h3", {}, p.title), h("p", { style: { marginTop: "6px" } }, p.description),
        h("p.cs-note", { style: { marginTop: "8px" } }, "Click a node to see its balance sheet, its relationships with their sources, and who would lose if it failed."),
        ...(p.notes || []).map((t) => h("p.cs-note", { style: { marginTop: "6px" } }, t))));
      siCard();
      return;
    }
    const nd = p.nodes[i];
    const a = nd.attrs || {};
    const kv = h("dl.cs-kv");
    for (const [k, label, f] of ATTRS) {
      if (a[k] === undefined || a[k] === null) continue;
      kv.append(h("dt", {}, label), h("dd", {}, f(a[k])));
      if (nd.attr_sources && nd.attr_sources[k]) kv.append(h("div.cs-src", {}, nd.attr_sources[k]));
    }
    const agent = store.agentOfNode.get(i);
    const unknown = agent !== undefined && store.inp.no_default[agent] && nd.kind !== "government";
    inspector.append(h("div.cs-card", {},
      h("div.cs-card__head", {}, h("h3", {}, nd.name), h("span.cs-badge", {}, KIND_LABEL[nd.kind] || nd.kind)),
      h("p.cs-note", {}, [nd.sector, nd.country].filter(Boolean).join(" · ")),
      unknown ? h("p.cs-note", { style: { marginTop: "6px" } }, "No capital figure is available, so this node is never declared in default; it still passes shocks on.") : null,
      h("div", { style: { marginTop: "8px" } }, kv)));
    const rel = h("div.cs-stack");
    const inc = p.edges.map((e, k) => [e, k]).filter(([e]) => e.s === i || e.t === i);
    const shown = inc.filter(([e]) => e.type !== "asset_holding" || nd.kind === "asset_class").slice(0, 60);
    for (const [e] of shown.sort((x, y) => (y[0].amount || 0) - (x[0].amount || 0))) {
      const other = e.s === i ? e.t : e.s;
      const otherLink = h("a", { href: "#", on: { click: (ev) => { ev.preventDefault(); store.select(other); } } }, p.nodes[other].name);
      const line = e.s === i ? h("div", {}, `${nd.name} ${VERB[e.type] || e.type} `, otherLink)
        : h("div", {}, otherLink, ` ${VERB[e.type] || e.type} ${nd.name}`);
      const meta = [];
      if (e.amount) meta.push(fmt.musd(e.amount));
      if (e.share_s) meta.push(`${fmt.pct(e.share_s)} of ${p.nodes[e.s].name}'s revenue`);
      if (e.share_t) meta.push(`${fmt.pct(e.share_t)} of ${p.nodes[e.t].name}'s inputs`);
      if (e.as_of) meta.push(`as of ${e.as_of}`);
      const srcs = (e.src || []).map((s) => h("div", {},
        s.quote ? h("div.cs-quote", {}, `“${s.quote}”`) : null,
        h("div.cs-note", {}, s.url ? h("a", { href: s.url, target: "_blank", rel: "noopener" }, s.doc || "source") : (s.doc || ""),
          s.accession ? ` · ${s.accession}` : "", s.date ? ` · ${s.date}` : "")));
      rel.append(h("div", { style: { borderTop: "1px solid var(--cs-rule)", paddingTop: "8px" } }, line,
        h("div.cs-row", { style: { gap: "6px", marginTop: "3px" } }, verificationBadge(e.ver), h("span.cs-note", {}, meta.join(" · "))),
        srcs.length ? h("details.cs-details", {}, h("summary", {}, "Source"), ...srcs) : null));
    }
    inspector.append(h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Relationships"),
      h("span.cs-note", {}, `${inc.length}`)), rel.childNodes.length ? rel : h("p.cs-note", {}, "None in this network.")));
    if (agent !== undefined) {
      const paths = exposurePaths(store, i);
      const box = h("div.cs-stack");
      if (!paths.length) box.append(h("p.cs-note", {}, "No credit exposures to this node in the network."));
      for (const pp of paths) box.append(h("div", {}, h("b", {}, p.nodes[pp.path[0]].name), " ",
        h("span.cs-note", {}, `${fmt.pct(pp.strength)} of equity per unit of loss`),
        h("div.cs-note", {}, pp.path.map((k) => p.nodes[k].name).join(" → "))));
      inspector.append(h("div.cs-card", {}, h("h3", {}, `Who is exposed to ${nd.name}`),
        h("p.cs-note", { style: { margin: "4px 0 8px" } }, "Strongest credit paths: the product of exposure / equity along the chain (first-order, before recovery)."), box));
    }
  }

  function siCard() {
    const box = h("div");
    const btn = h("button.cs-btn", { type: "button" }, store.si ? "Recompute" : "Compute systemic importance");
    btn.addEventListener("click", () => { btn.disabled = true; setTimeout(() => { computeSI(); render(); btn.disabled = false; }, 10); });
    const render = () => {
      clear(box);
      if (!store.si) return;
      const p = store.payload;
      const si = store.si;
      const rows = p.agents.map((k, a) => ({ k, v: si.impact_mean_rel_loss[a], d: si.impact_defaults[a], w: si.impact_equity_loss_pct[a], m: si.impact_max_rel_loss[a] }))
        .filter((r) => Number.isFinite(r.v)).sort((x, y) => y.v - x.v).slice(0, 12);
      hbarChart(box, { labels: rows.map((r) => p.nodes[r.k].name), values: rows.map((r) => r.v), format: (v) => fmt.pct(v, 2),
        extra: rows.map((r) => `${r.d} further defaults · worst-hit loses ${fmt.pct(r.m, 0)} · ${fmt.pct(r.w, 2)} of all equity`), onClick: (j) => store.select(rows[j].k) });
    };
    render();
    inspector.append(h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Systemic importance"), btn),
      h("p.cs-note", { style: { marginBottom: "8px" } }, "Average share of equity the other nodes lose when each node alone defaults (every node weighted equally), with this network's default parameters."), box));
  }

  const onNetwork = (p) => {
    graph.setNetwork(p);
    clear(dl);
    for (const n of p.nodes) dl.append(h("option", { value: n.name }));
    summary.textContent = `${p.summary.nodes} nodes · ${p.summary.edges} relationships · ` +
      Object.entries(p.summary.verification).map(([k, v]) => `${v} ${k.replace("_", " ")}`).join(", ");
    groupOn.assets = p.nodes.some((n) => n.kind === "asset_class") && p.nodes.length < 60;
    for (const [k, cb] of Object.keys(GROUPS).map((g, idx) => [g, groupBoxes.children[idx].querySelector("input")])) cb.checked = groupOn[k];
    // when reconstructed or assumed links dominate, start with the verified ones (the rest is one click away)
    const v = p.summary.verification || {};
    const soft = (v.derived || 0) + (v.hypothetical || 0);
    const hasVerified = Object.entries(v).some(([k, c]) => VERIFIED.has(k) && c > 0);
    verMode = hasVerified && soft > 0.5 * p.summary.edges ? "verified" : "all";
    verSel.value = verMode;
    if (colorMode === "impact") computeSI();
    applyFilter();
    applyColors();
    renderInspector(-1);
  };
  store.on("network", onNetwork);
  store.on("select", (i) => { graph.select(i); renderInspector(i); });
  store.on("sim", () => { if (colorMode === "sim") applyColors(); });
  if (store.payload) onNetwork(store.payload);
  return { onShow: () => graph.resize() };
}
