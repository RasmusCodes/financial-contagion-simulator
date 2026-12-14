// @ts-check
/**
 * Math lab cards for the algorithms beyond the original six: centrality, components and betweenness, default costs,
 * fire sales, cross-holdings, the matrix logarithm, infectious defaults, Merton, Vasicek and network reconstruction.
 * Inputs come from data/math.json (fcsim.mathlab.examples); the numerics are web/js/mathcore.js, which
 * web/test/parity.mjs checks against the Python package.
 */
import { barChart, hbarChart, heatmap, lineChart, miniNet, seriesColor } from "../charts.js";
import * as MC from "../mathcore.js";
import { wilson } from "../montecarlo.js";
import { clear, esc, fmt, h, seg, slider, table, tile } from "../ui.js";
import { M, card, checked, spanCard } from "./mathkit.js";

const sum = (x) => x.reduce((a, b) => a + b, 0);
const two = (left, right) => h("div.cs-grid2e", {}, left, right);
const block = (title, ...kids) => h("div", {}, h("h4", { style: { marginBottom: "6px" } }, title), ...kids);
const tiles = (...ts) => h("div.cs-tiles", {}, ...ts);
const col = (...kids) => h("div.cs-stack", {}, ...kids);
/** Whole-number axis ticks from lo to hi (iteration and round counts), at most about n of them. */
const intTicks = (lo, hi, n = 6) => {
  const step = Math.max(1, Math.ceil((hi - lo) / n));
  const out = [];
  for (let v = lo; v <= hi; v += step) out.push(v);
  return out;
};
const IF = "<mspace width='0.5em'/><mtext>if</mtext><mspace width='0.4em'/>";

// ---------------------------------------------------------------- centrality
export function centralityCard(ex) {
  const { names, W } = ex;
  const n = names.length;
  const rho = MC.spectralRadius(W);
  const ev = MC.eigenvectorCentrality(W), ht = MC.hits(W), bt = MC.betweenness(W), cl = MC.closeness(W);
  const inS = names.map((_, j) => W.reduce((s, r) => s + r[j], 0));
  const pos = names.map((_, i) => ({ x: 0.5 + 0.4 * Math.cos((2 * Math.PI * i) / n - Math.PI / 2),
    y: 0.5 + 0.48 * Math.sin((2 * Math.PI * i) / n - Math.PI / 2) }));
  const edges = [];
  W.forEach((r, i) => r.forEach((w, j) => { if (w > 0 && i !== j) edges.push({ s: i, t: j, w }); }));
  let method = "eigenvector", frac = 0.6, d = 0.85;
  const net = h("div"), chart = h("div"), tbl = h("div"), note = h("p.cs-note"), how = h("p.cs-note");
  const pick = seg([{ value: "eigenvector", label: "Eigenvector" }, { value: "katz", label: "Katz" }, { value: "pagerank", label: "PageRank" }],
    method, (v) => { method = v; draw(); });
  const sA = slider("Katz: α as a share of 1/ρ", { min: 0.1, max: 0.95, step: 0.05, value: frac, format: (v) => v.toFixed(2), onInput: (v) => { frac = v; draw(); } });
  const sD = slider("PageRank: damping d", { min: 0.5, max: 0.95, step: 0.05, value: d, format: (v) => v.toFixed(2), onInput: (v) => { d = v; draw(); } });
  function draw() {
    const kz = MC.katz(W, frac / rho), pr = MC.pagerank(W, d);
    const conf = {
      eigenvector: { path: ev.path.map((p) => { const s = Math.hypot(...p); return p.map((v) => v / s); }), score: ev.x, xf: (v) => `iteration ${v}`, how: "Power iteration x ← (Wᵀ + I)x / ‖x‖ from equal scores." },
      katz: { path: MC.katzWalks(W, frac / rho, 25), score: kz, xf: (v) => `walks up to length ${v}`, how: "Partial sums of β + αWᵀβ + α²(Wᵀ)²β + …: walks of every length into a node, each step discounted by α." },
      pagerank: { path: MC.pagerankPath(W, d, 30), score: pr, xf: (v) => `iteration ${v}`, how: "Power iteration x ← dPᵀx + (1 − d)/n, P = W with rows scaled to 1 (the package solves the linear system exactly)." },
    }[method];
    lineChart(chart, { x: conf.path.map((_, k) => k), series: names.map((nm, i) => ({ name: nm, values: conf.path.map((p) => p[i]) })),
      xFormat: conf.xf, yFormat: (v) => v.toFixed(2), height: 240 });
    how.textContent = conf.how;
    const mx = Math.max(...conf.score);
    miniNet(net, { title: "example exposure network", height: 270, edges,
      nodes: names.map((nm, i) => ({ label: nm, x: pos[i].x, y: pos[i].y, r: 8 + 14 * (conf.score[i] / mx), fill: seriesColor(i),
        tip: `<b>${esc(nm)}</b><br>${esc(method)} ${conf.score[i].toFixed(3)}<br>owed by others: ${inS[i]}` })) });
    clear(tbl);
    tbl.append(table([{ label: "Node", key: "n" }, { label: "In-strength", key: "s", num: true }, { label: "Eigenvector", key: "e", num: true },
      { label: "Katz", key: "k", num: true }, { label: "PageRank", key: "p", num: true }, { label: "Authority", key: "a", num: true },
      { label: "Hub", key: "hb", num: true }, { label: "Betweenness", key: "b", num: true }, { label: "Closeness", key: "c", num: true }],
    names.map((nm, i) => ({ n: nm, s: String(inS[i]), e: ev.x[i].toFixed(3), k: kz[i].toFixed(3), p: pr[i].toFixed(3),
      a: ht.authority[i].toFixed(3), hb: ht.hub[i].toFixed(3), b: bt[i].toFixed(3), c: cl[i].toFixed(3) }))));
    note.textContent = `W[i][j] is what node i loses if node j fails, so importance flows into a node along its in-edges (λx = Wᵀx): a node that many exposed lenders depend on ranks high. ρ(W) = ${rho.toFixed(3)}, so Katz needs α < 1/ρ = ${(1 / rho).toFixed(3)} (now α = ${(frac / rho).toFixed(3)}). The eigenvector iteration is shifted by I, which keeps the eigenvectors but stops a periodic graph from oscillating; it converged in ${ev.err.length} steps. Node size: the selected measure.`;
  }
  draw();
  return spanCard("Who matters? Centrality as a fixed point",
    M("<mi>λ</mi><mi>x</mi><mo>=</mo><msup><mi>W</mi><mo>⊤</mo></msup><mi>x</mi><mspace width='1.4em'/><mi>x</mi><mo>=</mo><mi>α</mi><msup><mi>W</mi><mo>⊤</mo></msup><mi>x</mi><mo>+</mo><mi>β</mi><mspace width='1.4em'/><mi>x</mi><mo>=</mo><mi>d</mi><msup><mi>P</mi><mo>⊤</mo></msup><mi>x</mi><mo>+</mo><mfrac><mrow><mn>1</mn><mo>−</mo><mi>d</mi></mrow><mi>n</mi></mfrac>"),
    h("div.cs-row", {}, pick), two(sA.el, sD.el), two(block("The network (node size = selected measure)", net), block("Iterates, node by node", chart, how)),
    tbl, note, checked("fcsim.graph.centrality"));
}

// ---------------------------------------------------------------- components and betweenness
export function componentsCard(ex) {
  const { names, edges } = ex;
  const n = names.length;
  const B = MC.zeros(n, n);
  for (const [i, j] of edges) B[i][j] = 1;
  const adj = MC.adjacency(B);
  const tj = MC.tarjan(adj), bow = MC.bowtie(B), bt = MC.betweenness(B);
  const POS = [[0.22, 0.32], [0.03, 0.62], [0.42, 0.32], [0.57, 0.02], [0.57, 0.66], [0.72, 0.34], [0.86, 0.34], [0.99, 0.34], [0.22, 0.98]];
  const PART = { core: ["core: strongly connected", seriesColor(0)], in: ["IN: reaches the core", seriesColor(1)],
    out: ["OUT: reached from the core", seriesColor(2)], other: ["other (tendril)", seriesColor(3)] };
  const partOf = (i) => (bow.core.includes(i) ? "core" : bow.in.includes(i) ? "in" : bow.out.includes(i) ? "out" : "other");
  const name = (v) => names[v];
  const describe = (e) => (e.type === "visit" ? `visit ${name(e.v)}: index ${e.index}`
    : e.type === "back" ? `edge ${name(e.v)} → ${name(e.w)} reaches the stack: low(${name(e.v)}) = ${e.low}`
      : e.type === "lift" ? `back at ${name(e.v)}: low(${name(e.v)}) = ${e.low}, from ${name(e.from)}`
        : `low(${name(e.v)}) = its index: component {${e.comp.map(name).join(", ")}}`);
  let k = 0, src = 1;
  const net = h("div"), state = h("div.cs-mono"), list = h("ol.cs-steps"), btab = h("div"), bchart = h("div");
  tj.trace.forEach((e) => list.append(h("li", {}, describe(e))));
  const btn = (label, fn) => { const b = h("button.cs-btn", { type: "button" }, label); b.addEventListener("click", fn); return b; };
  const controls = h("div.cs-row", {}, btn("◀ Back", () => { k = Math.max(0, k - 1); drawTrace(); }),
    btn("Step ▶", () => { k = Math.min(tj.trace.length, k + 1); drawTrace(); }),
    btn("Run to the end", () => { k = tj.trace.length; drawTrace(); }), btn("Restart", () => { k = 0; drawTrace(); }));
  const legend = h("div.cs-legend", {}, ...Object.values(PART).map(([lb, c]) => h("span", {}, h("i", { style: { background: c } }), lb)),
    h("span", {}, h("i", { style: { background: "var(--cs-accent-soft)", boxShadow: "inset 0 0 0 2px var(--cs-accent)" } }), "on the stack"),
    h("span", {}, h("i", { style: { background: "var(--cs-surface-2)", boxShadow: "inset 0 0 0 1px var(--cs-muted)" } }), "not visited yet"));
  function drawTrace() {
    const idx = new Array(n).fill(null), low = new Array(n).fill(null), done = new Array(n).fill(false), onStack = new Array(n).fill(false);
    let stack = [], cur = -1;
    for (const e of tj.trace.slice(0, k)) {
      if (e.type === "visit") { idx[e.v] = e.index; low[e.v] = e.index; stack = e.stack; }
      else if (e.type === "back" || e.type === "lift") low[e.v] = e.low;
      else { e.comp.forEach((c) => { done[c] = true; }); stack = e.stack; }
      cur = e.v;
    }
    stack.forEach((v) => { onStack[v] = true; });
    [...list.children].forEach((li, i) => li.classList.toggle("cs-cur", i === k - 1));
    // scroll the list itself (scrollIntoView would also scroll the page, and the site page around the iframe)
    const li = /** @type {HTMLElement | undefined} */ (list.children[k - 1]);
    if (li && (li.offsetTop < list.scrollTop || li.offsetTop + li.offsetHeight > list.scrollTop + list.clientHeight)) {
      list.scrollTop = li.offsetTop - list.clientHeight / 2;
    }
    if (k === 0) list.scrollTop = 0;
    miniNet(net, { title: "bow-tie example", height: 240, edges: edges.map(([s, t]) => ({ s, t })),
      nodes: names.map((nm, i) => ({ label: nm, x: POS[i][0], y: POS[i][1], r: 12,
        fill: done[i] ? PART[partOf(i)][1] : onStack[i] ? "var(--cs-accent-soft)" : "var(--cs-surface-2)",
        stroke: i === cur ? "var(--cs-ink)" : onStack[i] ? "var(--cs-accent)" : done[i] ? "var(--cs-surface)" : "var(--cs-muted)",
        strokeWidth: i === cur ? 3 : onStack[i] ? 2.5 : 1.5,
        tip: `<b>${esc(nm)}</b><br>index ${idx[i] ?? "–"}, low-link ${low[i] ?? "–"}<br>${esc(PART[partOf(i)][0])}` })) });
    state.textContent = `Step ${k} of ${tj.trace.length} · stack: ${stack.length ? stack.map(name).join(" ") : "empty"}`;
  }
  const sel = h("select", { "aria-label": "Source node" }, names.map((nm, i) => h("option", { value: String(i), selected: i === src }, nm)));
  sel.addEventListener("change", () => { src = Number(sel.value); drawBrandes(); });
  function drawBrandes() {
    const b = MC.brandesSource(adj, src);
    clear(btab);
    btab.append(table([{ label: "Node", key: "n" }, { label: "Distance", key: "d", num: true }, { label: "Shortest paths σ", key: "s", num: true },
      { label: "Dependency δ", key: "x", num: true }], b.order.map((v) => ({ n: names[v], d: String(b.dist[v]), s: String(b.sigma[v]), x: b.delta[v].toFixed(3) }))));
  }
  hbarChart(bchart, { labels: names, values: bt, format: (v) => v.toFixed(3) });
  drawTrace();
  drawBrandes();
  return spanCard("Components and shortest paths (Tarjan, Brandes)",
    M("<mtext>low</mtext><mo>(</mo><mi>v</mi><mo>)</mo><mo>=</mo><mo>min</mo><mo>(</mo><mtext>index</mtext><mo>(</mo><mi>v</mi><mo>)</mo><mo>,</mo><mspace width='0.2em'/><mtext>low</mtext><mo>(</mo><mtext>children</mtext><mo>)</mo><mo>,</mo><mspace width='0.2em'/><mtext>index</mtext><mo>(</mo><mtext>stack targets</mtext><mo>)</mo><mo>)</mo><mspace width='1.4em'/><msub><mi>δ</mi><mi>s</mi></msub><mo>(</mo><mi>v</mi><mo>)</mo><mo>=</mo><munder><mo>∑</mo><mi>w</mi></munder><mfrac><msub><mi>σ</mi><mrow><mi>s</mi><mi>v</mi></mrow></msub><msub><mi>σ</mi><mrow><mi>s</mi><mi>w</mi></mrow></msub></mfrac><mo>(</mo><mn>1</mn><mo>+</mo><msub><mi>δ</mi><mi>s</mi></msub><mo>(</mo><mi>w</mi><mo>)</mo><mo>)</mo>"),
    two(block("Tarjan's depth-first search", controls, net, legend, state), block("Every step", list)),
    h("p.cs-note", {}, "A node's low-link is the smallest index it can reach through its search subtree plus one edge back to a node still on the stack. When the low-link equals the node's own index, the stack down to that node is a strongly connected component. The bow-tie is built around the largest one: IN can reach it, OUT is reached from it. If an arrow means \"lends to\", losses travel against the arrows: a default in OUT hits the core, and through the core IN."),
    two(block("Brandes from one source", h("div.cs-row", { style: { alignItems: "center", marginBottom: "8px" } }, h("label.cs-label", {}, "Source"), sel), btab,
      h("p.cs-note", {}, "Breadth-first search counts the shortest paths σ; dependencies δ then accumulate backwards from the farthest nodes. Nodes the source cannot reach are left out.")),
    block("Betweenness: δ summed over every source, scaled by (n − 1)(n − 2)", bchart)),
    checked("fcsim.graph.algorithms.strongly_connected_components, bowtie and fcsim.graph.centrality.betweenness"));
}

// ---------------------------------------------------------------- default costs
export function rvCard(ex) {
  const { names, L } = ex;
  const e = ex.e.slice();
  let alpha = 0.9, beta = 0.9;
  const chart = h("div"), bars = h("div"), steps = h("ol.cs-steps"), tl = h("div"), note = h("p.cs-note");
  const sE = slider("Outside assets of bank D", { min: 0.2, max: 3, step: 0.1, value: e[3], format: (v) => v.toFixed(1), onInput: (v) => { e[3] = v; draw(); } });
  const sa = slider("α: outside assets recovered in default", { min: 0, max: 1, step: 0.05, value: alpha, format: (v) => v.toFixed(2), onInput: (v) => { alpha = v; draw(); } });
  const sb = slider("β: interbank claims recovered in default", { min: 0, max: 1, step: 0.05, value: beta, format: (v) => v.toFixed(2), onInput: (v) => { beta = v; draw(); } });
  const short = (nm) => nm.replace("Bank ", "");
  function draw() {
    const rv = MC.fictitiousDefault(L, e, alpha, beta), en = MC.fictitiousDefault(L, e, 1, 1);
    const path = MC.picardPath(L, e, alpha, beta);
    lineChart(chart, { x: path.map((_, k) => k), series: names.map((nm, i) => ({ name: nm, values: path.map((p) => p[i]) })),
      xFormat: (v) => `iteration ${v}`, xTicks: intTicks(0, path.length - 1), yFormat: (v) => v.toFixed(1), height: 190, markers: path.length <= 12 });
    barChart(bars, { categories: names, series: [{ name: "no default costs (Eisenberg-Noe)", values: en.p },
      { name: `with costs (α ${alpha.toFixed(2)}, β ${beta.toFixed(2)})`, values: rv.p }], yFormat: (v) => v.toFixed(1), height: 180 });
    clear(steps);
    if (!rv.steps.length) steps.append(h("li", {}, "Nobody is short: every bank pays in full."));
    for (const st of rv.steps) {
      steps.append(h("li", {}, `step ${st.step}: ${st.defaulted.map((i) => names[i]).join(", ")} in default; payments ${st.p.map((p, i) => `${short(names[i])} ${p.toFixed(2)}`).join(", ")}`));
    }
    const nd = (r) => r.wave.filter((w) => w > 0).length;
    const lost = (r) => sum(r.pbar.map((v, i) => v - r.p[i]));
    clear(tl);
    tl.append(tiles(tile("Defaults", `${nd(en)} → ${nd(rv)}`, "without → with costs"),
      tile("Payments missed", `${lost(en).toFixed(2)} → ${lost(rv).toFixed(2)}`, `of ${sum(rv.pbar).toFixed(0)} owed in total`)));
    note.textContent = "A bank in default delivers only α of its outside assets and β of what it receives. The loss is discrete: being one cent short costs a share of everything, so one shortfall can push solvent creditors under. With α = β = 1 this is Eisenberg-Noe, where defaults move losses around but destroy nothing. The fictitious default algorithm adds the banks revealed insolvent at each step and solves for the defaulters' payments exactly; Picard iteration from full payment converges to the same greatest clearing vector.";
  }
  draw();
  return spanCard("Default costs (Rogers-Veraart)",
    M(`<msub><mi>p</mi><mi>i</mi></msub><mo>=</mo><mrow><mo>{</mo><mtable><mtr><mtd><msub><mover><mi>p</mi><mo>‾</mo></mover><mi>i</mi></msub></mtd><mtd>${IF}<msub><mi>e</mi><mi>i</mi></msub><mo>+</mo><msub><mrow><mo>(</mo><msup><mi>Π</mi><mo>⊤</mo></msup><mi>p</mi><mo>)</mo></mrow><mi>i</mi></msub><mo>≥</mo><msub><mover><mi>p</mi><mo>‾</mo></mover><mi>i</mi></msub></mtd></mtr><mtr><mtd><mi>α</mi><msub><mi>e</mi><mi>i</mi></msub><mo>+</mo><mi>β</mi><msub><mrow><mo>(</mo><msup><mi>Π</mi><mo>⊤</mo></msup><mi>p</mi><mo>)</mo></mrow><mi>i</mi></msub></mtd><mtd><mspace width='0.5em'/><mtext>otherwise</mtext></mtd></mtr></mtable></mrow>`),
    two(col(sE.el, sa.el, sb.el, tl, block("Fictitious default algorithm, step by step", steps), note),
      col(block("Picard iterates with costs", chart), block("Payments with and without costs", bars))),
    checked("fcsim.models.eisenberg_noe.fictitious_default and picard_path"));
}

// ---------------------------------------------------------------- fire sales
export function gltCard(ex) {
  const { banks, assets, holdings, equity, ell } = ex;
  const a = holdings.map((r) => sum(r));
  const Mw = holdings.map((r, i) => r.map((v) => v / a[i]));
  let shock = -0.1, scale = 1;
  const g1 = h("div"), g2 = h("div"), g3 = h("div"), g4 = h("div"), sys = h("div"), pch = h("div"), ech = h("div"), tl = h("div"), note = h("p.cs-note");
  const sS = slider("MBS price shock", { min: -0.3, max: 0, step: 0.01, value: shock, format: (v) => fmt.pct(v, 0), onInput: (v) => { shock = v; draw(); } });
  const sI = slider("Price impact (× baseline)", { min: 0.5, max: 4, step: 0.25, value: scale, format: (v) => `${v.toFixed(2)}×`, onInput: (v) => { scale = v; draw(); } });
  function draw() {
    const F = [0, shock, 0], el = ell.map((v) => v * scale);
    const g = MC.glt(a, equity, Mw, F, el);
    const c = MC.leverageCascade(holdings, equity, F, el, ex.max_rounds);
    barChart(g1, { categories: banks, series: [{ name: "direct loss", values: g.direct }], yFormat: (v) => v.toFixed(1), height: 160 });
    barChart(g2, { categories: assets, series: [{ name: "sold", values: g.sales }], yFormat: (v) => v.toFixed(0), height: 160 });
    barChart(g3, { categories: assets, series: [{ name: "price change", values: g.impact }], yFormat: (v) => fmt.pct(v, 1), height: 160 });
    barChart(g4, { categories: banks, series: [{ name: "spillover loss", values: g.spill }], yFormat: (v) => v.toFixed(1), height: 160 });
    barChart(sys, { categories: banks, series: [{ name: "systemicness: spillover its own sales cause (% of all equity)", values: g.S },
      { name: "indirect vulnerability: spillover it suffers (% of own equity)", values: g.IV }], yFormat: (v) => fmt.pct(v, 0), height: 200 });
    lineChart(pch, { x: c.pathP.map((_, k) => k), series: assets.map((nm, k) => ({ name: nm, values: c.pathP.map((p) => p[k]) })),
      xFormat: (v) => `round ${v}`, xTicks: intTicks(0, c.pathP.length - 1), yFormat: (v) => v.toFixed(3), height: 200 });
    lineChart(ech, { x: c.pathE.map((_, k) => k), series: banks.map((nm, i) => ({ name: nm, values: c.pathE.map((v) => v[i]) })),
      xFormat: (v) => `round ${v}`, xTicks: intTicks(0, c.pathE.length - 1), yFormat: (v) => v.toFixed(1), height: 200 });
    const def = c.defaultRound.map((r, i) => (r >= 0 ? `${banks[i]} (round ${r})` : null)).filter(Boolean);
    clear(tl);
    tl.append(tiles(tile("Aggregate vulnerability", fmt.pct(g.AV, 1), "of all equity lost to spillovers in one round"),
      tile("Defaults over the rounds", String(def.length), def.join(", ") || "none"),
      tile("Rounds", String(c.rounds), "until sales die out")));
    note.textContent = `Each bank loses on the shocked class, then sells to bring its leverage back (debt / equity before the shock: ${banks.map((b, i) => `${b} ${g.leverage[i].toFixed(1)}`).join(", ")}), selling every class in proportion to its holdings. Sales move prices by price impact × dollars sold, and every holder marks its positions down: the spillover. Aggregate vulnerability is the spillover as a share of all equity; systemicness splits it by the seller whose sales caused it, indirect vulnerability by the bank that suffers it. The rounds repeat the step at the new prices until sales die out; a bank whose equity reaches zero sells everything.`;
  }
  draw();
  return spanCard("Fire sales through overlapping portfolios (Greenwood-Landier-Thesmar)",
    M("<mtext>AV</mtext><mo>=</mo><mo>−</mo><mfrac><mrow><msup><mn>1</mn><mo>⊤</mo></msup><mi>A</mi><mi>M</mi><mi>L</mi><msup><mi>M</mi><mo>⊤</mo></msup><mi>B</mi><mi>A</mi><mi>M</mi><mi>F</mi></mrow><mi>E</mi></mfrac><mspace width='1.4em'/><msub><mi>S</mi><mi>i</mi></msub><mo>=</mo><mo>−</mo><mfrac><mrow><mo>(</mo><msup><mn>1</mn><mo>⊤</mo></msup><mi>A</mi><mi>M</mi><mi>L</mi><msub><mi>m</mi><mi>i</mi></msub><mo>)</mo><mspace width='0.15em'/><msub><mi>b</mi><mi>i</mi></msub><msub><mi>a</mi><mi>i</mi></msub><mo>(</mo><msubsup><mi>m</mi><mi>i</mi><mo>⊤</mo></msubsup><mi>F</mi><mo>)</mo></mrow><mi>E</mi></mfrac>"),
    two(sS.el, sI.el), tl,
    h("h4", {}, "One round: shock → losses → sales → price impact → spillover ($bn)"),
    two(block("1. Direct losses by bank", g1), block("2. Sales to restore leverage, by class", g2)),
    two(block("3. Price impact of the sales", g3), block("4. Spillover losses by bank", g4)),
    two(block("Who causes it, who suffers it", sys), block("Rounds until sales stop: prices", pch)),
    two(block("Equity by bank over the rounds ($bn)", ech), col(note, checked("fcsim.models.firesales.glt and leverage_targeting_cascade"))));
}

// ---------------------------------------------------------------- cross-holdings
export function egjCard(ex) {
  const { names, C, q0 } = ex;
  let shock = 0.5, theta = 0.9, beta = 3;
  const hm = h("div"), chart = h("div"), tbl = h("div"), note = h("p.cs-note");
  const A = MC.dependencyMatrix(C);
  heatmap(hm, { rows: names, cols: names, values: A, format: (v) => fmt.pct(v, 0), left: 30, title: "dependency matrix" });
  const sS = slider("Loss on A's primitive assets", { min: 0, max: 0.9, step: 0.05, value: shock, format: (v) => fmt.pct(v, 0), onInput: (v) => { shock = v; draw(); } });
  const sT = slider("θ: fails below this share of its starting value", { min: 0.8, max: 0.99, step: 0.01, value: theta, format: (v) => fmt.pct(v, 0), onInput: (v) => { theta = v; draw(); } });
  const sB = slider("β: failure cost", { min: 0, max: 6, step: 0.25, value: beta, format: (v) => v.toFixed(2), onInput: (v) => { beta = v; draw(); } });
  const colSums = names.map((_, j) => sum(A.map((r) => r[j])));
  function draw() {
    const q = q0.slice();
    q[0] *= 1 - shock;
    const g = MC.egjCascade(C, q0, q, theta, beta);
    const pts = [g.v0, ...g.history];
    lineChart(chart, { x: pts.map((_, k) => k), series: names.map((nm, i) => ({ name: nm, values: pts.map((v) => v[i] / g.v0[i]) })),
      xFormat: (v) => (v === 0 ? "start" : v === 1 ? "after the shock" : `failure round ${v - 1}`), xTicks: pts.map((_, k) => k),
      yFormat: (v) => fmt.pct(v, 0), height: 190, markers: true });
    clear(tbl);
    tbl.append(table([{ label: "", key: "n" }, { label: "Start", key: "a", num: true }, { label: "After the shock", key: "b", num: true },
      { label: "Final", key: "c", num: true }, { label: "Fails in round", key: "r", num: true }],
    names.map((nm, i) => ({ n: nm, a: g.v0[i].toFixed(2), b: g.history[0][i].toFixed(2), c: g.v[i].toFixed(2), r: g.failureRound[i] > 0 ? String(g.failureRound[i]) : "–" }))));
    note.textContent = `Organisations own primitive assets (${q0[0]} each) and shares of each other (C[i][j] = share of j held by i). Market values are v = Âq with Â = Ĉ(I − C)⁻¹, whose columns sum to 1 (here ${colSums.map((s) => s.toFixed(3)).join(", ")}): every unit of primitive value ends with some outside shareholders. A failing organisation loses a fixed cost β that also hits everyone who holds it, so failures come in rounds: the hierarchy of failures.`;
  }
  draw();
  return spanCard("Cross-holdings and failure costs (Elliott-Golub-Jackson)",
    M("<mi>v</mi><mo>=</mo><mover><mi>C</mi><mo>^</mo></mover><msup><mrow><mo>(</mo><mi>I</mi><mo>−</mo><mi>C</mi><mo>)</mo></mrow><mrow><mo>−</mo><mn>1</mn></mrow></msup><mo>(</mo><mi>q</mi><mo>−</mo><mi>β</mi><msub><mn>1</mn><mtext>failed</mtext></msub><mo>)</mo><mo>,</mo><mspace width='0.8em'/><mtext>fail</mtext>" + IF + "<msub><mi>v</mi><mi>i</mi></msub><mo>&lt;</mo><mi>θ</mi><msub><mi>v</mi><mi>i</mi></msub><mo>(</mo><mn>0</mn><mo>)</mo>"),
    two(col(sS.el, sT.el, sB.el, block("Who ends up owning whose assets: Â[i][j]", hm)),
      col(block("Value relative to the start, round by round", chart), tbl)),
    note, checked("fcsim.models.crossholdings.egj_cascade"));
}

// ---------------------------------------------------------------- matrix logarithm (computed in Python)
export function logmCard(lg) {
  const eig = h("div"), sq = h("div"), ser = h("div"), pd = h("div");
  barChart(eig, { categories: lg.eigenvalues.map((_, i) => `λ${i + 1}`), series: [{ name: "ten-year cohort matrix", values: lg.eigenvalues },
    { name: "negative one reflected", values: lg.eigenvalues_reflected }], yFormat: (v) => v.toFixed(2), height: 200 });
  lineChart(sq, { x: lg.sqrt_norms.map((_, s) => s), series: [{ name: "‖X − I‖", values: lg.sqrt_norms },
    { name: "0.25", values: lg.sqrt_norms.map(() => 0.25), dash: true }],
  xFormat: (v) => `s = ${v}`, xTicks: intTicks(0, lg.sqrt_norms.length - 1), yFormat: (v) => v.toFixed(2), height: 200, markers: true });
  lineChart(ser, { x: lg.series_terms.map((_, k) => k + 1), series: [{ name: "log10 ‖Yᵏ‖/k", values: lg.series_terms.map((t) => Math.log10(t)) }],
    xFormat: (v) => `k = ${v}`, xTicks: intTicks(1, lg.series_terms.length), yFormat: (v) => v.toFixed(0), height: 200, markers: true });
  barChart(pd, { categories: lg.states.slice(0, -1), series: [{ name: "observed ten-year cohort", values: lg.pd10_cohort },
    { name: "annualised matrix to the 10th power", values: lg.pd10_annualised }], yFormat: (v) => fmt.pct(v, 0), height: 200 });
  const gaps = lg.pd10_cohort.map((v, i) => Math.abs(v - lg.pd10_annualised[i]));
  const gi = gaps.indexOf(Math.max(...gaps));
  const neg = sum(lg.negative_mass);
  return spanCard("Annualising a rating matrix: the matrix logarithm",
    M("<mi>G</mi><mo>=</mo><mfrac><mn>1</mn><mn>10</mn></mfrac><mspace width='0.2em'/><mtext>IRW</mtext><mo>(</mo><msup><mn>2</mn><mi>s</mi></msup><mo>log</mo><msup><mi>X</mi><mrow><mn>1</mn><mo>/</mo><msup><mn>2</mn><mi>s</mi></msup></mrow></msup><mo>)</mo><mo>,</mo><mspace width='0.8em'/><mo>log</mo><mo>(</mo><mi>I</mi><mo>+</mo><mi>Y</mi><mo>)</mo><mo>=</mo><mi>Y</mi><mo>−</mo><mfrac><msup><mi>Y</mi><mn>2</mn></msup><mn>2</mn></mfrac><mo>+</mo><mfrac><msup><mi>Y</mi><mn>3</mn></msup><mn>3</mn></mfrac><mo>−</mo><mo>…</mo><mo>,</mo><mspace width='0.8em'/><msub><mi>P</mi><mn>1</mn></msub><mo>=</mo><msup><mi>e</mi><mi>G</mi></msup>"),
    two(block("1. Eigenvalues of the ten-year matrix", eig), block("2. Square roots pull X towards I (Denman-Beavers): ‖X − I‖ after s roots", sq)),
    two(block("3. Mercator series for log(I + Y): size of term k", ser), block("4. Check: ten-year default probability", pd)),
    h("p.cs-note", {}, `S&P's ten-year cohort matrix has ${lg.n_reflected === 1 ? "one negative eigenvalue" : `${lg.n_reflected} negative eigenvalues`} (${lg.eigenvalues[0].toFixed(4)}). Its principal logarithm is then complex, so no one-year generator reproduces the matrix exactly. Reflecting the eigenvalue to |λ| keeps the real part of the logarithm. ${lg.square_roots} square roots bring X close to I, where the series converges in ${lg.series_terms.length} terms; multiplying by 2^${lg.square_roots} undoes the roots. The result still has negative off-diagonal rates (summing to ${neg.toFixed(3)} a year over all rows); setting them to zero and restoring zero row sums (Israel, Rosenthal and Wei) makes G a valid generator. The price is a gap to the observed ten-year default rates, largest for ${lg.states[gi]} (${fmt.pct(gaps[gi], 1)}). The logarithm matches scipy.linalg.logm to ${lg.scipy_gap.toExponential(1)}.`),
    h("p.cs-note", {}, "Computed by fcsim.markov.annualise_transition in Python; the card shows the stored steps (the browser has no eigensolver)."));
}

// ---------------------------------------------------------------- infectious defaults
export function infectiousCard(ex) {
  const { lam0, pattern } = ex;
  let b = 0.3, T = 5;
  const bars = h("div"), line = h("div"), note = h("p.cs-note");
  const N = 20000;
  const sB = slider("Contagion: extra default rate per firm already in default", { min: 0, max: 1.5, step: 0.05, value: b, format: (v) => v.toFixed(2), onInput: (v) => { b = v; draw(); } });
  const sT = slider("Horizon (years)", { min: 1, max: 15, step: 1, value: T, format: String, onInput: (v) => { T = v; draw(); } });
  const atLeast2 = (pmf) => sum(pmf.slice(2));
  function draw() {
    const beta = pattern.map((r) => r.map((v) => v * b));
    const exact = MC.infectiousExact(lam0, beta, T), mf = MC.infectiousMeanField(lam0, beta, T);
    const sim = MC.infectiousGillespie(lam0, beta, T, N, 20261209);
    const ci = sim.map((p) => wilson(Math.round(p * N), N));
    barChart(bars, { categories: exact.pmf.map((_, k) => `${k} default${k === 1 ? "" : "s"}`),
      series: [{ name: "exact (16-state chain)", values: exact.pmf }, { name: `simulation (${N.toLocaleString("en-US")} paths)`, values: sim, lo: ci.map((c) => c[0]), hi: ci.map((c) => c[1]) },
        { name: "mean field (independent)", values: mf.pmf }], yFormat: (v) => fmt.pct(v, 0), height: 210 });
    const ts = Array.from({ length: 15 }, (_, k) => k + 1);
    lineChart(line, { x: ts, series: [{ name: "exact", values: ts.map((t) => atLeast2(MC.infectiousExact(lam0, beta, t).pmf)) },
      { name: "mean field", values: ts.map((t) => atLeast2(MC.infectiousMeanField(lam0, beta, t, 1500).pmf)), dash: true }],
    xFormat: (v) => `${v} years`, yFormat: (v) => fmt.pct(v, 0), height: 190, yMin: 0 });
    note.textContent = `Each firm defaults at its own rate (${lam0.map((v) => fmt.pct(v, 0)).join(", ")} a year) plus ${b.toFixed(2)} for every linked firm already in default. The exact answer solves the Markov chain on all 2⁴ = 16 default sets (uniformisation); the simulation draws one default at a time (Gillespie); the mean field treats defaults as independent at their expected rates. At ${T} years: P(at least 2 defaults) is ${fmt.pct(atLeast2(exact.pmf), 1)} exactly and ${fmt.pct(atLeast2(mf.pmf), 1)} under independence. With no contagion the two agree; with contagion independence overstates it, because every firm's small default probability raises the others' rates from the start, while in the exact chain contagion waits for an actual default.`;
  }
  draw();
  return card("Infectious defaults: exact chain, simulation, mean field",
    M("<msub><mi>λ</mi><mi>i</mi></msub><mo>(</mo><mi>S</mi><mo>)</mo><mo>=</mo><msubsup><mi>λ</mi><mi>i</mi><mn>0</mn></msubsup><mo>+</mo><munder><mo>∑</mo><mrow><mi>j</mi><mo>∈</mo><mi>S</mi></mrow></munder><msub><mi>β</mi><mrow><mi>j</mi><mi>i</mi></mrow></msub><mspace width='1em'/><mfrac><mrow><mi>d</mi><mi>p</mi></mrow><mrow><mi>d</mi><mi>t</mi></mrow></mfrac><mo>=</mo><mi>p</mi><mi>G</mi>"),
    sB.el, sT.el, block("Number of defaults by the horizon", bars), block("P(at least 2 defaults) by horizon", line), note,
    checked("fcsim.models.infectious.exact and mean_field (the simulation uses the browser's own generator)"));
}

// ---------------------------------------------------------------- Merton
export function mertonCard() {
  let E = 40, sE = 0.6, D = 60;
  const r = 0.04, T = 1;
  const tl = h("div"), tbl = h("div"), conv = h("div"), curve = h("div"), note = h("p.cs-note");
  const sEq = slider("Equity value E", { min: 5, max: 120, step: 1, value: E, format: String, onInput: (v) => { E = v; draw(); } });
  const sVol = slider("Equity volatility σE", { min: 0.1, max: 1.2, step: 0.05, value: sE, format: (v) => fmt.pct(v, 0), onInput: (v) => { sE = v; draw(); } });
  const sD = slider("Debt D (due in one year)", { min: 10, max: 150, step: 5, value: D, format: String, onInput: (v) => { D = v; draw(); } });
  const resid = (V, s) => { const m = MC.mertonEquity(V, s, D, r, T); return [m.E - E, MC.normCdf(m.d1) * s * V - sE * E]; };
  function draw() {
    const f = MC.solveMerton(E, sE, D, r, T);
    const rows = f.steps.map((st) => { const [F1, F2] = resid(st.V, st.s); return { k: st.k, V: st.V, s: st.s, F1, F2 }; });
    clear(tl);
    tl.append(tiles(tile("Asset value V", f.V.toFixed(2)), tile("Asset volatility σV", fmt.pct(f.sigmaV, 1)),
      tile("Distance to default", f.dd.toFixed(2), "standard deviations"), tile("PD (one year)", fmt.pct(f.pd, f.pd < 0.001 ? 4 : 2))));
    clear(tbl);
    tbl.append(table([{ label: "Step", key: "k", num: true }, { label: "V", key: "v", num: true }, { label: "σV", key: "s", num: true },
      { label: "Pricing error", key: "a", num: true }, { label: "Volatility error", key: "b", num: true }],
    rows.map((x) => ({ k: String(x.k), v: x.V.toFixed(4), s: x.s.toFixed(5), a: x.F1.toExponential(2), b: x.F2.toExponential(2) }))));
    lineChart(conv, { x: rows.map((x) => x.k), series: [{ name: "log10 error", values: rows.map((x) => Math.log10(Math.max(Math.abs(x.F1), Math.abs(x.F2), 1e-17))) }],
      xFormat: (v) => `step ${v}`, xTicks: intTicks(0, rows.length - 1), yFormat: (v) => v.toFixed(0), height: 160, markers: true });
    const Ds = Array.from({ length: 15 }, (_, k) => 10 + 10 * k);
    lineChart(curve, { x: Ds, series: [{ name: "one-year PD", values: Ds.map((d) => MC.solveMerton(E, sE, d, r, T).pd) }],
      xFormat: (v) => `debt ${v}`, yFormat: (v) => fmt.pct(v, 1), height: 170, markers: true });
    note.textContent = `Equity is a call option on the firm's assets V with strike D. The market shows the equity's value and volatility, not V and σV, so the two Merton equations are solved for the two unknowns by Newton's method with the analytic Jacobian, starting from V = E + De^(−rT). The errors fall quadratically: each step roughly squares them (${f.iterations} steps here). The distance to default counts standard deviations of asset value between V and D at the horizon; PD = N(−DD), with the risk-free rate (${fmt.pct(r, 0)}) as the drift.`;
  }
  draw();
  return card("Merton: from equity to default probability",
    M("<mi>E</mi><mo>=</mo><mi>V</mi><mi>N</mi><mo>(</mo><msub><mi>d</mi><mn>1</mn></msub><mo>)</mo><mo>−</mo><mi>D</mi><msup><mi>e</mi><mrow><mo>−</mo><mi>r</mi><mi>T</mi></mrow></msup><mi>N</mi><mo>(</mo><msub><mi>d</mi><mn>2</mn></msub><mo>)</mo><mo>,</mo><mspace width='0.8em'/><msub><mi>σ</mi><mi>E</mi></msub><mi>E</mi><mo>=</mo><mi>N</mi><mo>(</mo><msub><mi>d</mi><mn>1</mn></msub><mo>)</mo><msub><mi>σ</mi><mi>V</mi></msub><mi>V</mi><mo>,</mo><mspace width='0.8em'/><mtext>PD</mtext><mo>=</mo><mi>N</mi><mo>(</mo><mo>−</mo><mtext>DD</mtext><mo>)</mo>"),
    sEq.el, sVol.el, sD.el, tl, block("Newton's method, step by step", tbl, conv), block("PD as debt grows (same equity)", curve), note,
    checked("fcsim.credit.models.solve_merton"));
}

// ---------------------------------------------------------------- Vasicek
const POOL_EDGES = [0, 1, 2, 3, 4, 5, 7, 10, 15, 25, 101];
const POOL_LABELS = ["0", "1", "2", "3", "4", "5-6", "7-9", "10-14", "15-24", "25+"];

/** Exact distribution of defaults among n obligors: binomial given z, averaged over z ~ N(0, 1) on a fine grid. */
function poolPmf(n, pd, rho) {
  const out = new Array(n + 1).fill(0);
  let wsum = 0;
  for (let g = 0; g <= 1600; g++) {
    const z = -8 + g * 0.01, w = MC.normPdf(z);
    wsum += w;
    const p = MC.vasicekConditional(pd, rho, z);
    if (p <= 0) { out[0] += w; continue; }
    if (p >= 1) { out[n] += w; continue; }
    let lp = n * Math.log1p(-p);
    const r = Math.log(p) - Math.log1p(-p);
    for (let k = 0; k <= n; k++) { out[k] += w * Math.exp(lp); lp += Math.log((n - k) / (k + 1)) + r; }
  }
  return out.map((v) => v / wsum);
}

export function vasicekCard(ex) {
  const { pool } = ex;
  let pd = 0.02, rho = 0.12;
  const draws = 2000;
  const cond = h("div"), dist = h("div"), tl = h("div"), note = h("p.cs-note");
  const sP = slider("Average PD", { min: 0.005, max: 0.1, step: 0.005, value: pd, format: (v) => fmt.pct(v, 1), onInput: (v) => { pd = v; draw(); } });
  const sR = slider("Asset correlation ρ", { min: 0.02, max: 0.5, step: 0.01, value: rho, format: (v) => v.toFixed(2), onInput: (v) => { rho = v; draw(); } });
  function draw() {
    const zs = Array.from({ length: 25 }, (_, k) => -3 + k * 0.25);
    lineChart(cond, { x: zs, series: [{ name: "p(z)", values: zs.map((z) => MC.vasicekConditional(pd, rho, z)) },
      { name: "average PD", values: zs.map(() => pd), dash: true }], xFormat: (v) => `z = ${v.toFixed(2)}`, yFormat: (v) => fmt.pct(v, 1), height: 190 });
    const counts = MC.vasicekPool(pool.n, draws, pool.seed, pd, rho);
    const F = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : MC.lhpCdf(x, pd, rho));
    const hits = POOL_LABELS.map((_, k) => counts.filter((c) => c >= POOL_EDGES[k] && c < POOL_EDGES[k + 1]).length);
    const ci = hits.map((c) => wilson(c, draws));
    const pmf = poolPmf(pool.n, pd, rho);
    const exact = POOL_LABELS.map((_, k) => sum(pmf.slice(POOL_EDGES[k], POOL_EDGES[k + 1])));
    const lhp = POOL_LABELS.map((_, k) => F((POOL_EDGES[k + 1] - 0.5) / pool.n) - F((POOL_EDGES[k] - 0.5) / pool.n));
    barChart(dist, { categories: POOL_LABELS, series: [
      { name: `simulated (${draws.toLocaleString("en-US")} draws)`, values: hits.map((c) => c / draws), lo: ci.map((c) => c[0]), hi: ci.map((c) => c[1]) },
      { name: `exact for ${pool.n} obligors`, values: exact }, { name: "large-pool limit (Vasicek)", values: lhp }], yFormat: (v) => fmt.pct(v, 0), height: 200 });
    const q999 = MC.lhpQuantile(0.999, pd, rho);
    clear(tl);
    tl.append(tiles(tile("99.9% default rate", fmt.pct(q999, 1), "large pool (the core of Basel IRB capital)"),
      tile("Simulated average", fmt.pct(sum(counts) / (draws * pool.n), 2), `vs PD ${fmt.pct(pd, 1)}`)));
    note.textContent = "Every obligor defaults when √ρ·Z + √(1 − ρ)·ε falls below N⁻¹(PD): Z is common to all, ε its own. Given Z the defaults are independent with probability p(z) (top chart). Averaging over Z gives the number of defaults in the pool (bottom, out of 100). The simulation should sit on the exact answer (binomial given z, averaged over z). The large-pool limit treats the default rate as continuous: it drops the binomial noise of 100 separate obligors, which matters when only a few defaults are expected. Higher ρ leaves the average unchanged but fattens the tail. The simulation uses the package's random-number generator and seed; the parity test checks its first 400 draws at PD 2%, ρ 0.12.";
  }
  draw();
  return card("Correlated defaults: the one-factor model (Vasicek)",
    M("<mi>p</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>=</mo><mi>N</mi><mrow><mo>(</mo><mfrac><mrow><msup><mi>N</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><mo>(</mo><mtext>PD</mtext><mo>)</mo><mo>−</mo><msqrt><mi>ρ</mi></msqrt><mi>z</mi></mrow><msqrt><mrow><mn>1</mn><mo>−</mo><mi>ρ</mi></mrow></msqrt></mfrac><mo>)</mo></mrow><mspace width='0.8em'/><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mi>N</mi><mrow><mo>(</mo><mfrac><mrow><msqrt><mrow><mn>1</mn><mo>−</mo><mi>ρ</mi></mrow></msqrt><msup><mi>N</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><mo>(</mo><mi>x</mi><mo>)</mo><mo>−</mo><msup><mi>N</mi><mrow><mo>−</mo><mn>1</mn></mrow></msup><mo>(</mo><mtext>PD</mtext><mo>)</mo></mrow><msqrt><mi>ρ</mi></msqrt></mfrac><mo>)</mo></mrow>"),
    sP.el, sR.el, tl, block("Conditional default rate", cond), block("Defaults in the pool", dist), note,
    checked("fcsim.credit.models (vasicek_conditional_pd, vasicek_lhp_cdf, vasicek_lhp_quantile)"),
    h("p.cs-note", {}, "The exact 100-obligor distribution is computed in the browser only."));
}

// ---------------------------------------------------------------- reconstruction
export function reconCard(ex) {
  const { names, ids, X, as_of } = ex;
  const n = names.length;
  const a = X.map((r) => sum(r)), l = names.map((_, j) => sum(X.map((r) => r[j])));
  const me = MC.maxEntropy(a, l), md = MC.minDensity(a, l);
  const links = (Mx) => Mx.flat().filter((v) => v > 1e-9).length;
  const possible = n * (n - 1);
  let nFit = Math.min(links(X), Math.round(possible / 2));
  const cos = (Mx) => { const t = X.flat(), e = Mx.flat(); return sum(t.map((v, i) => v * e[i])) / Math.sqrt(sum(t.map((v) => v * v)) * sum(e.map((v) => v * v))); };
  let show = "true", kappa = 0.5;
  const hm = h("div"), ras = h("div"), casc = h("div"), tl = h("div"), note = h("p.cs-note");
  const pick = seg([{ value: "true", label: "True (BIS)" }, { value: "me", label: "Maximum entropy" }, { value: "md", label: "Minimum density" },
    { value: "fp", label: "Fitness: link probability" }], show, (v) => { show = v; drawMatrix(); });
  const sK = slider("Capital as a share of interbank claims (κ)", { min: 0.1, max: 1.5, step: 0.05, value: kappa, format: (v) => v.toFixed(2), onInput: (v) => { kappa = v; drawCascades(); } });
  const sL = slider(`Fitness model: expected number of links L (the true network has ${links(X)} of ${possible})`,
    { min: n, max: possible, step: 1, value: nFit, format: String, onInput: (v) => { nFit = v; if (show === "fp") drawMatrix(); } });
  function drawMatrix() {
    const fp = show === "fp" ? MC.fitnessProbabilities(a, l, nFit) : null;
    heatmap(hm, { rows: names, cols: ids, values: { true: X, me: me.X, md: md.X, fp }[show], left: 112,
      format: show === "fp" ? (v) => fmt.pct(v, 0) : (v) => v.toFixed(0), title: "claims matrix" });
  }
  lineChart(ras, { x: me.errors.map((_, k) => k + 1), series: [{ name: "log10 error", values: me.errors.map((e) => Math.log10(Math.max(e, 1e-16))) }],
    xFormat: (v) => `iteration ${v}`, xTicks: intTicks(1, me.errors.length), yFormat: (v) => v.toFixed(0), height: 190, markers: true });
  function drawCascades() {
    const K = a.map((v) => kappa * v);
    const count = (Mx) => a.map((_, i) => MC.thresholdCascade(Mx, K, a.map((__, k) => k === i)).defaulted.filter(Boolean).length - 1);
    const res = { true: count(X), me: count(me.X), md: count(md.X) };
    barChart(casc, { categories: ids, series: [{ name: "true network", values: res.true }, { name: "maximum entropy", values: res.me },
      { name: "minimum density", values: res.md }], yFormat: (v) => v.toFixed(0), height: 200 });
    clear(tl);
    tl.append(tiles(tile("Links", `${links(X)} / ${links(me.X)} / ${links(md.X)}`, "true / max entropy / min density"),
      tile("Similarity to the truth", `${cos(me.X).toFixed(3)} / ${cos(md.X).toFixed(3)}`, "cosine: max entropy / min density"),
      tile("Defaults after one failure", `${sum(res.true)} / ${sum(res.me)} / ${sum(res.md)}`, "summed over the six triggers")));
  }
  drawMatrix();
  drawCascades();
  note.textContent = `Claims of each country's banks on the banks of the others, $bn (BIS consolidated banking statistics, guarantor basis, ${as_of}), for the ${n} reporting systems with the largest bank assets. The reconstructions see only each row and column total. Maximum entropy spreads them as evenly as the totals allow (RAS: rescale the rows, then the columns, until both match; the error falls geometrically); minimum density books them in as few links as possible; the fitness model gives each link a probability that grows with both sizes, scaled so the probabilities add up to L. ${links(X) === possible ? `All ${possible} possible links exist here, so at L = ${possible} every probability is 100%; a smaller L shows which links the model ranks most likely. ` : ""}Bars: how many of the other ${n - 1} systems default when one fails, with capital = κ × its interbank claims and no recovery. Study D made this comparison on all 18-24 reporting systems for 86 quarters with κ = 0.5: maximum entropy understated the mean number of defaults in all 86 quarters and minimum density overstated it in all 86.`;
  return spanCard("Reconstructing a network from its totals",
    M("<munder><mo>min</mo><mi>X</mi></munder><munder><mo>∑</mo><mrow><mi>i</mi><mi>j</mi></mrow></munder><msub><mi>X</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>log</mo><mfrac><msub><mi>X</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mrow><msub><mi>a</mi><mi>i</mi></msub><msub><mi>l</mi><mi>j</mi></msub><mo>/</mo><mi>W</mi></mrow></mfrac><mspace width='0.6em'/><mtext>s.t. row sums</mtext><mspace width='0.3em'/><mi>a</mi><mo>,</mo><mspace width='0.3em'/><mtext>column sums</mtext><mspace width='0.3em'/><mi>l</mi><mspace width='1.2em'/><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>=</mo><mfrac><mrow><mi>z</mi><msub><mi>x</mi><mi>i</mi></msub><msub><mi>y</mi><mi>j</mi></msub></mrow><mrow><mn>1</mn><mo>+</mo><mi>z</mi><msub><mi>x</mi><mi>i</mi></msub><msub><mi>y</mi><mi>j</mi></msub></mrow></mfrac>"),
    h("div.cs-row", {}, pick), two(sK.el, sL.el), tl,
    two(block("The matrix ($bn; fitness: probability of a link)", hm), block("Maximum entropy: RAS convergence (largest row-total error, $bn)", ras)),
    two(block("Other systems that default when each one fails", casc),
      col(note, checked("fcsim.reconstruct (max_entropy, min_density, fitness_probabilities) and fcsim.models.threshold"))));
}
