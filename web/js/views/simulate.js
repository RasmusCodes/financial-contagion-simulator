// @ts-check
import { barChart } from "../charts.js";
import { CHANNELS, SHOCK_TYPES, applyShocks, defaultParams, runEngine, systemSummary } from "../engine.js";
import { GraphView } from "../graph.js";
import { clear, download, fmt, h, seg, slider, table, tile, toCSV } from "../ui.js";

const TYPE_LABEL = { bank_failure: "Bank failure", corporate_bankruptcy: "Corporate bankruptcy",
  supplier_disruption: "Supplier disruption", liquidity_shock: "Liquidity shock", interest_rate_shock: "Interest-rate shock",
  commodity_shock: "Commodity shock", semiconductor_shortage: "Semiconductor shortage", credit_market_freeze: "Credit-market freeze" };
const CAUSE_LABEL = { initial: "initial shock", credit: "credit losses", operating: "lost revenue", equity: "equity stakes",
  fire_sale: "fire-sale losses", liquidity: "liquidity (could not pay)" };

export function resolveTargets(store, targets) {
  return (targets || []).map((t) => {
    if (t !== "__largest__") return t;
    let best = null, bv = -1;
    for (const k of store.payload.agents) {
      const v = store.payload.nodes[k].attrs?.total_assets || 0;
      if (v > bv && !store.inp.no_default[store.agentOfNode.get(k)]) { bv = v; best = store.payload.nodes[k].id; }
    }
    return best;
  });
}

export function runScenario(store, shocks, params) {
  const resolved = shocks.map((s) => ({ ...s, targets: resolveTargets(store, s.targets) }));
  const st = applyShocks(store.inp, store.agentMeta, resolved, params, store.assetMeta);
  const res = runEngine(store.inp, st, params, true);
  const sys = systemSummary(store.inp, res, st);
  store.sim = { res, shock: st, shocks: resolved, params, sys };
  store.emit("sim", store.sim);
  return store.sim;
}

export function simulateView(panel, store) {
  const state = { type: "bank_failure", severity: 1, bp: 200, commodity: "oil", sector: "semiconductors", targets: [], shocks: [] };
  let params = defaultParams();
  const formBox = h("div.cs-stack");
  const resultBox = h("div.cs-stack");
  const canvasWrap = h("div.cs-canvas-wrap");
  const graph = new GraphView(canvasWrap, { height: 380, labels: 10, onSelect: (i) => store.select(i) });
  let round = 0;
  let timer = null;
  panel.append(h("div.cs-grid2", {}, h("div.cs-stack", {}, resultBox), formBox));

  function buildForm() {
    clear(formBox);
    const p = store.payload;
    const presets = p.presets || [];
    const presetSel = h("select", { "aria-label": "Preset scenario" }, h("option", { value: "" }, "Choose a preset…"),
      presets.map((pr, k) => h("option", { value: String(k) }, pr.label)));
    presetSel.addEventListener("change", () => {
      const pr = presets[Number(presetSel.value)];
      if (!pr) return;
      state.shocks = pr.shocks.map((s) => ({ ...s }));
      params = { ...defaultParams(), ...p.params, ...(pr.params || {}) };
      buildForm();
      run();
    });
    const typeSel = h("select", { "aria-label": "Shock type" }, Object.keys(SHOCK_TYPES).map((t) =>
      h("option", { value: t, selected: t === state.type }, TYPE_LABEL[t])));
    typeSel.addEventListener("change", () => { state.type = typeSel.value; buildForm(); });
    const sectors = [...new Set(store.agentMeta.map((n) => n.sector).filter(Boolean))];
    const commodities = [...new Set(store.agentMeta.flatMap((n) => Object.keys(n.attrs?.commodity_exposure || {})))];
    const sel = store.selected >= 0 ? store.payload.nodes[store.selected] : null;
    const addSel = h("button.cs-btn", { type: "button", disabled: !sel || store.agentOfNode.get(store.selected) === undefined },
      sel ? `Target: ${sel.name}` : "Select a node in the network to target it");
    addSel.addEventListener("click", () => { if (sel && !state.targets.includes(sel.id)) state.targets.push(sel.id); buildForm(); });
    const tlist = h("div.cs-row", { style: { gap: "6px" } }, state.targets.map((t) => {
      const nm = store.payload.nodes.find((n) => n.id === t)?.name || t;
      return h("span.cs-badge", {}, nm, " ", h("a", { href: "#", "aria-label": `remove ${nm}`, on: { click: (ev) => {
        ev.preventDefault(); state.targets = state.targets.filter((x) => x !== t); buildForm(); } } }, "×"));
    }));
    const needsTargets = ["bank_failure", "corporate_bankruptcy", "supplier_disruption"].includes(state.type);
    const sev = slider(state.type === "commodity_shock" ? "Price change" : "Severity", {
      min: state.type === "commodity_shock" ? -1 : 0, max: 1, step: 0.05, value: state.severity,
      format: (v) => state.type === "commodity_shock" ? `${v > 0 ? "+" : ""}${(v * 100).toFixed(0)}%` : `${(v * 100).toFixed(0)}%`,
      onInput: (v) => { state.severity = v; } });
    const bp = h("input", { type: "number", value: state.bp, step: 25, "aria-label": "Basis points" });
    bp.addEventListener("input", () => { state.bp = Number(bp.value); });
    const add = h("button.cs-btn", { type: "button" }, "Add shock");
    add.addEventListener("click", () => {
      if (needsTargets && !state.targets.length) { add.textContent = "Pick a target first"; return; }
      state.shocks.push({ type: state.type, targets: [...state.targets], severity: state.severity, bp: state.bp,
        commodity: state.commodity, sector: state.sector });
      state.targets = [];
      buildForm();
    });
    const runBtn = h("button.cs-btn.cs-btn--primary", { type: "button", disabled: !state.shocks.length }, "Run scenario");
    runBtn.addEventListener("click", run);
    const shockList = h("div.cs-stack", {}, state.shocks.map((s, k) => h("div.cs-row", { style: { gap: "6px", alignItems: "center" } },
      h("span.cs-badge", {}, TYPE_LABEL[s.type]),
      h("span.cs-note", {}, describe(s)),
      h("a", { href: "#", on: { click: (ev) => { ev.preventDefault(); state.shocks.splice(k, 1); buildForm(); } } }, "remove"))));
    formBox.append(h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Scenario")),
      h("div.cs-stack", {},
        presets.length ? h("div.cs-ctl", {}, h("label", {}, "Presets for this network"), presetSel) : null,
        h("div.cs-ctl", {}, h("label", {}, "Shock type"), typeSel),
        h("p.cs-note", {}, SHOCK_TYPES[state.type]),
        needsTargets || ["liquidity_shock", "interest_rate_shock", "commodity_shock", "credit_market_freeze"].includes(state.type)
          ? h("div.cs-stack", {}, addSel, tlist, needsTargets ? null : h("p.cs-note", {}, "No target = every node.")) : null,
        state.type === "semiconductor_shortage" ? h("div.cs-ctl", {}, h("label", {}, "Sector"),
          (() => { const s2 = h("select", {}, sectors.map((x) => h("option", { value: x, selected: x === state.sector }, x)));
            s2.addEventListener("change", () => { state.sector = s2.value; }); return s2; })()) : null,
        state.type === "commodity_shock" ? h("div.cs-ctl", {}, h("label", {}, "Commodity"),
          commodities.length ? (() => { const s3 = h("select", {}, commodities.map((x) => h("option", { value: x, selected: x === state.commodity }, x)));
            s3.addEventListener("change", () => { state.commodity = s3.value; }); return s3; })()
            : h("p.cs-note", {}, "No node in this network has a commodity exposure.")) : null,
        state.type === "interest_rate_shock" ? h("div.cs-ctl", {}, h("label", {}, "Parallel move (bp)"), bp)
          : ["bank_failure", "corporate_bankruptcy"].includes(state.type) ? null : sev.el,
        h("div.cs-row", {}, add, runBtn),
        state.shocks.length ? h("div", {}, h("h4", {}, "Shocks in this scenario"), shockList) : null)));
    formBox.append(paramCard());
  }

  function describe(s) {
    const names = (s.targets || []).map((t) => t === "__largest__" ? "largest bank" : store.payload.nodes.find((n) => n.id === t)?.name || t);
    if (s.type === "interest_rate_shock") return `+${s.bp}bp${names.length ? " on " + names.join(", ") : ""}`;
    if (s.type === "commodity_shock") return `${s.commodity} ${(s.severity * 100).toFixed(0)}%`;
    if (s.type === "semiconductor_shortage") return `${s.sector || "semiconductors"} −${(s.severity * 100).toFixed(0)}% capacity`;
    const sv = ["bank_failure", "corporate_bankruptcy"].includes(s.type) ? "" : ` ${((s.severity ?? 1) * 100).toFixed(0)}%`;
    return `${names.join(", ") || "all nodes"}${sv}`;
  }

  function paramCard() {
    const p = { ...defaultParams(), ...params };
    params = p;
    const chBox = h("div.cs-row", { style: { gap: "4px 12px" } }, CHANNELS.map((c) => {
      const cb = h("input", { type: "checkbox", checked: p.channels.includes(c) });
      cb.addEventListener("change", () => { params.channels = CHANNELS.filter((x) => x === c ? cb.checked : params.channels.includes(x)); });
      return h("label", { style: { fontSize: "12.5px" } }, cb, ` ${c.replace("_", " ")}`);
    }));
    const sl = (label, key, min, max, step, f) => slider(label, { min, max, step, value: p[key], format: f, onInput: (v) => { params[key] = v; } }).el;
    const tech = seg([{ value: "linear", label: "Substitutable" }, { value: "leontief", label: "Bottleneck" }], p.technology, (v) => { params.technology = v; });
    return h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Parameters")),
      h("div.cs-stack", {}, h("div.cs-ctl", {}, h("label", {}, "Channels"), chBox),
        sl("Loss given default", "lgd", 0, 1, 0.05, (v) => fmt.pct(v, 0)),
        sl("Horizon of lost revenue (years)", "horizon_years", 0.05, 1, 0.05, (v) => v.toFixed(2)),
        sl("Disruption length (weeks)", "disruption_weeks", 1, 52, 1, (v) => String(v)),
        sl("Lost demand replaced elsewhere", "replacement", 0, 1, 0.05, (v) => fmt.pct(v, 0)),
        sl("Run trigger (equity lost)", "run_trigger", 0.05, 1, 0.05, (v) => fmt.pct(v, 0)),
        sl("Run size (share of runnable funding)", "run_rate", 0, 1, 0.05, (v) => fmt.pct(v, 0)),
        sl("Funding lost when a lender fails", "rollover_loss", 0, 1, 0.05, (v) => fmt.pct(v, 0)),
        store.inp.K ? sl("Market depth multiplier (fire sales)", "depth_scale", 0.1, 5, 0.1, (v) => `${v.toFixed(1)}×`) : null,
        h("div.cs-ctl", {}, h("label", {}, "Production technology"), tech),
        h("p.cs-note", {}, "Defaults are reset to this network's values when you pick a preset.")));
  }

  function run() {
    if (!state.shocks.length) return;
    const t0 = performance.now();
    const sim = runScenario(store, state.shocks, params);
    renderResult(sim, performance.now() - t0);
  }

  function renderResult(sim, ms) {
    clear(resultBox);
    const p = store.payload, s = sim.sys, res = sim.res;
    resultBox.append(h("div.cs-tiles", {},
      tile("Defaults", fmt.int(s.n_defaults), `${s.initial_defaults} forced at t = 0 + ${s.contagion_defaults} in the cascade`),
      tile("Equity lost", fmt.pct(s.equity_loss_pct), fmt.musd(s.equity_loss)),
      tile("Defaulted assets", fmt.pct(s.defaulted_assets_pct), fmt.musd(s.defaulted_assets)),
      tile("Liquidity shortfall", fmt.musd(s.liquidity_shortfall), s.fire_sale_volume > 0 ? `fire sales ${fmt.musd(s.fire_sale_volume)}` : "no forced sales"),
      tile("Rounds", String(s.rounds), `${ms.toFixed(0)} ms in your browser`)));
    const rr = slider("Round", { min: 0, max: res.history.length - 1, step: 1, value: res.history.length - 1,
      format: (v) => String(v), onInput: (v) => { round = v; paint(); } });
    round = res.history.length - 1;
    const play = h("button.cs-btn", { type: "button" }, "Play propagation");
    play.addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; play.textContent = "Play propagation"; return; }
      round = 0;
      play.textContent = "Stop";
      timer = setInterval(() => {
        rr.set(round); paint();
        round++;
        if (round >= res.history.length) { clearInterval(timer); timer = null; play.textContent = "Play propagation"; round = res.history.length - 1; }
      }, 700);
    });
    resultBox.append(h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Propagation"), play),
      canvasWrap, h("div", { style: { marginTop: "8px" } }, rr.el),
      h("p.cs-note", {}, "Colour = share of equity lost by that round (light → dark); red with a cross = defaulted.")));
    graph.setNetwork(p);
    paint();
    const byRound = s.defaults_by_round;
    const chartBox = h("div");
    barChart(chartBox, { categories: byRound.map((_, k) => k === 0 ? "initial" : `round ${k}`), series: [{ name: "defaults", values: byRound }],
      yFormat: (v) => String(Math.round(v)), height: 200, title: "defaults per round" });
    const chBox = h("div");
    const chans = Object.entries(s.loss_by_channel).filter(([, v]) => Math.abs(v) > 1e-9);
    barChart(chBox, { categories: chans.map(([k]) => CAUSE_LABEL[k] || k), series: [{ name: "equity lost", values: chans.map(([, v]) => v) }],
      yFormat: (v) => fmt.musd(v), height: 200, title: "losses by channel" });
    resultBox.append(h("div.cs-grid2e", {}, h("div.cs-card", {}, h("h3", {}, "Defaults per round"), chartBox),
      h("div.cs-card", {}, h("h3", {}, "Losses by channel"), chBox)));
    const rows = [];
    for (let a = 0; a < store.inp.n; a++) {
      if (!res.defaulted[a] && !(res.loss[a] > 0)) continue;
      const k = p.agents[a];
      const parents = (res.parents[a] || []).map(([j, ch, amt]) => `${p.nodes[p.agents[j]].name} (${ch}, ${fmt.musd(amt)})`).join("; ");
      rows.push({ k, name: p.nodes[k].name, round: res.default_round[a] >= 0 ? res.default_round[a] : "", cause: res.defaulted[a] ? CAUSE_LABEL[res.cause[a]] || res.cause[a] : "survived",
        loss: res.loss[a], lossPct: Number.isFinite(store.inp.equity[a]) && store.inp.equity[a] > 0 ? res.loss[a] / store.inp.equity[a] : NaN, parents });
    }
    rows.sort((x, y) => (x.round === "" ? 99 : x.round) - (y.round === "" ? 99 : y.round) || y.loss - x.loss);
    const dl = h("button.cs-btn", { type: "button" }, "Download CSV");
    dl.addEventListener("click", () => download(`scenario_${store.payload.id}.csv`, toCSV(rows, ["name", "round", "cause", "loss", "lossPct", "parents"])));
    resultBox.append(h("div.cs-card", {}, h("div.cs-card__head", {}, h("h3", {}, "Who was hit, and through whom"), dl),
      rows.length ? table([{ label: "Node", key: "name" }, { label: "Round", key: "round", num: true },
        { label: "Outcome", key: "cause" }, { label: "Equity lost", render: (r) => `${fmt.musd(r.loss)} (${fmt.pct(r.lossPct)})`, num: true },
        { label: "Largest contributors when it failed", key: "parents" }], rows.slice(0, 200), { onClick: (r) => store.select(r.k) })
        : h("p.cs-note", {}, "Nobody lost equity in this scenario.")));
  }

  function paint() {
    if (!store.sim) return;
    const res = store.sim.res, hst = res.history[round] || res.history[res.history.length - 1];
    const c = graph.col;
    graph.nodeColor = (i) => {
      const a = store.agentOfNode.get(i);
      if (a === undefined) return c.rule;
      if (hst.defaulted[a]) return c.critical;
      const e0 = store.inp.equity[a];
      if (!Number.isFinite(e0) || e0 <= 0) return c.rule;
      const loss = Math.min(1, Math.max(0, (e0 - hst.equity[a]) / e0));
      return c.seq[Math.min(4, Math.floor(loss * 5 * 0.999))];
    };
    graph.nodeMark = (i) => { const a = store.agentOfNode.get(i); return a !== undefined && hst.defaulted[a] ? "default" : null; };
    graph.draw();
  }

  const intro = () => h("div.cs-card", {}, h("h3", {}, "Build a scenario"), h("p", { style: { marginTop: "6px" } },
    "Pick a preset or combine shocks on the right, then run. Every number is computed here in your browser by a port of the Python engine; the port is checked against Python reference results for every network (web/test/parity.mjs)."));
  store.on("network", () => { state.shocks = []; state.targets = []; params = { ...defaultParams(), ...store.payload.params }; buildForm(); clear(resultBox);
    resultBox.append(intro());
  });
  store.on("select", () => buildForm());
  params = { ...defaultParams(), ...store.payload.params };
  buildForm();
  resultBox.append(intro());
  return { onShow: () => graph.resize(), run: (shocks, prm) => { state.shocks = shocks; params = { ...defaultParams(), ...store.payload.params, ...(prm || {}) }; buildForm(); run(); } };
}
