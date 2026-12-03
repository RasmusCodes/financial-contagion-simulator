// @ts-check
/**
 * Contagion simulator terminal: shell, network loading, tab routing. Mount point: an element with class
 * "cs-terminal" and data-base = URL of this app folder (the website embeds it; index.html uses "./").
 */
import { prepare } from "./engine.js";
import { clear, h } from "./ui.js";
import { overviewView } from "./views/overview.js";
import { networkView } from "./views/network.js";
import { simulateView } from "./views/simulate.js";
import { montecarloView } from "./views/montecarlo.js";
import { compareView } from "./views/compare.js";
import { mathView } from "./views/mathlab.js";
import { researchView } from "./views/research.js";
import { dataView } from "./views/data.js";

// Cache buster: the website loads app.js?v=<content hash>; data files get the same tag so an update never mixes
// new code with cached data (scripts/sync_website.py stamps the module imports the same way).
const VERSION = new URL(import.meta.url).searchParams.get("v") || "";

const TABS = [
  ["overview", "Overview", overviewView], ["network", "Network", networkView], ["simulate", "Simulate", simulateView],
  ["montecarlo", "Monte Carlo", montecarloView], ["compare", "Interventions", compareView],
  ["math", "Math lab", mathView], ["research", "Research", researchView], ["data", "Data", dataView],
];

class Store {
  constructor(base) {
    this.base = base;
    this.listeners = {};
    this.cache = new Map();
    this.payload = null;
    this.inp = null;
    this.selected = -1;
    this.sim = null;
  }
  on(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  emit(ev, data) { for (const fn of this.listeners[ev] || []) fn(data); }
  async json(path) {
    const url = new URL(path, this.base);
    if (VERSION) url.searchParams.set("v", VERSION);
    if (!this.cache.has(path)) this.cache.set(path, fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return r.json();
    }));
    return this.cache.get(path);
  }
  async loadNetwork(file) {
    const p = await this.json(`data/networks/${file}`);
    this.payload = p;
    this.inp = prepare(p.engine);
    this.agentMeta = p.agents.map((k) => p.nodes[k]);
    this.assetMeta = p.nodes.filter((n) => n.kind === "asset_class");
    this.agentOfNode = new Map(p.agents.map((k, a) => [k, a]));
    this.selected = -1;
    this.sim = null;
    this.si = null;
    this.file = file;
    this.emit("network", p);
  }
  select(i) { this.selected = i; this.emit("select", i); }
}

export async function mount(root) {
  const base = new URL(root.dataset.base || "./", document.baseURI);
  const store = new Store(base);
  clear(root);
  const shell = h("div.cs-shell");
  root.append(shell);
  let index;
  try {
    index = await store.json("data/index.json");
  } catch (e) {
    shell.append(h("p.cs-loading.cs-error", {}, `Could not load the terminal data (${e.message}).`));
    return;
  }
  const groups = {};
  for (const n of index.networks) (groups[n.group] ||= []).push(n);
  const netSel = h("select", { "aria-label": "Network" }, Object.entries(groups).map(([g, list]) =>
    h("optgroup", { label: g }, list.map((n) => h("option", { value: n.file }, `${n.title} (${n.nodes})`)))));
  const top = h("div.cs-top", {},
    h("div.cs-brand", {}, h("b", {}, "Contagion simulator"),
      h("span", {}, "Default, liquidity, fire-sale and supply-chain cascades on networks built from filings and official data")),
    h("div.cs-ctl", {}, h("label", {}, "Network"), netSel));
  const tabs = h("div.cs-tabs", { role: "tablist" });
  shell.append(top, tabs);
  const panels = {};
  const btns = {};
  for (const [id, label, view] of TABS) {
    const btn = h("button", { type: "button", role: "tab", "aria-selected": "false", id: `cs-tab-${id}` }, label);
    const panel = h("div.cs-panel", { role: "tabpanel", "aria-labelledby": `cs-tab-${id}`, hidden: true });
    btn.addEventListener("click", () => show(id));
    tabs.append(btn);
    shell.append(panel);
    panels[id] = { panel, view, ready: false };
    btns[id] = btn;
  }
  const show = (id) => {
    for (const [k, b] of Object.entries(btns)) {
      b.setAttribute("aria-selected", String(k === id));
      panels[k].panel.hidden = k !== id;
    }
    const p = panels[id];
    if (!p.ready) { p.ready = true; p.api = p.view(p.panel, store, { show }); }
    p.api?.onShow?.();
    try { history.replaceState(null, "", `#tab=${id}&net=${encodeURIComponent(store.file || "")}`); } catch { /* sandboxed */ }
  };
  netSel.addEventListener("change", () => store.loadNetwork(netSel.value));
  store.showTab = show;
  store.setNetwork = (file) => { netSel.value = file; return store.loadNetwork(file); };
  const hash = new URLSearchParams(location.hash.slice(1));
  const first = hash.get("net") && index.networks.some((n) => n.file === hash.get("net")) ? hash.get("net") : index.networks[0].file;
  netSel.value = first;
  await store.loadNetwork(first);
  show(TABS.some(([t]) => t === hash.get("tab")) ? hash.get("tab") : "overview");
}

for (const el of document.querySelectorAll(".cs-terminal")) mount(el);
