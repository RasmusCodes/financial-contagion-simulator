// @ts-check
/** Tiny DOM and formatting helpers (no framework, no build step). */

/** h("div.cls", {attr}, children...) */
export function h(tag, attrs = {}, ...children) {
  const [name, ...cls] = tag.split(".");
  const el = document.createElement(name || "div");
  if (cls.length) el.className = cls.join(" ");
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "on") for (const [ev, fn] of Object.entries(v)) el.addEventListener(ev, fn);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "html") el.innerHTML = v;
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }

export const fmt = {
  musd(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "–";
    const a = Math.abs(v);
    if (a >= 1e6) return `$${(v / 1e6).toFixed(2)}tn`;
    if (a >= 1e3) return `$${(v / 1e3).toFixed(a >= 1e4 ? 0 : 1)}bn`;
    return `$${v.toFixed(a >= 100 ? 0 : 1)}m`;
  },
  pct(v, d = 1) { return v === null || v === undefined || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(d)}%`; },
  num(v, d = 2) { return v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d); },
  int(v) { return v === null || v === undefined || !Number.isFinite(v) ? "–" : Math.round(v).toLocaleString("en-US"); },
  ci(lo, hi, f = (x) => fmt.pct(x)) { return `${f(lo)} – ${f(hi)}`; },
};

export const VERIFICATION_LABEL = {
  filed_quantified: "Filing: named + amount", filed_named: "Filing: named", filed_anonymized: "Filing: unnamed counterparty",
  official_statistics: "Official statistics", company_release: "Company release", press_reported: "Press report",
  derived: "Derived", hypothetical: "Hypothetical",
};

export function verificationBadge(ver) {
  const cls = ["filed_quantified", "filed_named", "official_statistics"].includes(ver) ? "verified"
    : ver === "derived" || ver === "filed_anonymized" ? "derived" : ver === "hypothetical" ? "hypothetical" : "reported";
  return h(`span.cs-badge.cs-badge--${cls}`, { title: ver }, VERIFICATION_LABEL[ver] || ver);
}

export function tile(k, v, s = "") {
  return h("div.cs-tile", {}, h("div.k", {}, k), h("div.v", {}, v), s ? h("div.s", {}, s) : null);
}

export function table(cols, rows, { onClick = null, selected = null } = {}) {
  const thead = h("thead", {}, h("tr", {}, cols.map((c) => h(`th${c.num ? ".num" : ""}`, {}, c.label))));
  const tbody = h("tbody", {}, rows.map((r, k) => {
    const tr = h(`tr${onClick ? ".cs-click" : ""}${selected !== null && selected === k ? ".cs-sel" : ""}`, {},
      cols.map((c) => h(`td${c.num ? ".num" : ""}`, {}, c.render ? c.render(r) : r[c.key])));
    if (onClick) tr.addEventListener("click", () => onClick(r, k));
    return tr;
  }));
  return h("div.cs-table-wrap", {}, h("table.cs-table", {}, thead, tbody));
}

export function slider(label, { min, max, step, value, onInput, format = (v) => String(v) }) {
  const out = h("span.cs-mono", {}, format(value));
  const inp = h("input", { type: "range", min, max, step, value, "aria-label": label });
  inp.addEventListener("input", () => { out.textContent = format(Number(inp.value)); onInput?.(Number(inp.value)); });
  return { el: h("div.cs-ctl", {}, h("label", {}, label, " ", out), inp), input: inp,
    set(v) { inp.value = String(v); out.textContent = format(v); } };
}

export function select(label, options, value, onChange) {
  const sel = h("select", { "aria-label": label }, options.map((o) =>
    typeof o === "object" && o.group
      ? h("optgroup", { label: o.group }, o.options.map((x) => h("option", { value: x.value, selected: x.value === value }, x.label)))
      : h("option", { value: o.value ?? o, selected: (o.value ?? o) === value }, o.label ?? o)));
  sel.addEventListener("change", () => onChange?.(sel.value));
  return { el: h("div.cs-ctl", {}, h("label", {}, label), sel), input: sel };
}

export function seg(options, value, onChange) {
  const el = h("div.cs-seg", { role: "group" });
  const btns = options.map((o) => {
    const b = h("button", { type: "button", "aria-pressed": String(o.value === value) }, o.label);
    b.addEventListener("click", () => { for (const x of btns) x.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-pressed", "true"); onChange(o.value); });
    el.append(b);
    return b;
  });
  return el;
}

/** Positioned tooltip inside a relative container. */
export function makeTip(container) {
  const tip = h("div.cs-tip", { role: "tooltip" });
  tip.style.display = "none";
  container.append(tip);
  return {
    show(html, x, y) {
      tip.innerHTML = html;
      tip.style.display = "block";
      const cw = container.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
      let left = x + 14, top = y + 12;
      if (left + tw > cw - 4) left = Math.max(4, x - tw - 14);
      if (top + th > container.clientHeight - 4) top = Math.max(4, y - th - 12);
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    },
    hide() { tip.style.display = "none"; },
  };
}

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

export function download(name, text, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 1000);
}

export function toCSV(rows, cols) {
  const q = (v) => { const s = v === null || v === undefined ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return [cols.join(","), ...rows.map((r) => cols.map((c) => q(r[c])).join(","))].join("\n");
}
