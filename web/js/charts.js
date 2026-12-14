// @ts-check
/**
 * Small SVG chart kit: vertical bars (grouped, optional CI whiskers), horizontal ranking bars, multi-series
 * lines with a crosshair tooltip, and histograms. Thin marks, rounded data ends anchored to the baseline,
 * recessive grid, legend for >= 2 series plus direct labels on lines (<= 4 series), every mark hoverable.
 */
import { clear, esc, h, makeTip } from "./ui.js";

const NS = "http://www.w3.org/2000/svg";
const SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)", "var(--s7)", "var(--s8)"];
export const seriesColor = (k) => SERIES[k % SERIES.length];

function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) el.setAttribute(k, String(v));
  for (const c of kids) if (c) el.append(c);
  return el;
}

function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) { hi = lo + 1; }
  const span = hi - lo;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => span / x <= n + 0.5) || mag * 10;
  const t0 = Math.floor(lo / step) * step;
  const out = [];
  for (let v = t0; v <= hi + step * 0.5; v += step) out.push(+v.toFixed(12));
  return out;
}

/** Legend from the series themselves, so an explicit series colour is shown, not the colour of its position. */
function legend(series) {
  return h("div.cs-legend", {}, series.map((sr, k) => h("span", {}, h("i", { style: { background: sr.color || seriesColor(k) } }), sr.name)));
}

/** Rounded-top bar path anchored at the baseline (radius r at the data end only). */
function barPath(x, w, y0, y1, r = 4) {
  const up = y1 < y0;
  const top = Math.min(y0, y1), bot = Math.max(y0, y1);
  const rr = Math.min(r, w / 2, (bot - top));
  if (bot - top < 0.5) return `M${x},${y0}h${w}`;
  if (up) return `M${x},${bot}V${top + rr}Q${x},${top} ${x + rr},${top}H${x + w - rr}Q${x + w},${top} ${x + w},${top + rr}V${bot}Z`;
  return `M${x},${top}V${bot - rr}Q${x},${bot} ${x + rr},${bot}H${x + w - rr}Q${x + w},${bot} ${x + w},${bot - rr}V${top}Z`;
}

/**
 * Grouped vertical bars. opts: {categories, series:[{name, values, lo?, hi?}], yFormat, height, yLabel, zeroLine}
 */
export function barChart(container, opts) {
  clear(container);
  const W = 640, H = opts.height || 260, m = { l: 52, r: 12, t: 12, b: opts.rotate ? 64 : 34 };
  const cats = opts.categories, ser = opts.series;
  const all = ser.flatMap((x) => [...x.values, ...(x.lo || []), ...(x.hi || [])]).filter(Number.isFinite);
  const lo = Math.min(0, ...all), hi = Math.max(0, ...all);
  const ticks = niceTicks(lo, hi);
  const y0v = ticks[0], y1v = ticks[ticks.length - 1];
  const Y = (v) => m.t + (H - m.t - m.b) * (1 - (v - y0v) / (y1v - y0v || 1));
  const band = (W - m.l - m.r) / cats.length;
  const gw = Math.min(band * 0.72, 30 * ser.length + 8);
  const bw = Math.max(3, (gw - 2 * (ser.length - 1)) / ser.length);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "bar chart" });
  const g = s("g", { class: "grid" });
  for (const t of ticks) g.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
  svg.append(g);
  for (const t of ticks) svg.append(s("text", { x: m.l - 6, y: Y(t) + 3.5, "text-anchor": "end" }, document.createTextNode((opts.yFormat || String)(t))));
  svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: "var(--cs-axis)", "stroke-width": 1 }));
  const wrap = h("div.cs-chart");
  const tip = makeTip(wrap);
  cats.forEach((c, i) => {
    const gx = m.l + band * i + (band - gw) / 2;
    ser.forEach((sr, k) => {
      const v = sr.values[i];
      if (!Number.isFinite(v)) return;
      const x = gx + k * (bw + 2);
      svg.append(s("path", { d: barPath(x, bw, Y(0), Y(v)), style: `fill:${sr.color || seriesColor(k)}` }));
      if (sr.lo && Number.isFinite(sr.lo[i])) {
        const cx = x + bw / 2;
        svg.append(s("line", { x1: cx, x2: cx, y1: Y(sr.lo[i]), y2: Y(sr.hi[i]), stroke: "var(--cs-ink-2)", "stroke-width": 1.5 }));
        for (const yy of [sr.lo[i], sr.hi[i]]) svg.append(s("line", { x1: cx - 4, x2: cx + 4, y1: Y(yy), y2: Y(yy), stroke: "var(--cs-ink-2)", "stroke-width": 1.5 }));
      }
      const hit = s("rect", { class: "hit", x: x - 1, y: m.t, width: bw + 2, height: H - m.t - m.b });
      hit.addEventListener("mousemove", (ev) => {
        const r = wrap.getBoundingClientRect();
        const ci = sr.lo && Number.isFinite(sr.lo[i]) ? `<br><span class="m">95% CI ${esc((opts.yFormat || String)(sr.lo[i]))} – ${esc((opts.yFormat || String)(sr.hi[i]))}</span>` : "";
        tip.show(`<b>${esc(c)}</b><br>${ser.length > 1 ? esc(sr.name) + ": " : ""}${esc((opts.yFormat || String)(v))}${ci}`,
          ev.clientX - r.left, ev.clientY - r.top);
      });
      hit.addEventListener("mouseleave", () => tip.hide());
      svg.append(hit);
    });
    const lx = m.l + band * i + band / 2;
    const lbl = s("text", { x: lx, y: H - m.b + 15, "text-anchor": opts.rotate ? "end" : "middle", class: "lbl",
      transform: opts.rotate ? `rotate(-35 ${lx} ${H - m.b + 15})` : undefined }, document.createTextNode(c));
    svg.append(lbl);
  });
  if (opts.yLabel) svg.append(s("text", { x: 4, y: 10 }, document.createTextNode(opts.yLabel)));
  wrap.append(svg);
  container.append(wrap);
  if (ser.length > 1) container.append(legend(ser));
}

/** Horizontal ranking bars. opts: {labels, values, format, color, lo?, hi?, max?} */
export function hbarChart(container, opts) {
  clear(container);
  const n = opts.labels.length;
  const W = 640, rowH = 22, m = { l: 190, r: 70, t: 6, b: 6 }, H = m.t + m.b + rowH * n;
  const vmax = opts.max ?? Math.max(1e-12, ...opts.values.filter(Number.isFinite), ...(opts.hi || []).filter(Number.isFinite));
  const X = (v) => m.l + (W - m.l - m.r) * Math.max(0, v) / vmax;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "ranking" });
  const wrap = h("div.cs-chart");
  const tip = makeTip(wrap);
  opts.labels.forEach((lb, i) => {
    const y = m.t + i * rowH;
    const v = opts.values[i];
    svg.append(s("text", { x: m.l - 8, y: y + 15, "text-anchor": "end", class: "lbl" },
      document.createTextNode(lb.length > 30 ? lb.slice(0, 29) + "…" : lb)));
    if (Number.isFinite(v) && v > 0) {
      const w = X(v) - m.l;
      const r = Math.min(4, w / 2);
      svg.append(s("path", { d: `M${m.l},${y + 4}H${m.l + w - r}Q${m.l + w},${y + 4} ${m.l + w},${y + 4 + r}V${y + rowH - 4 - r}Q${m.l + w},${y + rowH - 4} ${m.l + w - r},${y + rowH - 4}H${m.l}Z`,
        style: `fill:${(opts.colors && opts.colors[i]) || opts.color || "var(--s1)"}` }));
    }
    if (opts.lo && Number.isFinite(opts.lo[i])) {
      svg.append(s("line", { x1: X(opts.lo[i]), x2: X(opts.hi[i]), y1: y + rowH / 2, y2: y + rowH / 2, stroke: "var(--cs-ink-2)", "stroke-width": 1.5 }));
    }
    svg.append(s("text", { x: (Number.isFinite(v) ? X(Math.max(v, 0)) : m.l) + 6, y: y + 15 }, document.createTextNode((opts.format || String)(v))));
    const hit = s("rect", { class: "hit", x: 0, y, width: W, height: rowH });
    hit.addEventListener("mousemove", (ev) => {
      const r = wrap.getBoundingClientRect();
      tip.show(`<b>${esc(lb)}</b><br>${esc((opts.format || String)(v))}${opts.extra ? "<br><span class=m>" + esc(opts.extra[i]) + "</span>" : ""}`,
        ev.clientX - r.left, ev.clientY - r.top);
    });
    hit.addEventListener("mouseleave", () => tip.hide());
    if (opts.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", () => opts.onClick(i)); }
    svg.append(hit);
  });
  wrap.append(svg);
  container.append(wrap);
}

/**
 * Vertical de-overlap for end-of-line labels: keeps the order of the labels, moves them the least needed so that
 * neighbours are at least `gap` apart, and keeps them inside [top, bottom].
 */
export function spreadLabels(labels, gap, top, bottom) {
  // Clusters of labels that would overlap are merged and centred on the mean of their wanted positions.
  const sorted = labels.map((l) => ({ ...l, want: l.y })).sort((a, b) => a.want - b.want);
  const place = (c) => {
    const k = c.items.length;
    const mean = c.items.reduce((a, l) => a + l.want, 0) / k;
    c.start = Math.max(top, Math.min(mean - ((k - 1) * gap) / 2, bottom - (k - 1) * gap));
    c.end = c.start + (k - 1) * gap;
  };
  const cl = sorted.map((l) => ({ items: [l] }));
  cl.forEach(place);
  for (let merged = true; merged && cl.length > 1;) {
    merged = false;
    for (let i = 1; i < cl.length; i++) {
      if (cl[i].start < cl[i - 1].end + gap - 1e-9) {
        cl[i - 1].items.push(...cl[i].items);
        place(cl[i - 1]);
        cl.splice(i, 1);
        merged = true;
        break;
      }
    }
  }
  return cl.flatMap((c) => c.items.map((l, j) => ({ ...l, y: c.start + j * gap })));
}

/**
 * Lines. opts: {x:number[], series:[{name, values, band?:[lo[],hi[]], dash?}], xFormat, yFormat, height,
 * yMin?, yMax?, xLabel?, yLabel?, markers?: bool}
 */
export function lineChart(container, opts) {
  clear(container);
  const W = 640, H = opts.height || 260, m = { l: 52, r: opts.series.length <= 4 ? 96 : 14, t: 12, b: 34 };
  const xs = opts.x;
  const vals = opts.series.flatMap((sr) => [...sr.values, ...(sr.band ? [...sr.band[0], ...sr.band[1]] : [])]).filter(Number.isFinite);
  const ticks = niceTicks(opts.yMin ?? Math.min(...vals), opts.yMax ?? Math.max(...vals));
  const y0v = ticks[0], y1v = ticks[ticks.length - 1];
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const X = (v) => m.l + (W - m.l - m.r) * ((v - xmin) / (xmax - xmin || 1));
  const Y = (v) => m.t + (H - m.t - m.b) * (1 - (v - y0v) / (y1v - y0v || 1));
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "line chart" });
  const g = s("g", { class: "grid" });
  for (const t of ticks) g.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
  svg.append(g);
  for (const t of ticks) svg.append(s("text", { x: m.l - 6, y: Y(t) + 3.5, "text-anchor": "end" }, document.createTextNode((opts.yFormat || String)(t))));
  const xt = opts.xTicks || niceTicks(xmin, xmax, 6).filter((t) => t >= xmin && t <= xmax);
  for (const t of xt) svg.append(s("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, document.createTextNode((opts.xFormat || String)(t))));
  svg.append(s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "var(--cs-axis)" }));
  const endLabels = [];
  opts.series.forEach((sr, k) => {
    const col = sr.color || seriesColor(k);
    if (sr.band) {
      const [lo, hi] = sr.band;
      let d = "";
      xs.forEach((x, i) => { d += `${i ? "L" : "M"}${X(x)},${Y(hi[i])}`; });
      for (let i = xs.length - 1; i >= 0; i--) d += `L${X(xs[i])},${Y(lo[i])}`;
      svg.append(s("path", { d: d + "Z", style: `fill:${col};opacity:.14` }));
    }
    let d = "", pen = false;
    xs.forEach((x, i) => {
      const v = sr.values[i];
      if (!Number.isFinite(v)) { pen = false; return; }
      d += `${pen ? "L" : "M"}${X(x)},${Y(v)}`;
      pen = true;
    });
    svg.append(s("path", { d, fill: "none", style: `stroke:${col}`, "stroke-width": 2, "stroke-linejoin": "round",
      "stroke-dasharray": sr.dash ? "5 4" : undefined }));
    if (opts.markers) xs.forEach((x, i) => { if (Number.isFinite(sr.values[i])) svg.append(s("circle", { cx: X(x), cy: Y(sr.values[i]), r: 4, style: `fill:${col}`, stroke: "var(--cs-surface)", "stroke-width": 2 })); });
    if (opts.series.length <= 4) {
      let last = -1;
      for (let i = xs.length - 1; i >= 0; i--) if (Number.isFinite(sr.values[i])) { last = i; break; }
      if (last >= 0) endLabels.push({ name: sr.name, x: X(xs[last]) + 6, y: Y(sr.values[last]) + 4 });
    }
  });
  // Direct labels at the line ends, pushed apart so that close series do not print on top of each other.
  for (const lb of spreadLabels(endLabels, 12, m.t + 8, H - m.b)) {
    svg.append(s("text", { x: lb.x, y: lb.y, class: "lbl" }, document.createTextNode(lb.name)));
  }
  if (opts.yLabel) svg.append(s("text", { x: 4, y: 10 }, document.createTextNode(opts.yLabel)));
  const wrap = h("div.cs-chart");
  const tip = makeTip(wrap);
  const cross = s("line", { y1: m.t, y2: H - m.b, stroke: "var(--cs-axis)", "stroke-width": 1, visibility: "hidden" });
  svg.append(cross);
  const hit = s("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b });
  hit.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) * (W / r.width);
    let best = 0;
    for (let i = 1; i < xs.length; i++) if (Math.abs(X(xs[i]) - px) < Math.abs(X(xs[best]) - px)) best = i;
    cross.setAttribute("x1", String(X(xs[best])));
    cross.setAttribute("x2", String(X(xs[best])));
    cross.setAttribute("visibility", "visible");
    const rows = opts.series.map((sr, k) => `<span style="color:${sr.color || seriesColor(k)}">■</span> ${esc(sr.name)}: ${esc((opts.yFormat || String)(sr.values[best]))}`).join("<br>");
    const wr = wrap.getBoundingClientRect();
    tip.show(`<b>${esc((opts.xFormat || String)(xs[best]))}</b><br>${rows}`, ev.clientX - wr.left, ev.clientY - wr.top);
  });
  hit.addEventListener("mouseleave", () => { tip.hide(); cross.setAttribute("visibility", "hidden"); });
  svg.append(hit);
  wrap.append(svg);
  container.append(wrap);
  if (opts.series.length > 1) container.append(legend(opts.series));
}

/** Histogram of values in [lo, hi] with optional vertical markers [{x, label}]. */
export function histogram(container, opts) {
  const vals = Array.from(opts.values).filter(Number.isFinite);
  const lo = opts.lo ?? Math.min(...vals), hi = opts.hi ?? Math.max(...vals, lo + 1e-9);
  const nb = opts.bins || 30;
  const w = (hi - lo) / nb || 1;
  const counts = new Array(nb).fill(0);
  for (const v of vals) counts[Math.min(nb - 1, Math.max(0, Math.floor((v - lo) / w)))]++;
  const share = counts.map((c) => c / Math.max(vals.length, 1));
  clear(container);
  const W = 640, H = opts.height || 220, m = { l: 52, r: 12, t: 12, b: 34 };
  const ticks = niceTicks(0, Math.max(...share, 1e-9));
  const Y = (v) => m.t + (H - m.t - m.b) * (1 - v / ticks[ticks.length - 1]);
  const X = (v) => m.l + (W - m.l - m.r) * (v - lo) / (hi - lo || 1);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "histogram" });
  const g = s("g", { class: "grid" });
  for (const t of ticks) g.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
  svg.append(g);
  for (const t of ticks) svg.append(s("text", { x: m.l - 6, y: Y(t) + 3.5, "text-anchor": "end" }, document.createTextNode(`${(t * 100).toFixed(0)}%`)));
  const wrap = h("div.cs-chart");
  const tip = makeTip(wrap);
  share.forEach((v, i) => {
    const x = X(lo + i * w) + 1, bw = Math.max(1, X(lo + (i + 1) * w) - X(lo + i * w) - 2);
    if (v > 0) svg.append(s("path", { d: barPath(x, bw, Y(0), Y(v), 3), style: `fill:${opts.color || "var(--s1)"}` }));
    const hit = s("rect", { class: "hit", x, y: m.t, width: bw + 2, height: H - m.t - m.b });
    hit.addEventListener("mousemove", (ev) => {
      const r = wrap.getBoundingClientRect();
      tip.show(`<b>${esc((opts.format || String)(lo + i * w))} – ${esc((opts.format || String)(lo + (i + 1) * w))}</b><br>${(v * 100).toFixed(1)}% of paths (${counts[i]})`,
        ev.clientX - r.left, ev.clientY - r.top);
    });
    hit.addEventListener("mouseleave", () => tip.hide());
    svg.append(hit);
  });
  for (const t of niceTicks(lo, hi, 6).filter((t) => t >= lo && t <= hi))
    svg.append(s("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, document.createTextNode((opts.format || String)(t))));
  for (const mk of opts.markers || []) {
    svg.append(s("line", { x1: X(mk.x), x2: X(mk.x), y1: m.t, y2: H - m.b, stroke: "var(--cs-ink-2)", "stroke-dasharray": "4 3" }));
    svg.append(s("text", { x: X(mk.x) + 4, y: m.t + 10, class: "lbl" }, document.createTextNode(mk.label)));
  }
  svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: "var(--cs-axis)" }));
  wrap.append(svg);
  container.append(wrap);
}

let netUid = 0;

/**
 * Small network diagram for the Math lab. opts: {nodes:[{label, x, y, r?, fill?, stroke?, strokeWidth?, tip?}],
 * edges:[{s, t, w?, color?, dash?}], height?, title?}. x, y in [0, 1]; edge width grows with w; a pair of opposite
 * edges curves apart. `tip` is HTML the caller has escaped.
 */
export function miniNet(container, opts) {
  clear(container);
  const W = 640, H = opts.height || 260, pad = 30;
  const X = (v) => pad + v * (W - 2 * pad), Y = (v) => pad + v * (H - 2 * pad - 14);
  const id = `cs-arrow-${++netUid}`;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "network diagram" });
  // fixed-size arrowheads (the default marker units would scale them with the stroke width)
  svg.append(s("defs", {}, s("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 9, markerHeight: 9,
    markerUnits: "userSpaceOnUse", orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", style: "fill:var(--cs-muted)" }))));
  const weighted = opts.edges.some((e) => e.w !== undefined);
  const wmax = Math.max(1e-12, ...opts.edges.map((e) => e.w ?? 1));
  const pairs = new Set(opts.edges.map((e) => `${e.s}>${e.t}`));
  for (const e of opts.edges) {
    const a = opts.nodes[e.s], b = opts.nodes[e.t];
    const x1 = X(a.x), y1 = Y(a.y), x2 = X(b.x), y2 = Y(b.y);
    const L = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / L, uy = (y2 - y1) / L;
    const ra = (a.r ?? 12) + 2, rb = (b.r ?? 12) + 5;
    const sx = x1 + ux * ra, sy = y1 + uy * ra, tx = x2 - ux * rb, ty = y2 - uy * rb;
    const bend = pairs.has(`${e.t}>${e.s}`) ? 16 : 0;
    const mx = (sx + tx) / 2 - uy * bend, my = (sy + ty) / 2 + ux * bend;
    svg.append(s("path", { d: bend ? `M${sx},${sy} Q${mx},${my} ${tx},${ty}` : `M${sx},${sy} L${tx},${ty}`, fill: "none",
      style: `stroke:${e.color || "var(--cs-axis)"}`, "stroke-width": weighted ? 1 + 3 * ((e.w ?? 1) / wmax) : 1.5,
      "stroke-dasharray": e.dash ? "4 3" : undefined, "marker-end": `url(#${id})` }));
  }
  const wrap = h("div.cs-chart");
  const tip = makeTip(wrap);
  for (const nd of opts.nodes) {
    const r = nd.r ?? 12;
    const g = s("g", {},
      s("circle", { cx: X(nd.x), cy: Y(nd.y), r, style: `fill:${nd.fill || "var(--s1)"};stroke:${nd.stroke || "var(--cs-surface)"}`,
        "stroke-width": nd.strokeWidth ?? 2 }),
      s("text", { x: X(nd.x), y: Y(nd.y) + r + 13, "text-anchor": "middle", class: "lbl" }, document.createTextNode(nd.label)));
    if (nd.tip) {
      g.addEventListener("mousemove", (ev) => { const rr = wrap.getBoundingClientRect(); tip.show(nd.tip, ev.clientX - rr.left, ev.clientY - rr.top); });
      g.addEventListener("mouseleave", () => tip.hide());
    }
    svg.append(g);
  }
  wrap.append(svg);
  container.append(wrap);
}

/**
 * Matrix as a heatmap in five sequential steps of one hue (light to dark; zero cells left blank), with the value
 * printed in each cell when there is room. opts: {rows, cols, values, format?, left?, title?, labels?}
 */
export function heatmap(container, opts) {
  clear(container);
  const f = opts.format || String;
  const n = opts.rows.length, m = opts.cols.length;
  const vmax = Math.max(1e-12, ...opts.values.flat().filter((v) => Number.isFinite(v) && v > 0));
  const cuts = [0.05, 0.15, 0.35, 0.6, 1.0].map((c) => c * vmax);
  const step = (v) => (v > 0 ? cuts.findIndex((c) => v <= c * (1 + 1e-12)) : -1);
  const left = opts.left ?? 110, top = 24, W = 640;
  const cw = (W - left - 6) / m, ch = Math.min(34, Math.max(22, cw * 0.55));
  const H = top + n * ch + 6;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "heatmap" });
  opts.cols.forEach((c, j) => svg.append(s("text", { x: left + (j + 0.5) * cw, y: top - 8, "text-anchor": "middle" }, document.createTextNode(c))));
  opts.rows.forEach((r, i) => svg.append(s("text", { x: left - 8, y: top + (i + 0.5) * ch + 4, "text-anchor": "end", class: "lbl" }, document.createTextNode(r))));
  const wrap = h("div.cs-chart");
  const tip = makeTip(wrap);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      const v = opts.values[i][j], k = step(v);
      const x = left + j * cw + 1, y = top + i * ch + 1, w = cw - 2, hh = ch - 2;
      svg.append(s("rect", { x, y, width: w, height: hh, rx: 3, style: `fill:${k < 0 ? "var(--cs-surface-2)" : `var(--seq${k + 1})`}` }));
      if (k >= 0 && opts.labels !== false && cw >= 40) {
        svg.append(s("text", { x: x + w / 2, y: y + hh / 2 + 4, "text-anchor": "middle", style: `fill:var(--seqt${k + 1});font-size:11px` },
          document.createTextNode(f(v))));
      }
      const hit = s("rect", { class: "hit", x, y, width: w, height: hh });
      hit.addEventListener("mousemove", (ev) => {
        const rr = wrap.getBoundingClientRect();
        tip.show(`<b>${esc(opts.rows[i])} → ${esc(opts.cols[j])}</b><br>${esc(f(v))}`, ev.clientX - rr.left, ev.clientY - rr.top);
      });
      hit.addEventListener("mouseleave", () => tip.hide());
      svg.append(hit);
    }
  }
  wrap.append(svg);
  container.append(wrap);
  container.append(h("div.cs-legend", {}, ...cuts.map((c, k) => h("span", {}, h("i", { style: { background: `var(--seq${k + 1})` } }),
    `${k === 0 ? "up to" : "≤"} ${f(c)}`)), h("span", {}, h("i", { style: { background: "var(--cs-surface-2)" } }), "none")));
}
