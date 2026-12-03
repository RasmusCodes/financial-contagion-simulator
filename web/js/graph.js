// @ts-check
/**
 * Canvas network view: pan (drag), zoom (wheel / pinch), hover tooltips, click to select. Node kind is encoded
 * by SHAPE (bank square, other financial diamond, company circle, fund triangle, government hexagon, asset
 * class ring) so colour stays free for one variable at a time: three categorical slots in "kind" mode, a
 * one-hue sequential ramp for equity loss in "state" mode, with defaulted nodes drawn in the critical status
 * colour AND marked with a cross (never colour alone).
 */
import { esc, fmt, makeTip } from "./ui.js";

const SHAPES = { bank: "square", nonbank_financial: "diamond", company: "circle", fund: "triangle",
  government: "hexagon", asset_class: "ring", industry: "circle" };
export const KIND_LABEL = { bank: "Bank", nonbank_financial: "Other financial", company: "Company", fund: "Fund",
  government: "Government", asset_class: "Asset class", industry: "Industry" };

export function kindGroup(kind) {
  return kind === "company" || kind === "industry" ? 0 : kind === "bank" || kind === "nonbank_financial" ? 1 : 2;
}

function cssVar(el, name) { return getComputedStyle(el).getPropertyValue(name).trim() || "#888"; }

export class GraphView {
  constructor(container, opts = {}) {
    this.container = container;
    this.opts = opts;
    this.canvas = document.createElement("canvas");
    container.append(this.canvas);
    this.tip = makeTip(container);
    this.ctx = /** @type {CanvasRenderingContext2D} */ (this.canvas.getContext("2d"));
    this.view = { k: 1, x: 0, y: 0 };
    this.selected = -1;
    this.hover = -1;
    this.nodeColor = null;
    this.nodeMark = null;
    this.edgeFilter = () => true;
    this.highlightEdges = null;
    this.readColors();
    const ro = new ResizeObserver(() => this.resize());
    ro.observe(container);
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener?.("change", () => { this.readColors(); this.draw(); });
    new MutationObserver(() => { this.readColors(); this.draw(); })
      .observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    this.bindPointer();
  }

  readColors() {
    const c = this.container;
    this.col = { s1: cssVar(c, "--s1"), s2: cssVar(c, "--s2"), s3: cssVar(c, "--s3"), ink: cssVar(c, "--cs-ink"),
      ink2: cssVar(c, "--cs-ink-2"), muted: cssVar(c, "--cs-muted"), rule: cssVar(c, "--cs-rule-strong"),
      surface: cssVar(c, "--cs-surface"), accent: cssVar(c, "--cs-accent"), critical: cssVar(c, "--st-critical"),
      seq: ["--seq1", "--seq2", "--seq3", "--seq4", "--seq5"].map((v) => cssVar(c, v)) };
  }

  setNetwork(payload) {
    this.p = payload;
    const n = payload.nodes.length;
    const sz = payload.nodes.map((nd) => {
      const a = nd.attrs || {};
      return a.total_assets || a.revenue || a.market_depth / 50 || 1;
    });
    const mx = Math.max(...sz);
    this.radius = sz.map((v) => 4 + 11 * Math.sqrt(v / mx));
    this.adj = Array.from({ length: n }, () => []);
    payload.edges.forEach((e, k) => { this.adj[e.s].push(k); this.adj[e.t].push(k); });
    const amts = payload.edges.map((e) => Math.log1p(Math.abs(e.amount || 1)));
    const amax = Math.max(1e-9, ...amts);
    this.edgeW = amts.map((a) => 0.5 + 2.2 * a / amax);
    this.selected = -1;
    this.view = { k: 1, x: 0, y: 0 };
    this.resize();
  }

  resize() {
    const r = this.container.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.w = Math.max(200, r.width);
    this.hgt = this.opts.height || Math.max(320, Math.min(620, this.w * 0.62));
    this.container.style.height = `${this.hgt}px`;
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.hgt * dpr);
    this.canvas.style.height = `${this.hgt}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  pos(i) {
    const nd = this.p.nodes[i];
    const pad = 18;
    const bx = pad + nd.x * (this.w - 2 * pad), by = pad + nd.y * (this.hgt - 2 * pad);
    return [bx * this.view.k + this.view.x, by * this.view.k + this.view.y];
  }

  draw() {
    if (!this.p) return;
    const ctx = this.ctx, c = this.col, n = this.p.nodes.length;
    ctx.clearRect(0, 0, this.w, this.hgt);
    const P = Array.from({ length: n }, (_, i) => this.pos(i));
    const sel = this.selected;
    const focus = sel >= 0 ? new Set([sel, ...this.adj[sel].flatMap((k) => [this.p.edges[k].s, this.p.edges[k].t])]) : null;
    this.p.edges.forEach((e, k) => {
      if (!this.edgeFilter(e)) return;
      const [x1, y1] = P[e.s], [x2, y2] = P[e.t];
      const hot = this.highlightEdges ? this.highlightEdges.has(k) : sel >= 0 && (e.s === sel || e.t === sel);
      ctx.globalAlpha = hot ? 0.9 : focus ? 0.07 : 0.22;
      ctx.strokeStyle = hot ? c.accent : c.muted;
      ctx.lineWidth = this.edgeW[k] * (hot ? 1.3 : 1);
      ctx.setLineDash(e.ver === "hypothetical" ? [3, 3] : e.ver === "derived" || e.ver === "filed_anonymized" ? [6, 3] : []);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      if (hot && this.view.k >= 0.8) {
        const ang = Math.atan2(y2 - y1, x2 - x1), r2 = this.radius[e.t] * Math.min(1.6, this.view.k) + 3;
        const ax = x2 - Math.cos(ang) * r2, ay = y2 - Math.sin(ang) * r2;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - 7 * Math.cos(ang - 0.4), ay - 7 * Math.sin(ang - 0.4));
        ctx.lineTo(ax - 7 * Math.cos(ang + 0.4), ay - 7 * Math.sin(ang + 0.4));
        ctx.closePath();
        ctx.fillStyle = c.accent;
        ctx.fill();
      }
    });
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    const order = [...Array(n).keys()].sort((a, b) => this.radius[a] - this.radius[b]);
    for (const i of order) {
      const [x, y] = P[i];
      const nd = this.p.nodes[i];
      const r = this.radius[i] * Math.min(1.6, Math.max(0.7, this.view.k));
      ctx.globalAlpha = focus && !focus.has(i) ? 0.25 : 1;
      const fill = this.nodeColor ? this.nodeColor(i) : [c.s1, c.s2, c.s3][kindGroup(nd.kind)];
      this.shape(SHAPES[nd.kind] || "circle", x, y, r, fill, nd.kind === "asset_class");
      const mark = this.nodeMark ? this.nodeMark(i) : null;
      if (mark === "default") {
        ctx.strokeStyle = c.surface;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x - r * 0.55, y - r * 0.55); ctx.lineTo(x + r * 0.55, y + r * 0.55);
        ctx.moveTo(x + r * 0.55, y - r * 0.55); ctx.lineTo(x - r * 0.55, y + r * 0.55);
        ctx.stroke();
      }
      if (i === sel || i === this.hover) {
        ctx.strokeStyle = c.ink;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, r + 4, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    // labels: biggest nodes, then selected / hovered, skipping overlaps
    ctx.font = "500 11px system-ui, -apple-system, 'Segoe UI', sans-serif";
    ctx.textBaseline = "middle";
    const placed = [];
    const want = [...Array(n).keys()].sort((a, b) => this.radius[b] - this.radius[a]).slice(0, this.opts.labels ?? 14);
    for (const i of [sel, this.hover, ...want]) {
      if (i < 0 || placed.some((q) => q.i === i)) continue;
      const [x, y] = P[i];
      const txt = this.p.nodes[i].name.length > 22 ? this.p.nodes[i].name.slice(0, 21) + "…" : this.p.nodes[i].name;
      const tw = ctx.measureText(txt).width;
      const lx = x + this.radius[i] + 6, ly = y;
      if (i !== sel && i !== this.hover && placed.some((q) => Math.abs(q.y - ly) < 12 && lx < q.x + q.w && q.x < lx + tw)) continue;
      placed.push({ i, x: lx, y: ly, w: tw });
      ctx.lineWidth = 3;
      ctx.strokeStyle = c.surface;
      ctx.strokeText(txt, lx, ly);
      ctx.fillStyle = c.ink2;
      ctx.fillText(txt, lx, ly);
    }
  }

  shape(kind, x, y, r, fill, hollow) {
    const ctx = this.ctx;
    ctx.beginPath();
    if (kind === "square") ctx.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
    else if (kind === "diamond") { ctx.moveTo(x, y - r * 1.15); ctx.lineTo(x + r * 1.15, y); ctx.lineTo(x, y + r * 1.15); ctx.lineTo(x - r * 1.15, y); ctx.closePath(); }
    else if (kind === "triangle") { ctx.moveTo(x, y - r * 1.15); ctx.lineTo(x + r, y + r * 0.8); ctx.lineTo(x - r, y + r * 0.8); ctx.closePath(); }
    else if (kind === "hexagon") { for (let k = 0; k < 6; k++) { const a = Math.PI / 3 * k + Math.PI / 6; const f = k ? "lineTo" : "moveTo"; ctx[f](x + r * Math.cos(a), y + r * Math.sin(a)); } ctx.closePath(); }
    else ctx.arc(x, y, r, 0, Math.PI * 2);
    if (hollow) { ctx.lineWidth = 3; ctx.strokeStyle = fill; ctx.stroke(); }
    else { ctx.fillStyle = fill; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = this.col.surface; ctx.stroke(); }
  }

  nodeAt(px, py) {
    let best = -1, bd = Infinity;
    for (let i = 0; i < this.p.nodes.length; i++) {
      const [x, y] = this.pos(i);
      const d = Math.hypot(x - px, y - py);
      const r = this.radius[i] * Math.min(1.6, Math.max(0.7, this.view.k)) + 6;
      if (d < r && d < bd) { bd = d; best = i; }
    }
    return best;
  }

  bindPointer() {
    const cv = this.canvas;
    let drag = null, moved = false;
    const pts = new Map();
    cv.addEventListener("pointerdown", (ev) => {
      cv.setPointerCapture(ev.pointerId);
      pts.set(ev.pointerId, [ev.offsetX, ev.offsetY]);
      drag = { x: ev.offsetX, y: ev.offsetY, vx: this.view.x, vy: this.view.y, k: this.view.k, d0: null };
      if (pts.size === 2) { const [a, b] = [...pts.values()]; drag.d0 = Math.hypot(a[0] - b[0], a[1] - b[1]); }
      moved = false;
      cv.classList.add("cs-dragging");
    });
    cv.addEventListener("pointermove", (ev) => {
      if (pts.has(ev.pointerId)) pts.set(ev.pointerId, [ev.offsetX, ev.offsetY]);
      if (drag) {
        if (pts.size === 2 && drag.d0) {
          const [a, b] = [...pts.values()];
          this.zoomAt((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, drag.k * Math.hypot(a[0] - b[0], a[1] - b[1]) / drag.d0, true);
          moved = true;
          return;
        }
        const dx = ev.offsetX - drag.x, dy = ev.offsetY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
        this.view.x = drag.vx + dx;
        this.view.y = drag.vy + dy;
        this.draw();
        return;
      }
      const i = this.nodeAt(ev.offsetX, ev.offsetY);
      if (i !== this.hover) { this.hover = i; this.draw(); }
      if (i >= 0) this.tip.show(this.tipHtml(i), ev.offsetX, ev.offsetY); else this.tip.hide();
    });
    const end = (ev) => {
      pts.delete(ev.pointerId);
      if (!drag) return;
      cv.classList.remove("cs-dragging");
      if (!moved) {
        const i = this.nodeAt(ev.offsetX, ev.offsetY);
        this.select(i);
        this.opts.onSelect?.(i);
      }
      drag = pts.size ? drag : null;
    };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
    cv.addEventListener("pointerleave", () => { this.hover = -1; this.tip.hide(); this.draw(); });
    cv.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      this.zoomAt(ev.offsetX, ev.offsetY, this.view.k * Math.exp(-ev.deltaY * 0.0015));
    }, { passive: false });
  }

  zoomAt(px, py, k, absolute = true) {
    const k2 = Math.min(6, Math.max(0.4, k));
    const f = k2 / this.view.k;
    this.view.x = px - (px - this.view.x) * f;
    this.view.y = py - (py - this.view.y) * f;
    this.view.k = k2;
    this.draw();
  }

  resetView() { this.view = { k: 1, x: 0, y: 0 }; this.draw(); }

  select(i) { this.selected = i; this.highlightEdges = null; this.draw(); }

  tipHtml(i) {
    const nd = this.p.nodes[i], a = nd.attrs || {};
    const rows = [];
    if (a.total_assets) rows.push(`Assets ${fmt.musd(a.total_assets)}`);
    if (a.equity) rows.push(`Equity ${fmt.musd(a.equity)}`);
    if (a.revenue) rows.push(`Revenue ${fmt.musd(a.revenue)}`);
    const extra = this.opts.tipExtra ? this.opts.tipExtra(i) : "";
    return `<b>${esc(nd.name)}</b><br><span class="m">${esc(KIND_LABEL[nd.kind] || nd.kind)}${nd.sector ? " · " + esc(nd.sector) : ""}</span>` +
      (rows.length ? `<br>${rows.join("<br>")}` : "") + (extra ? `<br>${extra}` : "");
  }
}

export function shapeLegend(kinds) {
  const ns = "http://www.w3.org/2000/svg";
  const make = (kind) => {
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", "12"); svg.setAttribute("height", "12"); svg.setAttribute("viewBox", "-6 -6 12 12");
    const shp = SHAPES[kind] || "circle";
    let el;
    if (shp === "square") { el = document.createElementNS(ns, "rect"); el.setAttribute("x", "-4.5"); el.setAttribute("y", "-4.5"); el.setAttribute("width", "9"); el.setAttribute("height", "9"); }
    else if (shp === "diamond") { el = document.createElementNS(ns, "path"); el.setAttribute("d", "M0,-5.5L5.5,0L0,5.5L-5.5,0Z"); }
    else if (shp === "triangle") { el = document.createElementNS(ns, "path"); el.setAttribute("d", "M0,-5.5L5,4L-5,4Z"); }
    else if (shp === "hexagon") { el = document.createElementNS(ns, "path"); el.setAttribute("d", "M4.8,2.8L0,5.5L-4.8,2.8L-4.8,-2.8L0,-5.5L4.8,-2.8Z"); }
    else { el = document.createElementNS(ns, "circle"); el.setAttribute("r", shp === "ring" ? "3.8" : "5"); }
    const grp = kindGroup(kind);
    const col = ["var(--s1)", "var(--s2)", "var(--s3)"][grp];
    if (shp === "ring") { el.setAttribute("style", `fill:none;stroke:${col};stroke-width:2`); } else el.setAttribute("style", `fill:${col}`);
    svg.append(el);
    return svg;
  };
  const wrap = document.createElement("div");
  wrap.className = "cs-legend";
  for (const k of kinds) {
    const span = document.createElement("span");
    span.append(make(k), document.createTextNode(KIND_LABEL[k] || k));
    wrap.append(span);
  }
  return wrap;
}
