// @ts-check
import { h } from "../ui.js";

/** MathML helper: the formulas render natively in current browsers (no library). */
export const M = (s) => h("div.cs-formula", { html: `<math display="block">${s}</math>` });

/** A Math lab card; `span` makes it take the full row (for cards with side-by-side charts). */
export function card(title, ...kids) {
  return h("div.cs-card", {}, h("h3", { style: { marginBottom: "8px" } }, title), h("div.cs-stack", {}, ...kids));
}
export function spanCard(title, ...kids) {
  const c = card(title, ...kids);
  c.classList.add("cs-span");
  return c;
}

/** Footnote naming the Python function a card reproduces. */
export const checked = (fn) => h("p.cs-note", {}, `Same numbers as ${fn} in the Python package on these inputs (checked by web/test/parity.mjs).`);
