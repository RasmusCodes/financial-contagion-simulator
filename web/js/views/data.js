// @ts-check
import { VERIFICATION_LABEL, clear, fmt, h, table, verificationBadge } from "../ui.js";

const REPO = "https://github.com/RasmusCodes/financial-contagion-simulator";
const VER_TEXT = {
  filed_quantified: "Counterparty named and amount or share stated in a regulatory filing.",
  filed_named: "Counterparty named in a filing; amount not stated.",
  filed_anonymized: "Amount stated for an unnamed counterparty; the node stays unnamed.",
  official_statistics: "From an official dataset (FDIC Call Reports, BIS statistics).",
  company_release: "Company press release that is not an SEC filing.",
  press_reported: "Press report, not confirmed in a filing.",
  derived: "Computed here (e.g. a reconstructed interbank matrix, a facility split across named banks).",
  hypothetical: "Assumed for a scenario; not a claim about the world.",
};

export function dataView(panel, store) {
  const box = h("div.cs-stack");
  panel.append(box);
  Promise.all([store.json("data/manifest.json"), store.json("data/index.json")]).then(([man, idx]) => {
    clear(box);
    box.append(h("div.cs-card", {}, h("h3", {}, "Evidence levels"),
      h("p.cs-note", { style: { margin: "4px 0 8px" } }, "Every relationship carries one of these labels; verified and hypothetical links are never mixed silently, and the Network tab can hide everything that is not verified."),
      table([{ label: "Label", render: (r) => verificationBadge(r.k) }, { label: "Meaning", key: "t" }],
        Object.keys(VERIFICATION_LABEL).map((k) => ({ k, t: VER_TEXT[k] })))));
    box.append(h("div.cs-card", {}, h("h3", {}, "Networks in this terminal"),
      table([{ label: "Network", key: "title" }, { label: "Group", key: "group" }, { label: "Basis", key: "basis" },
        { label: "Nodes", key: "nodes", num: true }, { label: "Relationships", key: "edges", num: true },
        { label: "Download", render: (r) => h("a", { href: new URL(`data/networks/${r.file}`, store.base).href, download: r.file }, "JSON") }], idx.networks)));
    const rows = Object.entries(man.datasets).map(([k, v]) => ({ id: k, ...v }));
    box.append(h("div.cs-card", {}, h("h3", {}, "Datasets and provenance"),
      h("p.cs-note", { style: { margin: "4px 0 8px" } }, "From data/manifest.json: where each file came from, when, its size and SHA-256. Licensed data (WRDS) is listed but never published; results built on it are aggregates only."),
      table([{ label: "Dataset", key: "id" }, { label: "Source", key: "source" }, { label: "Retrieved (UTC)", render: (r) => (r.retrieved_at_utc || "").replace("T", " ").replace("Z", "") },
        { label: "SHA-256", render: (r) => h("span.cs-mono", { title: r.sha256 }, (r.sha256 || "").slice(0, 12)) },
        { label: "Size", render: (r) => (r.bytes ? `${(r.bytes / 1024).toFixed(0)} kB` : ""), num: true },
        { label: "Published", render: (r) => (r.redistributable ? "yes" : "no (licensed)") }], rows)));
    box.append(h("div.cs-card", {}, h("h3", {}, "Results and code"),
      h("ul", { style: { margin: "6px 0 0 18px", padding: 0, fontSize: "13.5px" } },
        h("li", {}, h("a", { href: `${REPO}`, target: "_blank", rel: "noopener" }, "Repository"), " - code, tests, docs, pre-registration."),
        h("li", {}, h("a", { href: `${REPO}/tree/main/results`, target: "_blank", rel: "noopener" }, "results/"), " - every experiment as result.json + CSV tables + a qros run manifest."),
        h("li", {}, h("a", { href: `${REPO}/blob/main/project.json`, target: "_blank", rel: "noopener" }, "project.json"), " - machine-readable project metadata, APIs and output schemas."),
        h("li", {}, h("a", { href: `${REPO}/blob/main/data/curated/relationships.csv`, target: "_blank", rel: "noopener" }, "relationships.csv"), " - every reviewed relationship with its filing, accession number and verbatim sentence."))));
    box.append(h("p.cs-note", {}, `Manifest generated ${fmt.int(rows.length)} entries · ${man.generated_at_utc}`));
  }).catch((e) => box.append(h("p.cs-error", {}, String(e.message || e))));
  return {};
}
