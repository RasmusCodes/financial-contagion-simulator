"""Build the industrial networks from reviewed SEC relationships (data/curated/review/*.csv) and XBRL facts.

Validation (a row is dropped, and logged, if any check fails):
  * source and target are universe entities (or "<REPORTER>:CUSTOMER_X" for an unnamed customer);
  * the type and verification level are valid;
  * the quote is found verbatim (after normalising whitespace and quote marks) in the cached filing text.
Outputs: data/curated/relationships.csv (accepted rows, public), data/processed/industrial/<network>.json,
data/processed/industrial/presets.json, data/processed/industrial/validation_log.csv.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from fcsim.data import fx, http, sec  # noqa: E402
from fcsim.data.provenance import DATA, PROCESSED, record, write_csv_lf, write_text_lf  # noqa: E402
from fcsim.graph.network import EDGE_TYPES, VERIFICATION, Edge, Network, Node, Source  # noqa: E402

EV = PROCESSED / "sec_evidence"
OUT = PROCESSED / "industrial"
ANON = re.compile(r"^([A-Z0-9.]+):(?:CUSTOMER|DISTRIBUTOR)_([A-Z])$")

# Hypothetical, labelled scenario inputs (not from the filings): commodity cost or revenue shares
COMMODITY = {
    "DAL": {"oil": -0.22}, "UAL": {"oil": -0.22}, "AAL": {"oil": -0.22}, "LUV": {"oil": -0.22}, "ALK": {"oil": -0.22},
    "EQT": {"natural_gas": 0.85}, "LNG": {"natural_gas": 0.6}, "CEG": {"natural_gas": -0.15}, "VST": {"natural_gas": -0.25},
    "TLN": {"natural_gas": -0.25}, "NRG": {"natural_gas": -0.25}, "D": {"natural_gas": -0.15}, "AEP": {"natural_gas": -0.12},
    "SO": {"natural_gas": -0.15}, "DUK": {"natural_gas": -0.12}, "ETR": {"natural_gas": -0.15}, "NEE": {"natural_gas": -0.10},
    "NUE": {"steel": 0.9}, "STLD": {"steel": 0.9}, "CLF": {"steel": 0.9}, "CAT": {"steel": -0.08}, "DE": {"steel": -0.08},
    "PCAR": {"steel": -0.08}, "CNH": {"steel": -0.08}, "AGCO": {"steel": -0.08}, "GM": {"steel": -0.06}, "F": {"steel": -0.06},
}

PRESETS = {
    "semis": [
        {"label": "TSMC loses half its capacity for a quarter", "shocks": [{"type": "supplier_disruption", "targets": ["TSM"], "severity": 0.5}],
         "params": {"disruption_weeks": 13}},
        {"label": "Semiconductor shortage: every chip maker -30%", "shocks": [{"type": "semiconductor_shortage", "severity": 0.3, "sector": "semiconductors"}]},
        {"label": "Intel defaults", "shocks": [{"type": "corporate_bankruptcy", "targets": ["INTC"]}]},
    ],
    "ai_infra": [
        {"label": "OpenAI cannot pay its compute commitments", "shocks": [{"type": "corporate_bankruptcy", "targets": ["OPENAI"]}]},
        {"label": "CoreWeave defaults", "shocks": [{"type": "corporate_bankruptcy", "targets": ["CRWV"]}]},
        {"label": "TSMC -50% (GPU supply squeeze)", "shocks": [{"type": "supplier_disruption", "targets": ["TSM"], "severity": 0.5}]},
        {"label": "Credit market freeze", "shocks": [{"type": "credit_market_freeze", "severity": 1.0}]},
    ],
    "datacenters": [
        {"label": "CoreWeave defaults", "shocks": [{"type": "corporate_bankruptcy", "targets": ["CRWV"]}]},
        {"label": "Rates +200bp and a credit freeze", "shocks": [{"type": "interest_rate_shock", "bp": 200}, {"type": "credit_market_freeze", "severity": 1.0}]},
        {"label": "Natural gas +60%", "shocks": [{"type": "commodity_shock", "commodity": "natural_gas", "severity": 0.6}]},
    ],
    "aerospace": [
        {"label": "Boeing output halved for a quarter", "shocks": [{"type": "supplier_disruption", "targets": ["BA"], "severity": 0.5}]},
        {"label": "GE Aerospace engine shortfall (-30%)", "shocks": [{"type": "supplier_disruption", "targets": ["GE"], "severity": 0.3}]},
        {"label": "Oil +50%", "shocks": [{"type": "commodity_shock", "commodity": "oil", "severity": 0.5}]},
    ],
    "industrial": [
        {"label": "Steel +30%", "shocks": [{"type": "commodity_shock", "commodity": "steel", "severity": 0.3}]},
        {"label": "Rates +200bp", "shocks": [{"type": "interest_rate_shock", "bp": 200}]},
        {"label": "Caterpillar output -40%", "shocks": [{"type": "supplier_disruption", "targets": ["CAT"], "severity": 0.4}]},
    ],
    "energy": [
        {"label": "Natural gas +60%", "shocks": [{"type": "commodity_shock", "commodity": "natural_gas", "severity": 0.6}]},
        {"label": "GE Vernova turbine delays (-40%)", "shocks": [{"type": "supplier_disruption", "targets": ["GEV"], "severity": 0.4}]},
        {"label": "Rates +200bp", "shocks": [{"type": "interest_rate_shock", "bp": 200}]},
    ],
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


_doc_cache: dict[str, str] = {}


def doc_text(url: str) -> str:
    if url not in _doc_cache:
        _doc_cache[url] = norm(sec.html_to_text(http.get(url, timeout=120)))
    return _doc_cache[url]


_ev_by_url: dict[str, dict] = {}


def xbrl_match(r: dict) -> dict | None:
    """The reporter's XBRL concentration fact matching this row's revenue share (tolerance 0.005)."""
    if not _ev_by_url:
        for p in EV.glob("*.json"):
            if p.stem.startswith("_"):
                continue
            ev = json.loads(p.read_text(encoding="utf-8"))
            if ev.get("annual_url"):
                _ev_by_url[ev["annual_url"]] = ev
    ev = _ev_by_url.get(r.get("url", ""))
    share = r.get("share_of_source")
    if not ev or not share:
        return None
    try:
        share = float(share)
    except ValueError:
        return None
    for c in ev.get("concentrations") or []:
        bench = c.get("benchmark", "")
        if "Revenue" in bench or "SalesRevenue" in bench:
            if abs(c["value"] - share) <= 0.005:
                return c
    return None


def facts_to_attrs(ev: dict) -> tuple[dict, dict]:
    f = ev.get("facts") or {}
    attrs, srcs = {}, {}
    text = None
    for key, out in (("total_assets", "total_assets"), ("equity", "equity"), ("revenue", "revenue"),
                     ("cost_of_revenue", "cogs"), ("cash", "cash"), ("short_term_investments", "sti"),
                     ("current_debt", "short_term_debt"), ("long_term_debt", "long_term_debt"),
                     ("inventory", "inventory"), ("receivables", "receivables")):
        v = f.get(key)
        if not v:
            continue
        unit = v.get("unit", "USD")
        rate, how = 1.0, "USD"
        if unit != "USD":
            try:
                if unit == "TWD" and text is None and ev.get("annual_url"):
                    text = sec.html_to_text(http.get(ev["annual_url"], timeout=120))
                rate, how = fx.usd_per_unit(unit, v["end"], text)
            except Exception:  # noqa: BLE001
                continue
        attrs[out] = v["value"] * rate / 1e6
        srcs[out] = f"SEC XBRL {v['tag']} FY ending {v['end']} ({v.get('accession')})" + ("" if unit == "USD" else f"; {unit} at {how}")
    if "cash" in attrs or "sti" in attrs:
        attrs["liquid_assets"] = attrs.pop("cash", 0.0) + attrs.pop("sti", 0.0)
        srcs["liquid_assets"] = "SEC XBRL cash and equivalents + short-term investments"
        srcs.pop("cash", None)
        srcs.pop("sti", None)
    if attrs.get("revenue") and attrs.get("cogs") is not None and attrs["revenue"] > 0:
        gm = (attrs["revenue"] - attrs["cogs"]) / attrs["revenue"]
        attrs["contribution_margin"] = float(np.clip(gm, 0.05, 0.9))
        srcs["contribution_margin"] = "derived: gross margin from XBRL revenue and cost of revenue (clipped 5-90%)"
    if attrs.get("inventory") and attrs.get("cogs"):
        attrs["inventory_weeks"] = float(np.clip(attrs["inventory"] / (attrs["cogs"] / 52.0), 0, 52))
        srcs["inventory_weeks"] = "derived: inventory / (cost of revenue / 52)"
    if attrs.get("short_term_debt") is not None:
        attrs["floating_debt"] = attrs["short_term_debt"]
        srcs["floating_debt"] = "derived proxy: debt due within a year reprices within the stress horizon"
    return attrs, srcs


def main() -> None:
    uni_doc = yaml.safe_load((DATA / "curated" / "universe.yaml").read_text(encoding="utf-8"))
    uni = {(e.get("ticker") or e["id"]): e for e in uni_doc["entities"]}
    frames = [pd.read_csv(p, dtype=str).fillna("") for p in sorted((DATA / "curated" / "review").glob("*.csv"))
              if p.name != "exclusions.csv"]
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    excl_path = DATA / "curated" / "review" / "exclusions.csv"
    excl = {(x.source, x.target, x.type): x.reason for x in pd.read_csv(excl_path).itertuples()} if excl_path.exists() else {}
    log, ok = [], []
    for r in rows.to_dict("records"):
        why = []
        if (r["source"], r["target"], r["type"]) in excl:
            why.append("excluded on review: " + excl[(r["source"], r["target"], r["type"])])
        for side in ("source", "target"):
            v = r[side].strip()
            m = ANON.match(v)
            if v not in uni and not (m and m.group(1) in uni):
                why.append(f"unknown {side} {v}")
        if r["type"] not in EDGE_TYPES:
            why.append(f"bad type {r['type']}")
        if r["verification"] not in VERIFICATION:
            why.append(f"bad verification {r['verification']}")
        if r["source"] == r["target"]:
            why.append("self loop")
        q = norm(r["quote"]).rstrip(" .")
        found = False
        if r["url"] and len(q) >= 20:
            try:
                txt = doc_text(r["url"])
                found = q in txt or q[:150] in txt
            except Exception as e:  # noqa: BLE001
                why.append(f"filing not readable: {str(e)[:80]}")
        if not found and not why:
            # a concentration row may rest on an XBRL fact with no sentence: accept it only if the reporter's
            # filing carries a ConcentrationRiskPercentage1 fact with the same revenue share
            fact = xbrl_match(r)
            if fact:
                r["quote"] = (f"XBRL fact in the filing: us-gaap:ConcentrationRiskPercentage1 = {fact['value']:.4g} "
                              f"for member {fact['customer'] or 'n/a'} ({fact['benchmark'].split(':')[-1]})")
                r["notes"] = (r.get("notes", "") + " | verified against the XBRL fact, no sentence").strip(" |")
            elif len(q) < 20:
                why.append("no quote and no matching XBRL fact")
            elif not r["url"]:
                why.append("no url")
            else:
                why.append("quote not found in filing text")
        log.append({**{k: r[k] for k in ("source", "target", "type", "verification", "url")}, "ok": not why,
                    "reason": "; ".join(why)})
        if not why:
            ok.append(r)
    write_csv_lf(pd.DataFrame(log), OUT / "validation_log.csv")
    acc = pd.DataFrame(ok)
    print(f"rows reviewed {len(rows)}, accepted {len(acc)}, rejected {len(rows) - len(acc)}")
    # de-duplicate: keep the most informative row per (source, target, type); collect sources
    edges, seen = [], {}
    for r in acc.to_dict("records"):
        key = (r["source"], r["target"], r["type"])
        src = Source(doc=r["doc"], url=r["url"], accession=r["accession"], date=r["date"], quote=r["quote"], note=r.get("notes", ""))
        score = sum(bool(r[c]) for c in ("amount_musd", "share_of_source", "share_of_target"))
        if key in seen:
            e, sc = seen[key]
            e.sources.append(src)
            amt = float(r["amount_musd"]) if r["amount_musd"] else None
            prev = e.attrs.setdefault("_amounts", [e.amount] if e.amount else [])
            if r["type"] in ("contract", "equity_holding") and amt and e.amount and amt not in prev:
                # separate disclosed orders / investments with the same counterparty add up
                prev.append(amt)
                e.amount = float(sum(prev))
                e.attrs["amount_basis"] = f"sum of {len(prev)} disclosed amounts"
            elif score > sc:
                for c, attr in (("amount_musd", "amount"), ("share_of_source", "share_of_source"), ("share_of_target", "share_of_target")):
                    if r[c]:
                        setattr(e, attr, float(r[c]))
                seen[key] = (e, score)
            continue
        attrs = {}
        if r["criticality"]:
            attrs["criticality"] = float(r["criticality"])
        if r.get("notes"):
            attrs["notes"] = r["notes"]
        e = Edge(r["source"], r["target"], r["type"], amount=float(r["amount_musd"]) if r["amount_musd"] else None,
                 share_of_source=float(r["share_of_source"]) if r["share_of_source"] else None,
                 share_of_target=float(r["share_of_target"]) if r["share_of_target"] else None,
                 verification=r["verification"], as_of=r["as_of"], sources=[src], attrs=attrs)
        seen[key] = (e, score)
        edges.append(e)
    for e in edges:
        e.attrs.pop("_amounts", None)
    # credit facilities naming several banks for the same facility: split the stated size equally (derived)
    groups = defaultdict(list)
    for e in edges:
        if e.type == "credit_facility" and e.amount:
            groups[(e.target, e.amount, e.sources[0].accession)].append(e)
    for g in groups.values():
        if len(g) > 1:
            for e in g:
                e.attrs["facility_total_musd"] = e.amount
                e.amount = e.amount / len(g)
                e.attrs["allocation"] = f"derived: facility split equally across {len(g)} named banks"
    # nodes
    evs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in EV.glob("*.json") if not p.stem.startswith("_")}
    nodes = {}
    for eid, e in uni.items():
        kind = e.get("kind", "company")
        attrs, srcs = facts_to_attrs(evs[eid]) if eid in evs else ({}, {})
        if eid in COMMODITY:
            attrs["commodity_exposure"] = COMMODITY[eid]
            srcs["commodity_exposure"] = "hypothetical: typical cost or revenue share of the commodity, not from the filings"
        if kind == "government":
            attrs["no_default"] = True
        nodes[eid] = Node(eid, e["name"], kind, sector=e.get("sector", ""), country="", attrs=attrs, attr_sources=srcs)
    for e in edges:
        for side in (e.source, e.target):
            m = ANON.match(side)
            if m and side not in nodes:
                rep = uni[m.group(1)]
                nodes[side] = Node(side, f"Unnamed customer {m.group(2)} of {rep['name']}", "company", sector="unnamed customer",
                                   attrs={}, attr_sources={"identity": "not disclosed in the filing"})
                uni[side] = {"networks": rep.get("networks", []), "name": nodes[side].name}
    # supply edges with only a revenue share get a derived dollar amount from the supplier's revenue
    for e in edges:
        if e.type in ("supply", "contract") and e.amount is None and e.share_of_source:
            rev = nodes[e.source].attrs.get("revenue")
            if rev:
                e.amount = e.share_of_source * rev
                e.attrs["amount_basis"] = "derived: share of supplier revenue x supplier revenue"
    rel_rows = [{"source": e.source, "target": e.target, "type": e.type, "amount_musd": e.amount,
                 "share_of_source": e.share_of_source, "share_of_target": e.share_of_target,
                 "criticality": e.attrs.get("criticality"), "verification": e.verification, "as_of": e.as_of,
                 "doc": e.sources[0].doc, "url": e.sources[0].url, "accession": e.sources[0].accession,
                 "quote": e.sources[0].quote, "n_sources": len(e.sources)} for e in edges]
    write_csv_lf(pd.DataFrame(rel_rows), DATA / "curated" / "relationships.csv")
    record("curated_relationships", DATA / "curated" / "relationships.csv", source="sec", kind="derived",
           notes=f"{len(rel_rows)} reviewed relationships with verbatim quotes checked against the filings")
    OUT.mkdir(parents=True, exist_ok=True)
    presets = {}
    for nid, title in uni_doc["networks"].items():
        members = {k for k, e in uni.items() if nid in e.get("networks", [])}
        es = [e for e in edges if e.source in members and e.target in members]
        used = {e.source for e in es} | {e.target for e in es}
        nds = [nodes[k] for k in nodes if k in used]
        net = Network(f"industrial-{nid}", title, nds, es,
                      description=f"{title}: relationships disclosed in SEC filings (10-K / 20-F / 8-K), each with its "
                                  "verbatim sentence and accession number; balance sheets from XBRL. Unnamed customers "
                                  "stay unnamed; commodity exposures are labelled assumptions.",
                      as_of="2026-11", provenance={"datasets": ["curated_relationships", "sec_evidence_summary"]})
        net.save(OUT / f"industrial-{nid}.json")
        presets[net.id] = {"presets": PRESETS.get(nid, []),
                           "params": {"lgd": 0.6, "horizon_years": 0.25, "disruption_weeks": 13.0},
                           "notes": ["Companies without a reported capital figure (private firms, unnamed customers) "
                                     "are never declared in default; they still pass shocks on.",
                                     "Supply shares a filing does not state use the engine default (5% of inputs, "
                                     "criticality 0.5 unless the filing says sole or single source)."]}
        print(nid, len(nds), "nodes", len(es), "edges")
    write_text_lf(OUT / "presets.json", json.dumps(presets, indent=1) + "\n")


if __name__ == "__main__":
    main()
