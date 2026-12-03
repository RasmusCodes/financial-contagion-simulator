"""Collect relationship evidence and financial facts from SEC filings for every entity in the universe.

For each SEC registrant: latest annual report (10-K / 20-F / 40-F) -> XBRL concentration facts, candidate
sentences naming other entities, customer-concentration sentences; companyfacts -> balance sheet and income
statement facts; for AI-infrastructure and data-center names also 8-K / 6-K filings since 2024 (material
agreements). Output: data/processed/sec_evidence/<ID>.json and data/processed/sec_evidence/_summary.csv.
Needs SEC_USER_AGENT (see docs/DATA.md). Resumable: every HTTP response is cached.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from fcsim.data import sec  # noqa: E402
from fcsim.data.provenance import DATA, PROCESSED, record, write_csv_lf  # noqa: E402

OUT = PROCESSED / "sec_evidence"
EIGHT_K_NETWORKS = {"ai_infra", "datacenters"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="tickers to process")
    ap.add_argument("--since", default="2024-01-01", help="first 8-K date")
    args = ap.parse_args()
    uni = yaml.safe_load((DATA / "curated" / "universe.yaml").read_text(encoding="utf-8"))["entities"]
    aliases = sec.alias_patterns(uni)
    tmap = sec.ticker_map()
    rows = []
    for e in uni:
        if e.get("sec") is False or "ticker" not in e:
            continue
        t = e["ticker"]
        if args.only and t not in args.only:
            continue
        rec = {"id": t, "name": e["name"]}
        try:
            cik = tmap.get(t.upper()) or tmap.get(t.upper().replace(".", "-"))
            if cik is None:
                rec["error"] = "ticker not in SEC map"
                rows.append(rec)
                print(t, "NO CIK")
                continue
            rec["cik"] = cik
            ann = sec.latest_annual(cik)
            ev = {"id": t, "name": e["name"], "cik": cik, "annual": ann, "facts": {}, "concentrations": [],
                  "candidates": [], "concentration_sentences": [], "eightk": []}
            try:
                cf = sec.companyfacts(cik)
                for k in sec.TAGS:
                    ev["facts"][k] = sec.latest_fact(cf, k)
            except Exception as ex:  # noqa: BLE001
                ev["facts_error"] = str(ex)[:200]
            if ann:
                raw = sec.document(cik, ann["accession"], ann["primaryDocument"])
                ev["annual_url"] = sec.doc_url(cik, ann["accession"], ann["primaryDocument"])
                ev["concentrations"] = sec.ixbrl_concentrations(raw)
                text = sec.html_to_text(raw)
                ev["candidates"] = sec.candidate_sentences(text, t, aliases)
                ev["concentration_sentences"] = sec.concentration_sentences(text)
                rec.update({"form": ann["form"], "accession": ann["accession"], "filed": ann["filingDate"]})
            if set(e.get("networks", [])) & EIGHT_K_NETWORKS:
                for f in sec.recent_filings(cik, ("8-K", "6-K")):
                    if f["filingDate"] < args.since:
                        continue
                    items = f.get("items") or ""
                    if f["form"] == "8-K" and not any(i in items for i in ("1.01", "2.03", "7.01", "8.01")):
                        continue
                    try:
                        raw = sec.document(cik, f["accession"], f["primaryDocument"])
                    except Exception:  # noqa: BLE001
                        continue
                    text = sec.html_to_text(raw)
                    cands = sec.candidate_sentences(text, t, aliases, max_per_entity=4)
                    if cands:
                        ev["eightk"].append({"form": f["form"], "accession": f["accession"],
                                             "filingDate": f["filingDate"], "items": items,
                                             "url": sec.doc_url(cik, f["accession"], f["primaryDocument"]),
                                             "candidates": cands})
            sec.save_json(OUT / f"{t}.json", ev)
            rec.update({"n_concentration_facts": len(ev["concentrations"]),
                        "n_candidate_counterparties": len(ev["candidates"]),
                        "n_eightk_with_candidates": len(ev["eightk"]),
                        "revenue": (ev["facts"].get("revenue") or {}).get("value"),
                        "equity": (ev["facts"].get("equity") or {}).get("value")})
            print(t, rec.get("form"), rec.get("filed"), "conc", rec["n_concentration_facts"], "cand",
                  rec["n_candidate_counterparties"], "8k", rec["n_eightk_with_candidates"], flush=True)
        except Exception as ex:  # noqa: BLE001
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
            print(t, "ERROR", rec["error"], flush=True)
            traceback.print_exc(limit=1)
        rows.append(rec)
    summ = pd.DataFrame(rows)
    p = OUT / "_summary.csv"
    if args.only and p.exists():  # partial run: replace only the processed rows
        old = pd.read_csv(p, dtype={"id": str})
        summ = pd.concat([old[~old["id"].isin(summ["id"])], summ], ignore_index=True)
    write_csv_lf(summ, p)
    record("sec_evidence_summary", p, source="sec", kind="derived", notes=f"{len(summ)} registrants")


if __name__ == "__main__":
    main()
