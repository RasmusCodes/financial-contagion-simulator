"""Compact review queue from data/processed/sec_evidence/*.json (one JSON line per company).

Drops sentences that only list competitors, keeps the latest XBRL concentration facts, truncates long sentences.
Output: data/processed/sec_evidence/_review_queue_<batch>.jsonl split into two batches by network.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

from fcsim.data.provenance import DATA, PROCESSED, write_text_lf  # noqa: E402

EV = PROCESSED / "sec_evidence"
COMP = re.compile(r"\bcompet(e|es|ing|itor|itors|ition|itive)\b|\brival", re.I)
REL = re.compile(r"customer|supplier|supplies|supplied|agreement|accounted for|purchase|contract|lender|lease|"
                 r"administrative agent|credit facility|order|invest|stake|warrant|foundr|manufactur", re.I)
BATCH1 = {"semis", "ai_infra", "datacenters"}


def trim(s: str, n: int = 520) -> str:
    return s if len(s) <= n else s[:n] + " ..."


def main() -> None:
    uni = yaml.safe_load((DATA / "curated" / "universe.yaml").read_text(encoding="utf-8"))["entities"]
    nets = {(e.get("ticker") or e["id"]): set(e.get("networks", [])) for e in uni}
    out = {"b1a": [], "b1b": [], "b2": []}
    sizes = {"b1a": 0, "b1b": 0, "b2": 0}
    for f in sorted(EV.glob("*.json")):
        if f.name.startswith("_"):
            continue
        ev = json.loads(f.read_text(encoding="utf-8"))
        rec = {"id": ev["id"], "name": ev["name"], "annual_url": ev.get("annual_url"),
               "annual": {k: (ev.get("annual") or {}).get(k) for k in ("form", "accession", "filingDate", "reportDate")}}
        conc = ev.get("concentrations") or []
        if conc:
            latest = max(c["end"] for c in conc)
            rec["xbrl_concentration_latest_period"] = [
                {"value": round(c["value"], 4), "customer_member": c["customer"], "benchmark": c["benchmark"],
                 "risk_type": c["risk_type"]} for c in conc if c["end"] == latest and c["customer"]]
        rec["concentration_sentences"] = [trim(s) for s in ev.get("concentration_sentences") or []][:8]
        cands = []
        for c in ev.get("candidates") or []:
            ss = [trim(s) for s in c["sentences"] if not (COMP.search(s) and not REL.search(s))]
            if ss:
                cands.append({"counterparty": c["counterparty"], "sentences": ss[:4]})
        rec["annual_candidates"] = cands
        ek = []
        for k in ev.get("eightk") or []:
            kc = []
            for c in k["candidates"]:
                ss = [trim(s, 420) for s in c["sentences"] if not (COMP.search(s) and not REL.search(s))]
                if ss:
                    kc.append({"counterparty": c["counterparty"], "sentences": ss[:3]})
            if kc:
                ek.append({"url": k["url"], "accession": k["accession"], "filingDate": k["filingDate"],
                           "items": k["items"], "candidates": kc})
        rec["eightk"] = ek[:12]
        if not (rec.get("xbrl_concentration_latest_period") or rec["concentration_sentences"] or cands or ek):
            continue
        ns = nets.get(ev["id"], set())
        if ns & BATCH1:
            b = "b1b" if ns & {"datacenters"} or ev["id"] in ("MSFT", "AMZN", "GOOGL", "META", "ORCL") else "b1a"
        else:
            b = "b2"
        line = json.dumps(rec, ensure_ascii=False)
        out[b].append(line)
        sizes[b] += len(line)
    for b, lines in out.items():
        write_text_lf(EV / f"_review_queue_{b}.jsonl", "\n".join(lines) + "\n")
        print(b, len(lines), "companies", sizes[b] // 1000, "kB")


if __name__ == "__main__":
    main()
