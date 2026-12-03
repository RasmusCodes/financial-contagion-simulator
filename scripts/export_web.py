"""Build the example networks and write web/data/networks/*.json plus web/data/index.json.

Industrial networks are added from data/curated/relationships.csv when it exists (scripts/build_industrial.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fcsim.data.provenance import ROOT, utc_now, write_text_lf  # noqa: E402
from fcsim.graph.network import Network  # noqa: E402
from fcsim.networks import builders  # noqa: E402
from fcsim.networks.web_export import export  # noqa: E402
from fcsim.simulate.engine import EngineParams  # noqa: E402

WEB = ROOT / "web" / "data" / "networks"


def main() -> None:
    WEB.mkdir(parents=True, exist_ok=True)
    index = []

    bis = builders.bis_network()
    p = export(bis, WEB / "bis-banks.json", presets=[
        {"label": "US banking system fails", "shocks": [{"type": "bank_failure", "targets": ["US"]}],
         "params": {"lgd": 0.6}},
        {"label": "UK banking system fails", "shocks": [{"type": "bank_failure", "targets": ["GB"]}],
         "params": {"lgd": 0.6}},
        {"label": "Japan and France fail, full loss", "shocks": [{"type": "bank_failure", "targets": ["JP", "FR"]}],
         "params": {"lgd": 1.0}},
    ], params=EngineParams(lgd=0.6, channels=("credit",)), notes=[
        "Capital is each banking system's reported capital; it absorbs losses on claims on all borrowers, so a "
        "system with no reported capital never defaults here (it still transmits losses).",
        "Only claims on BANKS of other reporting countries are inside the network."])
    index.append(_entry(p, "bis-banks.json", "Banking", "official statistics"))

    us = builders.us_bank_network()
    p = export(us, WEB / "us-banks-2022.json", presets=[
        {"label": "2022 rate rise (+280bp) only", "shocks": [{"type": "interest_rate_shock", "bp": 280}],
         "params": {"run_rate": 0.0}},
        {"label": "Rate rise + runs on banks losing half their equity",
         "shocks": [{"type": "interest_rate_shock", "bp": 280}], "params": {"run_rate": 0.5, "run_trigger": 0.5}},
        {"label": "Run: 25% of uninsured deposits everywhere",
         "shocks": [{"type": "liquidity_shock", "severity": 0.25}], "params": {"run_rate": 0.0}},
    ], params=EngineParams(lgd=0.4, channels=("credit", "funding", "fire_sale")), notes=[
        "Rate sensitivity marks every asset class to market, unlike book equity (HTM securities and loans are "
        "carried at cost), so model 'insolvency' is economic, not accounting.",
        "The interbank layer is a maximum-entropy reconstruction (labelled derived): bilateral exposures between "
        "US banks are not public."])
    index.append(_entry(p, "us-banks-2022.json", "Banking", "official statistics + derived"))

    for kind, n, z in (("core_periphery", 30, 4.0), ("scale_free", 40, 3.0)):
        sn = builders.synthetic_network(kind, n, z)
        f = f"synthetic-{kind}.json"
        p = export(sn, WEB / f, presets=[
            {"label": "Largest bank fails", "shocks": [{"type": "bank_failure", "targets": ["__largest__"]}]}],
            params=EngineParams(lgd=1.0, channels=("credit", "funding")))
        index.append(_entry(p, f, "Synthetic", "hypothetical"))

    ind = ROOT / "data" / "processed" / "industrial"
    if ind.exists():
        for f in sorted(ind.glob("industrial-*.json")):
            net = Network.load(f)
            meta = json.loads((ind / "presets.json").read_text(encoding="utf-8")).get(net.id, {}) \
                if (ind / "presets.json").exists() else {}
            p = export(net, WEB / f.name, presets=meta.get("presets", []),
                       params=EngineParams(**meta.get("params", {})), notes=meta.get("notes", []))
            index.append(_entry(p, f.name, "Industrial", "filings + labelled assumptions"))
    write_text_lf(ROOT / "web" / "data" / "index.json",
                  json.dumps({"generated_at_utc": utc_now(), "networks": index}, indent=1) + "\n")
    for e in index:
        print(e["file"], e["nodes"], "nodes", e["edges"], "edges")


def _entry(p: dict, file: str, group: str, basis: str) -> dict:
    return {"id": p["id"], "file": file, "title": p["title"], "group": group, "basis": basis,
            "nodes": p["summary"]["nodes"], "edges": p["summary"]["edges"], "as_of": p["as_of"]}


if __name__ == "__main__":
    main()
