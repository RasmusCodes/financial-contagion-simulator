"""Write web/data/research.json, web/data/math.json and web/data/manifest.json from results/ and data/.

Only published-safe content: aggregate statistics, public-data tables, dataset metadata (no WRDS rows).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fcsim import credit, markov  # noqa: E402
from fcsim.data.provenance import DATA, ROOT, load_manifest, utc_now, write_text_lf  # noqa: E402

RES = ROOT / "results"
WEB = ROOT / "web" / "data"


def load(eid: str) -> dict | None:
    p = RES / eid / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def table(eid: str, name: str) -> list[dict]:
    p = RES / eid / f"{name}.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    return json.loads(df.to_json(orient="records"))


def main() -> None:
    idx = json.loads((RES / "experiments.json").read_text(encoding="utf-8"))
    out = {"generated_at_utc": utc_now(), "experiments": []}
    for eid, e in sorted(idx["experiments"].items()):
        r = load(eid)
        out["experiments"].append({"id": eid, **e, "headline": (r or {}).get("result", {}).get("headline_metrics", {}),
                                   "data": [d.get("dataset") for d in (r or {}).get("data", [])],
                                   "params": (r or {}).get("params", {})})
    a = load("FCS-A-us-banks-2023")
    if a:
        ra = a["result"]
        out["study_a"] = {"main": ra["main"], "placebo": ra["placebo"], "uninsured_outcome": ra["uninsured_outcome"],
                          "secondary": ra["secondary"], "failures": ra["failures"],
                          "failed_ranks": table("FCS-A-us-banks-2023", "failed_bank_ranks")}
        bs = pd.read_csv(RES / "FCS-A-us-banks-2023" / "bank_sample.csv")
        bs = bs[bs["filed_outcome"] & (bs["g"].abs() <= 0.5)]
        # outflow by decile of the two strongest baseline features (aggregates of public data)
        dec = {}
        for col in ("uninsured_share", "unrealized_sec_loss_ta", "N1_glt_iv", "N2_overlap_centrality", "M1_run_fragility"):
            s = bs.dropna(subset=[col])
            q = pd.qcut(s[col].rank(method="first"), 10, labels=False)
            dec[col] = [{"decile": int(k) + 1, "mean_g": float(v["g"].mean()), "median_g": float(v["g"].median()), "n": int(len(v))}
                        for k, v in s.groupby(q)]
        out["study_a"]["deciles"] = dec
    b = load("FCS-B-us-banks-2008")
    if b:
        out["study_b"] = b["result"]
    c = load("FCS-C-supplier-contagion")
    if c:
        out["study_c"] = c["result"] | {"by_year": table("FCS-C-supplier-contagion", "car_by_year"),
                                        "by_dependence": table("FCS-C-supplier-contagion", "car_by_dependence")}
    d = load("FCS-D-bis-reconstruction")
    if d:
        out["study_d"] = {"summary": d["result"]["summary"], "quarters": table("FCS-D-bis-reconstruction", "quarters")}
    d2 = load("FCS-D-bis-reconstruction-real-capital")
    if d2:
        out["study_d_real_capital"] = {"summary": d2["result"]["summary"],
                                       "quarters": table("FCS-D-bis-reconstruction-real-capital", "quarters")}
    for eid, key, tname in (("FCS-S1-gai-kapadia-window", "s1", "window"), ("FCS-S2-network-structure", "s2", "structures"),
                            ("FCS-S3-centrality-predicts-contagion", "s3", "performance"),
                            ("FCS-S4-interventions", "s4", "interventions")):
        out[key] = table(eid, tname)
    for eid, key in (("FCS-I-industrial-systemic", "industrial"), ("FCS-I-industrial-missing-links", "industrial_missing")):
        r = load(eid)
        if r:
            out[key] = r["result"]
    write_text_lf(WEB / "research.json", json.dumps(out, separators=(",", ":")))

    # math lab: S&P rating chains
    tables = json.loads((DATA / "reference" / "sp_corporate_transitions_2025.json").read_text())["tables"]
    st, P1 = credit.sp_matrix_from_reference(tables, "1y")
    _, P10 = credit.sp_matrix_from_reference(tables, "10y")
    _, P3 = credit.sp_matrix_from_reference(tables, "3y")
    Pa = markov.annualise_transition(P10, 10.0)
    d = len(st) - 1
    hz = list(range(1, 11))
    math_out = {"generated_at_utc": utc_now(), "sp": {
        "states": st, "source": json.loads((DATA / "reference" / "sp_corporate_transitions_2025.json").read_text())["source"],
        "P1": np.round(P1, 6).tolist(), "P10": np.round(P10, 6).tolist(), "P1_annualised_from_10y": np.round(Pa, 6).tolist(),
        "cum_pd_from_1y": np.round(markov.cumulative_default_probabilities(P1, d, hz), 6).tolist(),
        "cum_pd_annualised": np.round(markov.cumulative_default_probabilities(Pa, d, hz), 6).tolist(),
        "cohort_3y_pd": np.round(P3[:, d], 6).tolist(), "cohort_10y_pd": np.round(P10[:, d], 6).tolist(),
        "eig_P10": sorted(np.real(np.linalg.eigvals(P10)).round(5).tolist())}}
    # inputs of the other Math lab cards (the browser computes them; web/test/vectors.json holds the Python results)
    from fcsim import mathlab
    math_out["examples"] = mathlab.examples()
    math_out["logm"] = mathlab.logm_steps()
    write_text_lf(WEB / "math.json", json.dumps(math_out, separators=(",", ":")))
    man = load_manifest()
    keep = {k: {f: v.get(f) for f in ("source", "url", "kind", "retrieved_at_utc", "sha256", "bytes", "license",
                                      "redistributable", "notes")} for k, v in man.items()}
    write_text_lf(WEB / "manifest.json", json.dumps({"generated_at_utc": utc_now(), "datasets": keep}, indent=1) + "\n")
    print("research.json, math.json, manifest.json written;", len(out["experiments"]), "experiments")


if __name__ == "__main__":
    main()
