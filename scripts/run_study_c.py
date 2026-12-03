"""Run pre-registered study C (supplier returns around customer bankruptcies). Publishes aggregates only;
pair-level CARs (derived from licensed CRSP data) stay in results/private/."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fcsim.data.provenance import ROOT  # noqa: E402
from fcsim.research import study_c  # noqa: E402
from fcsim.research.common import write_experiment  # noqa: E402


def main() -> None:
    res = study_c.run()
    m = res["main"]
    print({k: v for k, v in m.items()})
    print("placebo", res["placebo"])
    print("episodes", res["n_bankruptcy_episodes"], "events with suppliers", res["n_events_with_suppliers"])
    if res["buckets"] is not None:
        print(res["buckets"].to_string())
    priv = ROOT / "results" / "private"
    priv.mkdir(parents=True, exist_ok=True)
    res["cars"].to_csv(priv / "study_c_pair_cars.csv", index=False)
    sup = [h for h in ("C1", "C2") if m.get(h, {}).get("supported")]
    import json
    hc_path = ROOT / "data" / "curated" / "seglink_handcheck_summary.json"
    handcheck = json.loads(hc_path.read_text(encoding="utf-8")) if hc_path.exists() else None
    tables = {"car_by_year": res["by_year"]}
    if res["buckets"] is not None:
        tables["car_by_dependence"] = res["buckets"]
    write_experiment(
        "FCS-C-supplier-contagion", title="Do suppliers suffer when a major customer files for bankruptcy?",
        kind="historical-preregistered",
        question="Supplier abnormal returns around customers' 8-K Item 1.03 bankruptcy filings (2004-2024) and "
                 "their relation to the customer's share of supplier sales.",
        result={"main": m, "placebo": res["placebo"], "n_bankruptcy_episodes": res["n_bankruptcy_episodes"],
                "n_events_with_suppliers": res["n_events_with_suppliers"], "link_handcheck": handcheck,
                "headline_metrics": {"mean_car_m1_p1": m["car_m1_p1"]["mean"], "t_car_m1_p1": m["car_m1_p1"]["t"],
                                     "slope_dependence": m.get("C2_slope", {}).get("slope", float("nan"))}},
        verdict=("supported: " + ", ".join(sup)) if sup else "not supported (C1, C2)", preregistered=True,
        data=["sec_8k_item103", "wrds_seglink", "wrds_comp_company", "wrds_comp_funda_sales", "wrds_ccm_link",
              "wrds_crsp_dsf_suppliers", "wrds_crsp_dsi"],
        params={"window_main": [-1, 1], "window_wide": [-10, 10], "placebo_shift_trading_days": -250,
                "max_gap_fy_to_event_days": 456, "srcdate_tolerance_days": 7},
        tables=tables, command="python scripts/run_study_c.py")


if __name__ == "__main__":
    main()
