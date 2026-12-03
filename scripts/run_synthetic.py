"""Run the synthetic experiments S1-S4 and export results (results/FCS-S*)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fcsim.research import synthetic as sy  # noqa: E402
from fcsim.research.common import write_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["s1", "s2", "s3", "s4"])
    a = ap.parse_args()
    if "s1" in a.only:
        r = pd.DataFrame(sy.s1_gai_kapadia())
        print(r.round(3).to_string())
        inside = r[r["p_global_analytic"] > 0]
        write_experiment("FCS-S1-gai-kapadia-window", title="The contagion window: analytic vs simulated",
                         kind="synthetic", question="For which average degrees can one bank's default trigger a "
                         "system-wide cascade, and does the generating-function result match simulation?",
                         result={"rows": r.to_dict("records"), "headline_metrics": {
                             "max_abs_gap_inside_window": float((inside["p_global_analytic"] - inside["p_global_mc"]).abs().max()),
                             "window_low": float(inside["z"].min()), "window_high": float(inside["z"].max())}},
                         verdict="analytic and Monte Carlo agree inside the window; rare total collapses beyond it",
                         params={"n": 1000, "trials": 300, "interbank_share": 0.2, "capital_ratio": 0.04},
                         seed=0, tables={"window": r}, command="python scripts/run_synthetic.py --only s1")
    if "s2" in a.only:
        r = pd.DataFrame(sy.s2_structures())
        print(r.round(3).to_string())
        write_experiment("FCS-S2-network-structure", title="How network structure changes systemic risk",
                         kind="synthetic", question="With identical balance sheets, how do ER, scale-free, "
                         "core-periphery, small-world, ring and complete networks differ in contagion?",
                         result={"rows": r.to_dict("records"), "headline_metrics": {
                             "max_p_systemic": float(r["p_systemic_10pct_assets"].max())}},
                         verdict="see rows", params={"n": 100, "z": 5, "paths": 4000, "pd": 0.02, "rho": 0.2},
                         seed=7, tables={"structures": r}, command="python scripts/run_synthetic.py --only s2")
    if "s3" in a.only:
        res = sy.s3_centrality_prediction()
        rows = []
        for reg, v in res.items():
            for m, p in v["performance"].items():
                rows.append({"regime": reg, "capital_ratio": v["capital_ratio"], "measure": m, **p,
                             "share_networks_with_contagion": v["share_test_networks_with_contagion"]})
        r = pd.DataFrame(rows)
        print(r.round(3).to_string())
        best = r.sort_values("mean_spearman", ascending=False).groupby("regime").head(1)
        write_experiment("FCS-S3-centrality-predicts-contagion", title="Does centrality predict contagion?",
                         kind="synthetic", question="Out of sample (new random networks), which node measure best "
                         "ranks the systemic impact of single-node defaults?",
                         result={"regimes": res, "headline_metrics": {
                             f"best_{b.regime}_spearman": float(b.mean_spearman) for b in best.itertuples()}},
                         verdict="; ".join(f"{b.regime}: {b.measure} ({b.mean_spearman:.2f})" for b in best.itertuples()),
                         params={"train_networks": 200, "test_networks": 200, "n": 60}, seed=11,
                         tables={"performance": r}, command="python scripts/run_synthetic.py --only s3")
    if "s4" in a.only:
        r = pd.DataFrame(sy.s4_interventions())
        print(r.round(4).to_string())
        write_experiment("FCS-S4-interventions", title="Which interventions reduce cascades? (equal budgets)",
                         kind="synthetic", question="With the same extra capital, is targeting better than uniform "
                         "buffers, and how do exposure caps and compression compare?",
                         result={"rows": r.to_dict("records"), "headline_metrics": {
                             f"{x.structure}:{x.intervention}": x.diff_vs_baseline for x in r.itertuples()}},
                         verdict="see rows", params={"structures": ["erdos_renyi", "scale_free", "core_periphery"],
                                                     "n": 100, "budget": 0.25, "k": 10},
                         seed=21, tables={"interventions": r}, command="python scripts/run_synthetic.py --only s4")


if __name__ == "__main__":
    main()
