"""Run pre-registered studies A (2023 deposit outflows) and B (2008-2011 failures) and export results."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fcsim.research import study_a, study_b  # noqa: E402
from fcsim.research.common import write_experiment  # noqa: E402


def verdict_a(res: dict) -> str:
    sup = [h for h, v in res["main"]["tests"].items() if v["supported"]]
    return ("supported: " + ", ".join(sup)) if sup else "not supported (A1-A3)"


def main() -> None:
    a = study_a.run()
    tests = a["main"]["tests"]
    headline = {f"{h}_t": v["t"] for h, v in tests.items()} | {f"{h}_p_holm": v["p_holm"] for h, v in tests.items()}
    sample = a["sample"]
    keep = ["CERT", "NAME", "ASSET", "log_assets", "uninsured_share", "unrealized_sec_loss_ta", "equity_ta",
            "cash_ta", "N1_glt_iv", "N2_overlap_centrality", "N3_interbank_debtrank", "M1_run_fragility",
            "sells_htm", "g", "g_uninsured", "filed_outcome"]
    result = {k: a[k] for k in ("main", "uninsured_outcome", "placebo", "secondary", "failures")}
    result["headline_metrics"] = headline
    write_experiment(
        "FCS-A-us-banks-2023", title="Did network position predict which US banks were hit in 2023?",
        kind="historical-preregistered",
        question="Do fire-sale vulnerability, portfolio-overlap centrality or interbank DebtRank (2022Q4) "
                 "predict 2023Q1 deposit outflows beyond balance-sheet ratios?",
        result=result, verdict=verdict_a(a), preregistered=True,
        data=["fdic_financials_20221231", "fdic_financials_20230331", "fdic_financials_20181231",
              "fdic_financials_20190331", "fdic_failures_2023-01-01_2023-12-31", "study_a_features_20221231",
              "study_a_features_20181231"],
        params={"min_assets_musd": 1000, "price_impact_per_dollar": 1e-13, "run_share": 0.5,
                "merger_filter_abs_growth": 0.5},
        tables={"bank_sample": sample[keep], "failed_bank_ranks": a["failure_ranks"],
                "failed_banks_2023": a["failed_list"]},
        command="python scripts/run_bank_studies.py")
    print("STUDY A n =", a["main"]["n"])
    for h, v in tests.items():
        print(f"  {h} {v['feature']:24s} coef={v['coef']:+.5f} t={v['t']:+.2f} p1={v['p_one_sided']:.3f} "
              f"holm={v['p_holm']:.3f} dR2={v['delta_r2']:+.4f} supported={v['supported']}")
    print("  baseline R2", round(a["main"]["baseline"]["_r2"], 4))
    for nm, d in a["main"]["baseline"].items():
        if not nm.startswith("_"):
            print(f"     {nm:24s} coef={d['coef']:+.5f} t={d['t']:+.2f}")
    print("  placebo n =", a["placebo"]["n"], {h: (round(v['t'], 2), round(v['p_holm'], 3)) for h, v in a["placebo"]["tests"].items()})
    print("  uninsured-deposit outcome:", {h: (round(v['t'], 2), round(v['p_holm'], 3)) for h, v in a["uninsured_outcome"]["tests"].items()})
    print("  secondary M1 vs uninsured:", {k: round(v, 3) for k, v in a["secondary"]["m1_vs_uninsured"].items()})
    print("  spearman with outflow:", {k: round(v, 3) for k, v in a["secondary"]["spearman_with_outflow"].items()})
    print("  failures in sample:", a["failures"]["n_failed_in_sample"])
    print(a["failure_ranks"].to_string())
    print("  AUC:", {k: (round(v['auc'], 3), round(v['p_perm'], 4)) for k, v in a["failures"]["auc"].items()})

    b = study_b.run()
    write_experiment(
        "FCS-B-us-banks-2008", title="Did fire-sale vulnerability add to failure prediction in 2008-2011?",
        kind="historical-preregistered",
        question="Does GLT indirect vulnerability raise the out-of-sample AUC of a balance-sheet failure logit "
                 "(train 2007Q4 -> 2008-09 failures, test 2009Q4 -> 2010-11 failures)?",
        result=b | {"headline_metrics": {"auc_test_base": b["baseline"]["auc_test"],
                                         "auc_test_plus_n1": b["baseline_plus_N1"]["auc_test"],
                                         "auc_diff": b["B1"]["diff"]}},
        verdict="supported" if b["B1"]["supported"] else "not supported (B1)", preregistered=True,
        data=["fdic_financials_20071231", "fdic_financials_20091231", "fdic_failures_2008-01-01_2011-12-31",
              "study_b_features_20071231", "study_b_features_20091231"],
        params={"min_assets_musd": 100, "class_shocks": "fixed (pre-registered)"},
        command="python scripts/run_bank_studies.py")
    print("STUDY B", {k: v for k, v in b.items() if k not in ("baseline", "baseline_plus_N1")})
    print("   base", b["baseline"]["auc_train"], b["baseline"]["auc_test"])
    print("   +N1 ", b["baseline_plus_N1"]["auc_train"], b["baseline_plus_N1"]["auc_test"])
    print("   coefs +N1", {k: round(v, 3) for k, v in b["baseline_plus_N1"]["coef"].items()})
    ex = b["exploratory"]
    print("   EXPLORATORY", {k: (v["auc_test"] if isinstance(v, dict) and "auc_test" in v else v)
                            for k, v in ex.items() if k not in ("direct_vs_baseline", "N1_beyond_direct")})
    print("   direct vs base", {k: round(v, 4) for k, v in ex["direct_vs_baseline"].items()})
    print("   N1 beyond direct", {k: round(v, 4) for k, v in ex["N1_beyond_direct"].items()})


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    main()
