"""Run pre-registered study D (BIS network reconstruction) and its exploratory real-capital variant."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fcsim.research import study_d  # noqa: E402
from fcsim.research.common import write_experiment  # noqa: E402


def show(tag: str, res: dict) -> None:
    s = res["summary"]
    print(tag, "quarters", s["n_quarters"], s["first"], "->", s["last"])
    for k, v in s.items():
        if isinstance(v, dict):
            print("  ", k, v)


def main() -> None:
    main_res = study_d.run(real_capital=False)
    show("D (kappa=0.5)", main_res)
    s = main_res["summary"]
    sup = [k.split("_")[0] for k, v in s.items() if isinstance(v, dict) and v.get("supported")]
    write_experiment(
        "FCS-D-bis-reconstruction", title="How wrong are reconstructed interbank networks? (BIS CBS 2005-2026)",
        kind="historical-preregistered",
        question="With only each banking system's total interbank claims and liabilities, do maximum-entropy, "
                 "minimum-density and fitness reconstructions mis-state contagion relative to the true BIS network?",
        result={"summary": s, "headline_metrics": {
            "me_mean_defaults_bias": s["D1_ME_underestimates"]["block_bootstrap"]["mean"],
            "md_mean_defaults_bias": s["D2_MD_overestimates"]["block_bootstrap"]["mean"],
            "fe_minus_me_debtrank_mae": s["D3_FE_beats_ME"]["block_bootstrap"]["mean"],
            "me_share_spearman_ge_08": s["D4_ME_ranking"]["share_spearman_ge_0.8"]}},
        verdict=("supported: " + ", ".join(sup)) if sup else "none of D1-D4 supported", preregistered=True,
        data=["bis_cbs_claims_on_banks", "bis_cbs_capital", "bis_cbs_total_assets"],
        params={"kappa": 0.5, "fe_samples": 100, "lgd": 1.0}, tables={"quarters": main_res["table"]},
        command="python scripts/run_study_d.py")
    expl = study_d.run(real_capital=True)
    show("D exploratory (reported capital)", expl)
    write_experiment(
        "FCS-D-bis-reconstruction-real-capital", title="Reconstruction errors with reported banking-system capital",
        kind="historical-exploratory",
        question="Same as study D but with each banking system's reported capital (BIS, 2013Q4 on).",
        result={"summary": expl["summary"], "headline_metrics": {
            "me_mean_defaults_bias": expl["summary"]["D1_ME_underestimates"]["block_bootstrap"]["mean"]}},
        verdict="exploratory", preregistered=False,
        data=["bis_cbs_claims_on_banks", "bis_cbs_capital"], params={"capital": "reported (BIS K)"},
        tables={"quarters": expl["table"]}, command="python scripts/run_study_d.py")


if __name__ == "__main__":
    main()
