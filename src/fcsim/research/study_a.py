"""Study A (pre-registered): did network position predict which US banks were hit in 2023?

Features from the 2022-12-31 Call Reports (fcsim.data.us_banks.study_a_features), outcomes from 2023-03-31
and the FDIC failed-bank list. Placebo: 2018-12-31 features -> 2019-03-31 deposit growth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import fdic
from ..data.provenance import PROCESSED
from . import stats

B = ["log_assets", "uninsured_share", "unrealized_sec_loss_ta", "equity_ta", "cash_ta"]
N = {"A1": "N1_glt_iv", "A2": "N2_overlap_centrality", "A3": "N3_interbank_debtrank"}
# direction in which each measure signals fragility (for failure ranks / AUC)
FRAGILE_SIGN = {"N1_glt_iv": 1, "N2_overlap_centrality": 1, "N3_interbank_debtrank": 1, "M1_run_fragility": 1,
                "uninsured_share": 1, "unrealized_sec_loss_ta": 1, "equity_ta": -1, "log_assets": 1, "cash_ta": -1}


def build_sample(feat_date: str, out_date: str) -> pd.DataFrame:
    f = pd.read_csv(PROCESSED / "us_banks" / f"study_a_{feat_date}.csv")
    o = fdic.load_financials(out_date)[["CERT", "DEP", "DEPUNA"]].rename(columns={"DEP": "DEP_out",
                                                                                "DEPUNA": "DEPUNA_out"})
    d = f.merge(o, on="CERT", how="left")
    # banks with non-positive equity have infinite leverage-based measures: treat as missing (pre-registered
    # missing-feature rule; see Deviations)
    num = d.select_dtypes("number").columns
    d[num] = d[num].replace([np.inf, -np.inf], np.nan)
    d["g"] = d["DEP_out"] / d["DEP"] - 1
    d["g_uninsured"] = np.where(d["DEPUNA"] > 0, d["DEPUNA_out"] / d["DEPUNA"] - 1, np.nan)
    d["filed_outcome"] = d["DEP_out"].notna()
    return d


def regressions(d: pd.DataFrame, outcome: str = "g") -> dict:
    s = d[d["filed_outcome"] & (d[outcome].abs() <= 0.5)].dropna(subset=B + list(N.values()) + [outcome])
    y = s[outcome].to_numpy()
    Xb, _, _ = stats.zscore(s[B].to_numpy())
    base = stats.ols(y, Xb, B)
    out = {"n": int(len(s)), "baseline": base.as_dict(), "tests": {}}
    for h, col in N.items():
        Xn, _, _ = stats.zscore(s[B + [col]].to_numpy())
        fit = stats.ols(y, Xn, B + [col])
        t = float(fit.t[-1])
        out["tests"][h] = {"feature": col, "coef": float(fit.coef[-1]), "se_hc3": float(fit.se[-1]), "t": t,
                           "p_one_sided": float(stats.st.t.cdf(t, fit.n - len(fit.coef))),
                           "delta_r2": fit.r2 - base.r2, "r2": fit.r2}
    holm = stats.holm({h: v["p_one_sided"] for h, v in out["tests"].items()})
    for h, v in out["tests"].items():
        v["p_holm"] = holm[h]
        v["supported"] = bool(v["p_holm"] < 0.05 and v["coef"] < 0)
    return out


def secondary(d: pd.DataFrame) -> dict:
    s = d[d["filed_outcome"] & (d["g"].abs() <= 0.5)].dropna(subset=["M1_run_fragility", "uninsured_share", "g"])
    y = -s["g"].to_numpy()
    comp = stats.bootstrap_spearman_diff(s["M1_run_fragility"].to_numpy(), s["uninsured_share"].to_numpy(), y,
                                         n_boot=2000, seed=0)
    single = {}
    for c in B + list(N.values()) + ["M1_run_fragility"]:
        ok = s[c].notna().to_numpy()
        single[c] = stats.spearman(s[c].to_numpy()[ok] * FRAGILE_SIGN.get(c, 1), y[ok])
    return {"m1_vs_uninsured": comp, "spearman_with_outflow": single, "n": int(len(s))}


def failure_ranks(d: pd.DataFrame, failures: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    failed = set(failures["CERT"].dropna().astype(int))
    d = d.copy()
    d["failed"] = d["CERT"].isin(failed)
    cols = B + list(N.values()) + ["M1_run_fragility"]
    rows = []
    for _, r in d[d["failed"]].iterrows():
        row = {"CERT": int(r["CERT"]), "NAME": r["NAME"], "ASSET": r["ASSET"]}
        for c in cols:
            v = d[c] * FRAGILE_SIGN.get(c, 1)
            row[c + "_pctile"] = float((v < r[c] * FRAGILE_SIGN.get(c, 1)).mean())
        rows.append(row)
    aucs = {}
    for c in cols:
        ok = d[c].notna()
        score = d.loc[ok, c].to_numpy() * FRAGILE_SIGN.get(c, 1)
        y = d.loc[ok, "failed"].to_numpy()
        aucs[c] = {"auc": stats.auc(y, score), "p_perm": stats.auc_permutation_p(y, score, n_perm=4000, seed=1)}
    return pd.DataFrame(rows), {"n_failed_in_sample": int(d["failed"].sum()), "auc": aucs}


def run() -> dict:
    main = build_sample("20221231", "20230331")
    placebo = build_sample("20181231", "20190331")
    fails = fdic.failures("2023-01-01", "2023-12-31")
    reg = regressions(main)
    reg_unins = regressions(main, "g_uninsured")
    reg_placebo = regressions(placebo)
    sec = secondary(main)
    ranks, aucs = failure_ranks(main, fails)
    return {"main": reg, "uninsured_outcome": reg_unins, "placebo": reg_placebo, "secondary": sec,
            "failures": aucs, "failure_ranks": ranks, "sample": main, "failed_list": fails}
