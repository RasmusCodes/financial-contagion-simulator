"""US bank features for the pre-registered studies A and B, and the US bank network for the simulator.

All amounts in USD millions (fcsim.data.fdic converts the API's thousands). Feature definitions follow
docs/PREREGISTRATION.md exactly; where the pre-registration left a detail open, the choice is stated here
and repeated in its "Deviations / clarifications" section:

* GLT weights must sum to one, so a residual class "cash_other" (total assets minus the nine classes) is
  added with zero shock and zero price impact.
* The bank-by-bank similarity network of N2 has a zero diagonal (a bank is not its own neighbour).
* M1: a need left after cash, AFS and HTM securities is assumed met by borrowing at no further loss; selling
  any HTM security taints the portfolio, so the whole HTM unrealised loss is booked (ASC 320).
* N3: interbank liabilities (fed funds and repos purchased) are rescaled to sum to interbank assets, since
  much of both sides faces non-banks; the reconstruction needs equal totals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..graph.centrality import eigenvector_centrality
from ..models.debtrank import debtrank_centrality, leverage_matrix
from ..models.firesales import glt
from ..reconstruct import max_entropy
from . import treasury

BUCKETS = ["3LES", "3T12", "1T3", "3T5", "5T15", "OV15"]
# representative remaining maturity (years) of each Call Report repricing bucket
REP_MAT = {"3LES": 0.125, "3T12": 0.625, "1T3": 2.0, "3T5": 4.0, "5T15": 9.0, "OV15": 20.0}
# mortgages prepay: long mortgage buckets behave like ~7-year bonds (effective duration about 6)
MORT_MAT = {"3LES": 0.125, "3T12": 0.625, "1T3": 2.0, "3T5": 4.0, "5T15": 7.0, "OV15": 7.0}
CMO_MAT = {"SCO3YLES": 2.0, "SCOOV3Y": 6.0}

CLASSES = ["sec_treas_agency", "sec_mbs", "sec_muni", "sec_other", "ln_res", "ln_cre", "ln_constr", "ln_ci",
           "ln_other"]
CLASS_LABELS = {"sec_treas_agency": "Treasury and agency securities", "sec_mbs": "Mortgage-backed securities",
                "sec_muni": "Municipal securities", "sec_other": "Other securities", "ln_res": "1-4 family loans",
                "ln_cre": "CRE and multifamily loans", "ln_constr": "Construction loans", "ln_ci": "C&I loans",
                "ln_other": "Other loans", "cash_other": "Cash and other assets"}
PRICE_IMPACT_PER_MILLION = 1e-7   # 1e-13 per dollar sold (GLT): $10bn of sales move the price by 0.1%


def _num(df: pd.DataFrame, c: str) -> pd.Series:
    return pd.to_numeric(df[c], errors="coerce").fillna(0.0) if c in df.columns else pd.Series(0.0, index=df.index)


def bucket_returns(start: str, end: str) -> dict[str, dict[str, float]]:
    """Mark-to-market return of each repricing bucket from the rate change between two dates."""
    c0, c1 = treasury.curve_on(start), treasury.curve_on(end)
    return {
        "nonmortgage": {b: treasury.repricing_return(REP_MAT[b], c0, c1) for b in BUCKETS},
        "mortgage": {b: treasury.repricing_return(MORT_MAT[b], c0, c1) for b in BUCKETS},
        "cmo": {k: treasury.repricing_return(m, c0, c1) for k, m in CMO_MAT.items()},
        "curve_start": {"date": start, "mat": c0[0].tolist(), "yield": c0[1].tolist()},
        "curve_end": {"date": end, "mat": c1[0].tolist(), "yield": c1[1].tolist()},
    }


def class_holdings(df: pd.DataFrame) -> pd.DataFrame:
    """Nine asset classes (USD m, carrying values) plus the residual cash_other."""
    sc = _num(df, "SC")
    mbs = _num(df, "SCMTGBK")
    ta = (_num(df, "SCUS") - mbs).clip(lower=0)
    muni = _num(df, "SCMUNI")
    other_sec = (sc - mbs - ta - muni).clip(lower=0)
    res = _num(df, "LNRERES")
    cre = _num(df, "LNRENRES") + _num(df, "LNREMULT")
    con = _num(df, "LNRECONS")
    ci = _num(df, "LNCI")
    oth = (_num(df, "LNLSGR") - res - cre - con - ci).clip(lower=0)
    H = pd.DataFrame({"sec_treas_agency": ta, "sec_mbs": mbs, "sec_muni": muni, "sec_other": other_sec,
                      "ln_res": res, "ln_cre": cre, "ln_constr": con, "ln_ci": ci, "ln_other": oth}, index=df.index)
    H["cash_other"] = (_num(df, "ASSET") - H.sum(1)).clip(lower=0)
    return H


def class_shocks_from_buckets(df: pd.DataFrame, br: dict) -> dict[str, float]:
    """System-wide bucket-weighted returns: one common shock per asset class (GLT's F)."""
    def wavg(prefix, table):
        w = np.array([_num(df, prefix + b).sum() for b in BUCKETS])
        r = np.array([table[b] for b in BUCKETS])
        return float(w @ r / w.sum()) if w.sum() > 0 else 0.0

    f_nm = wavg("SCNM", br["nonmortgage"])
    w_pt = np.array([_num(df, "SCPT" + b).sum() for b in BUCKETS])
    r_pt = np.array([br["mortgage"][b] for b in BUCKETS])
    w_cmo = np.array([_num(df, k).sum() for k in CMO_MAT])
    r_cmo = np.array([br["cmo"][k] for k in CMO_MAT])
    f_mbs = float((w_pt @ r_pt + w_cmo @ r_cmo) / (w_pt.sum() + w_cmo.sum()))
    f_res = wavg("LNRS", br["mortgage"])
    f_oth = wavg("LNOT", br["nonmortgage"])
    return {"sec_treas_agency": f_nm, "sec_mbs": f_mbs, "sec_muni": f_nm, "sec_other": f_nm, "ln_res": f_res,
            "ln_cre": f_oth, "ln_constr": f_oth, "ln_ci": f_oth, "ln_other": f_oth, "cash_other": 0.0}


SHOCKS_2008 = {"sec_treas_agency": -0.01, "sec_mbs": -0.01, "sec_muni": -0.01, "sec_other": -0.01,
               "ln_res": -0.06, "ln_cre": -0.08, "ln_constr": -0.15, "ln_ci": -0.04, "ln_other": -0.02,
               "cash_other": 0.0}


def glt_features(df: pd.DataFrame, shocks: dict[str, float]) -> pd.DataFrame:
    H = class_holdings(df)
    a = _num(df, "ASSET").to_numpy()
    e = _num(df, "EQ").to_numpy()
    cols = list(H.columns)
    M = H.to_numpy() / np.where(a > 0, a, 1.0)[:, None]
    M = M / np.where(M.sum(1) > 0, M.sum(1), 1.0)[:, None]
    F = np.array([shocks[c] for c in cols])
    ell = np.array([0.0 if c == "cash_other" else PRICE_IMPACT_PER_MILLION for c in cols])
    res = glt(a, e, M, F, ell)
    return pd.DataFrame({"glt_direct_loss": res.direct_loss, "glt_spillover": res.spillover_loss,
                         "N1_glt_iv": res.indirect_vulnerability, "glt_systemicness": res.systemicness},
                        index=df.index), res


def overlap_centrality(df: pd.DataFrame) -> np.ndarray:
    H = class_holdings(df)[CLASSES].to_numpy()
    tot = H.sum(0)
    Mt = H / np.where(tot > 0, tot, 1.0)[None, :]
    W = Mt @ Mt.T
    np.fill_diagonal(W, 0.0)
    return eigenvector_centrality(W)


def interbank_debtrank(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    a = (_num(df, "CHUS") + _num(df, "FREPO")).to_numpy()
    liab = _num(df, "FREPP").to_numpy()
    if liab.sum() <= 0 or a.sum() <= 0:
        return np.zeros(len(df)), np.zeros((len(df), len(df)))
    liab = liab * a.sum() / liab.sum()
    X = max_entropy(a, liab, max_iter=2000, tol=1e-8)
    Lam = leverage_matrix(X, _num(df, "EQ").to_numpy())
    return debtrank_centrality(Lam), X


def run_fragility(df: pd.DataFrame, run_share: float = 0.5) -> pd.DataFrame:
    """M1: book equity after meeting a withdrawal of run_share x uninsured deposits (pre-registered)."""
    need = run_share * _num(df, "DEPUNA")
    cash = _num(df, "CHBAL")
    afs = _num(df, "SCAF")
    htm_fv = _num(df, "SCHF")
    htm_loss = (_num(df, "SCHA") - htm_fv).clip(lower=0)
    after_cash = (need - cash).clip(lower=0)
    after_afs = (after_cash - afs).clip(lower=0)
    sells_htm = after_afs > 0
    post_eq = _num(df, "EQ") - np.where(sells_htm, htm_loss, 0.0)
    ta = _num(df, "ASSET")
    return pd.DataFrame({"run_need": need, "sells_htm": sells_htm, "post_run_equity": post_eq,
                         "M1_run_fragility": -(post_eq / ta.where(ta > 0))}, index=df.index)


def baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    ta = _num(df, "ASSET")
    dep = _num(df, "DEP")
    unreal = (_num(df, "SCAA") - _num(df, "SCAF")) + (_num(df, "SCHA") - _num(df, "SCHF"))
    return pd.DataFrame({
        "log_assets": np.log(ta.where(ta > 0)),
        "uninsured_share": _num(df, "DEPUNA") / dep.where(dep > 0),
        "unrealized_sec_loss_ta": unreal / ta.where(ta > 0),
        "equity_ta": _num(df, "EQ") / ta.where(ta > 0),
        "cash_ta": _num(df, "CHBAL") / ta.where(ta > 0),
    }, index=df.index)


def study_a_features(df: pd.DataFrame, curve_start: str, curve_end: str, min_assets: float = 1000.0) -> dict:
    """Study A feature table (one row per bank) and the shock vector used."""
    d = df[_num(df, "ASSET") >= min_assets].copy().reset_index(drop=True)
    br = bucket_returns(curve_start, curve_end)
    shocks = class_shocks_from_buckets(d, br)
    feats = baseline_features(d)
    g, res = glt_features(d, shocks)
    feats = feats.join(g)
    feats["N2_overlap_centrality"] = overlap_centrality(d)
    n3, _ = interbank_debtrank(d)
    feats["N3_interbank_debtrank"] = n3
    feats = feats.join(run_fragility(d))
    feats.insert(0, "CERT", d["CERT"].astype(int).to_numpy())
    feats.insert(1, "NAME", d["NAMEFULL"].to_numpy())
    feats["ASSET"] = _num(d, "ASSET").to_numpy()
    feats["DEP"] = _num(d, "DEP").to_numpy()
    feats["DEPUNA"] = _num(d, "DEPUNA").to_numpy()
    return {"features": feats, "shocks": shocks, "bucket_returns": br,
            "aggregate_vulnerability": res.aggregate_vulnerability}


def study_b_features(df: pd.DataFrame, df_lag4: pd.DataFrame, min_assets: float = 100.0) -> pd.DataFrame:
    """Study B baseline B' and N1 with the fixed 2008-style class shocks."""
    d = df[_num(df, "ASSET") >= min_assets].copy().reset_index(drop=True)
    lag = df_lag4.set_index("CERT")["ASSET"]
    ln = _num(d, "LNLSGR")
    dep = _num(d, "DEP")
    ta = _num(d, "ASSET")
    prev = d["CERT"].map(lag).astype(float)
    feats = pd.DataFrame({
        "CERT": d["CERT"].astype(int), "NAME": d["NAMEFULL"],
        "log_assets": np.log(ta.where(ta > 0)),
        "equity_ta": _num(d, "EQ") / ta.where(ta > 0),
        "constr_loans": _num(d, "LNRECONS") / ln.where(ln > 0),
        "cre_mf_loans": (_num(d, "LNRENRES") + _num(d, "LNREMULT")) / ln.where(ln > 0),
        "brokered_share": _num(d, "BRO") / dep.where(dep > 0),
        "asset_growth_1y": ta / prev - 1.0,
    })
    g, _ = glt_features(d, SHOCKS_2008)
    feats["N1_glt_iv"] = g["N1_glt_iv"].to_numpy()
    feats["ASSET"] = ta.to_numpy()
    return feats
