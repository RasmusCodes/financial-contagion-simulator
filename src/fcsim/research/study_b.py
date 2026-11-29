"""Study B (pre-registered, secondary): failures of 2008-2011 - does fire-sale vulnerability add to a balance-
sheet logit out of sample? Train on 2007-12-31 features (failures 2008-2009), test on 2009-12-31 features
(failures 2010-2011)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import fdic
from ..data.provenance import PROCESSED
from . import stats

BASE = ["log_assets", "equity_ta", "constr_loans", "cre_mf_loans", "brokered_share", "asset_growth_1y"]


def _label(feat_date: str, start: str, end: str, failures: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_csv(PROCESSED / "us_banks" / f"study_b_{feat_date}.csv")
    fl = failures[(failures["FAILDATE"] >= start) & (failures["FAILDATE"] <= end)]
    f["failed"] = f["CERT"].isin(set(fl["CERT"].dropna().astype(int)))
    f = f.replace([np.inf, -np.inf], np.nan).dropna(subset=BASE + ["N1_glt_iv"])
    return f


def run() -> dict:
    fails = fdic.failures("2008-01-01", "2011-12-31")
    tr = _label("20071231", "2008-01-01", "2009-12-31", fails)
    te = _label("20091231", "2010-01-01", "2011-12-31", fails)
    # winsorise extreme ratios at the train sample's 1st/99th percentiles (fixed before looking at test)
    lims = {c: (tr[c].quantile(0.01), tr[c].quantile(0.99)) for c in BASE + ["N1_glt_iv"]}
    for df in (tr, te):
        for c, (lo, hi) in lims.items():
            df[c] = df[c].clip(lo, hi)
    out = {"n_train": int(len(tr)), "fail_train": int(tr["failed"].sum()), "n_test": int(len(te)),
           "fail_test": int(te["failed"].sum())}
    scores = {}
    for name, cols in (("baseline", BASE), ("baseline_plus_N1", BASE + ["N1_glt_iv"])):
        Xtr, m, s = stats.zscore(tr[cols].to_numpy())
        b = stats.logit(tr["failed"].to_numpy(), Xtr, ridge=1e-6)
        Xte, _, _ = stats.zscore(te[cols].to_numpy(), m, s)
        scores[name] = stats.logit_predict(b, Xte)
        out[name] = {"coef": dict(zip(["const"] + cols, map(float, b))),
                     "auc_train": stats.auc(tr["failed"].to_numpy(), stats.logit_predict(b, Xtr)),
                     "auc_test": stats.auc(te["failed"].to_numpy(), scores[name])}
    comp = stats.bootstrap_auc_diff(te["failed"].to_numpy(), scores["baseline_plus_N1"], scores["baseline"],
                                    n_boot=2000, seed=0)
    out["B1"] = comp | {"supported": bool(comp["p_one_sided_le0"] < 0.05 and comp["diff"] > 0)}
    out["n1_alone_auc_test"] = stats.auc(te["failed"].to_numpy(), te["N1_glt_iv"].to_numpy())
    out["exploratory"] = exploratory(tr, te, lims)
    return out


def _direct_loss(feat_date: str) -> pd.Series:
    """GLT direct loss / equity: own loan-book losses relative to capital under the same class shocks."""
    from ..data import us_banks
    df = fdic.load_financials(feat_date)
    df = df[pd.to_numeric(df["ASSET"], errors="coerce") >= 100.0].reset_index(drop=True)
    g, _ = us_banks.glt_features(df, us_banks.SHOCKS_2008)
    eq = pd.to_numeric(df["EQ"], errors="coerce")
    s = pd.Series((g["glt_direct_loss"] / eq.where(eq > 0)).to_numpy(), index=df["CERT"].astype(int).to_numpy())
    return s.replace([np.inf, -np.inf], np.nan)


def exploratory(tr: pd.DataFrame, te: pd.DataFrame, lims: dict) -> dict:
    """NOT pre-registered (added after seeing B1): is the gain from the network spillover or from the
    non-linear loss-to-capital form? Compare N1 with the direct-loss ratio (no spillover at all)."""
    tr = tr.copy()
    te = te.copy()
    tr["direct_loss_equity"] = tr["CERT"].map(_direct_loss("20071231"))
    te["direct_loss_equity"] = te["CERT"].map(_direct_loss("20091231"))
    tr = tr.dropna(subset=["direct_loss_equity"])
    te = te.dropna(subset=["direct_loss_equity"])
    lo, hi = tr["direct_loss_equity"].quantile(0.01), tr["direct_loss_equity"].quantile(0.99)
    tr["direct_loss_equity"] = tr["direct_loss_equity"].clip(lo, hi)
    te["direct_loss_equity"] = te["direct_loss_equity"].clip(lo, hi)
    res = {"note": "exploratory, not pre-registered", "n_test": int(len(te))}
    scores = {}
    for name, cols in (("baseline", BASE), ("baseline_plus_direct", BASE + ["direct_loss_equity"]),
                       ("baseline_plus_N1", BASE + ["N1_glt_iv"]),
                       ("baseline_plus_direct_plus_N1", BASE + ["direct_loss_equity", "N1_glt_iv"])):
        Xtr, m, s = stats.zscore(tr[cols].to_numpy())
        b = stats.logit(tr["failed"].to_numpy(), Xtr, ridge=1e-6)
        Xte, _, _ = stats.zscore(te[cols].to_numpy(), m, s)
        scores[name] = stats.logit_predict(b, Xte)
        res[name] = {"auc_test": stats.auc(te["failed"].to_numpy(), scores[name])}
    y = te["failed"].to_numpy()
    res["direct_vs_baseline"] = stats.bootstrap_auc_diff(y, scores["baseline_plus_direct"], scores["baseline"],
                                                         n_boot=1000, seed=1)
    res["N1_beyond_direct"] = stats.bootstrap_auc_diff(y, scores["baseline_plus_direct_plus_N1"],
                                                       scores["baseline_plus_direct"], n_boot=1000, seed=2)
    res["corr_N1_direct_test"] = float(stats.spearman(te["N1_glt_iv"].to_numpy(), te["direct_loss_equity"].to_numpy()))
    return res
