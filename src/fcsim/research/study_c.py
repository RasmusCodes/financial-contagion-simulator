"""Study C (pre-registered): do suppliers lose value when a major customer files for bankruptcy, and does the
loss grow with dependence on that customer? Event study on Compustat customer segments (WRDS) around 8-K
Item 1.03 filings, 2004-2024. Only aggregates leave this machine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import supplychain as sc
from ..data.provenance import PROCESSED
from . import stats


def _tests(df: pd.DataFrame) -> dict:
    out = {"n_pairs": int(len(df)), "n_events": int(df["event_cik"].nunique()),
           "n_suppliers": int(df["supplier_gvkey"].nunique())}
    g = df["event_cik"].to_numpy()
    for col in ("car_m1_p1", "car_m10_p10"):
        y = df[col].to_numpy()
        fit = stats.ols(y, np.zeros((len(y), 0)), [], cov="cluster", groups=g)
        t = float(fit.t[0])
        out[col] = {"mean": float(fit.coef[0]), "se_cluster": float(fit.se[0]), "t": t,
                    "p_one_sided_lt0": float(stats.st.t.cdf(t, df["event_cik"].nunique() - 1)),
                    "median": float(np.median(y)), "share_negative": float((y < 0).mean())}
    d = df.dropna(subset=["dependence"])
    d = d[(d["dependence"] > 0) & (d["dependence"] <= 1)]
    if len(d) > 10:
        fit = stats.ols(d["car_m1_p1"].to_numpy(), d["dependence"].to_numpy(), ["dependence"], cov="cluster",
                        groups=d["event_cik"].to_numpy())
        t = float(fit.t[1])
        out["C2_slope"] = {"n": int(len(d)), "slope": float(fit.coef[1]), "se_cluster": float(fit.se[1]), "t": t,
                           "p_one_sided_lt0": float(stats.st.t.cdf(t, d["event_cik"].nunique() - 1)),
                           "mean_dependence": float(d["dependence"].mean()),
                           "median_dependence": float(d["dependence"].median())}
    return out


def run() -> dict:
    bk = sc.bankruptcy_filings()
    w = sc.pull_wrds()
    ev = sc.build_events(bk, w)
    ev = sc.attach_permno(ev, w["ccm"])
    dsf = sc.pull_returns(ev["permno"].tolist())
    cars = sc.event_cars(ev, dsf, w["dsi"])
    placebo = sc.event_cars(ev, dsf, w["dsi"], shift_days=-250)
    main = _tests(cars)
    pl = _tests(placebo)
    pvals = {"C1": main["car_m1_p1"]["p_one_sided_lt0"]}
    if "C2_slope" in main:
        pvals["C2"] = main["C2_slope"]["p_one_sided_lt0"]
    holm = stats.holm(pvals)
    main["C1"] = {"p_holm": holm["C1"], "supported": bool(holm["C1"] < 0.05 and main["car_m1_p1"]["mean"] < 0)}
    if "C2" in holm:
        main["C2"] = {"p_holm": holm["C2"], "supported": bool(holm["C2"] < 0.05 and main["C2_slope"]["slope"] < 0)}
    # hand-check sample of links (local only: licensed names)
    seg = w["seglink"]
    sample = seg.sample(50, random_state=20261129)[["cnms", "cconm", "conm"]]
    priv = PROCESSED / "private"
    priv.mkdir(parents=True, exist_ok=True)
    sample.to_csv(priv / "seglink_handcheck_sample.csv", index=False)
    # dependence buckets (aggregates only)
    b = cars.dropna(subset=["dependence"]).copy()
    buckets = None
    if len(b):
        b["bucket"] = pd.cut(b["dependence"], [0, 0.1, 0.2, 0.3, 1.0], labels=["<10%", "10-20%", "20-30%", ">30%"])
        buckets = b.groupby("bucket", observed=True)["car_m1_p1"].agg(["count", "mean", "median"]).reset_index()
    by_year = cars.assign(year=pd.to_datetime(cars["event_date"]).dt.year).groupby("year").agg(
        pairs=("car_m1_p1", "size"), mean_car=("car_m1_p1", "mean")).reset_index()
    return {"main": main, "placebo": pl, "n_bankruptcy_episodes": int(len(bk)),
            "n_events_with_suppliers": int(ev["event_cik"].nunique()) if len(ev) else 0,
            "buckets": buckets, "by_year": by_year, "cars": cars}
