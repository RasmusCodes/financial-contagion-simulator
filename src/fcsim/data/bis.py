"""BIS consolidated banking statistics (CBS): the bilateral cross-border bank network.

Series (dataflow WS_CBS_PUB, key FREQ.L_MEASURE.L_REP_CTY.CBS_BANK_TYPE.CBS_BASIS.L_POSITION.L_INSTR.
REM_MATURITY.CURR_TYPE_BOOK.L_CP_SECTOR.L_CP_COUNTRY):

* claims  Q.S.<rep>.4B.U.C.A.A.TO1.B.<cp>  domestic banks of <rep>, guarantor (ultimate-risk) basis, total
  claims on the BANK sector of <cp>, all instruments, maturities and currencies; USD millions; 2005Q1 on.
* capital Q.S.<rep>.4B.F.K.A.A.TO1.A.5J   capital / equity of the reporting banking system.
* assets  Q.S.<rep>.4B.F.F.A.A.TO1.A.5J   total assets of the reporting banking system.

The network keeps the reporting countries as nodes (claims on non-reporting countries' banks are outside
the network) and X[i, j] = claims of country i's banks on banks resident in country j.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import http
from .provenance import RAW, record, write_csv_lf

BASE = "https://stats.bis.org/api/v1/data/WS_CBS_PUB/{key}/all?format=csv&startPeriod={start}"


def _fetch(key: str, start: str = "2005-Q1") -> pd.DataFrame:
    url = BASE.format(key=key, start=start)
    try:
        raw = http.get(url, timeout=300)
    except RuntimeError as e:
        if "404" in str(e):
            return pd.DataFrame()
        raise
    df = pd.read_csv(io.BytesIO(raw))
    keep = ["L_REP_CTY", "L_CP_COUNTRY", "L_CP_SECTOR", "L_POSITION", "TIME_PERIOD", "OBS_VALUE", "UNIT_MULT",
            "UNIT_MEASURE"]
    return df[[c for c in keep if c in df.columns]]


def fetch_all(start: str = "2005-Q1") -> dict[str, pd.DataFrame]:
    claims = _fetch("Q.S..4B.U.C.A.A.TO1.B.", start)
    capital = _fetch("Q.S..4B.F.K.A.A.TO1.A.5J", start)
    assets = _fetch("Q.S..4B.F.F.A.A.TO1.A.5J", start)
    out = {}
    for name, df in (("claims_on_banks", claims), ("capital", capital), ("total_assets", assets)):
        if not df.empty and "UNIT_MULT" in df.columns:
            mult = df["UNIT_MULT"].fillna(6).astype(int)
            df = df.assign(value_musd=df["OBS_VALUE"] * (10.0 ** (mult - 6)))
        p = RAW / "bis" / f"cbs_{name}.csv"
        write_csv_lf(df, p)
        record(f"bis_cbs_{name}", p, source="bis", url=BASE.format(key="...", start=start),
               notes=f"{len(df)} observations")
        out[name] = df
    return out


def load(name: str) -> pd.DataFrame:
    p = RAW / "bis" / f"cbs_{name}.csv"
    if not p.exists():
        fetch_all()
    return pd.read_csv(p)


def reporters_with_capital(period: str) -> list[str]:
    cap = load("capital")
    c = cap[(cap["TIME_PERIOD"] == period) & cap["value_musd"].notna() & (cap["value_musd"] > 0)]
    return sorted(c["L_REP_CTY"].unique())


def bilateral(period: str, nodes: list[str] | None = None) -> dict:
    """True bilateral claims matrix among reporting countries for one quarter, plus capital and assets."""
    cl = load("claims_on_banks")
    cl = cl[(cl["TIME_PERIOD"] == period) & cl["value_musd"].notna()]
    reps = sorted(cl["L_REP_CTY"].unique())
    nodes = nodes or [r for r in reps if r in set(cl["L_CP_COUNTRY"])]
    idx = {c: k for k, c in enumerate(nodes)}
    X = np.zeros((len(nodes), len(nodes)))
    sub = cl[cl["L_REP_CTY"].isin(idx) & cl["L_CP_COUNTRY"].isin(idx)]
    for r, c, v in sub[["L_REP_CTY", "L_CP_COUNTRY", "value_musd"]].itertuples(index=False):
        if r != c:
            X[idx[r], idx[c]] += max(float(v), 0.0)
    cap = load("capital")
    cap = cap[cap["TIME_PERIOD"] == period].set_index("L_REP_CTY")["value_musd"]
    ta = load("total_assets")
    ta = ta[ta["TIME_PERIOD"] == period].set_index("L_REP_CTY")["value_musd"]
    return {"period": period, "nodes": nodes, "X": X,
            "capital": np.array([float(cap.get(c, np.nan)) for c in nodes]),
            "total_assets": np.array([float(ta.get(c, np.nan)) for c in nodes])}


def periods() -> list[str]:
    cl = load("claims_on_banks")
    return sorted(cl["TIME_PERIOD"].unique())
