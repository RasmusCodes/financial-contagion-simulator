"""Supply-chain event data for Study C (licensed WRDS inputs stay in data/wrds/, never published).

* Bankruptcy filings: SEC 8-K filings that report Item 1.03 (Bankruptcy or Receivership), found with EDGAR
  full-text search and kept only when the filing's own item list contains 1.03.
* Customer links: WRDS "Supply Chain with IDs" (wrdsapps.seglink) - Compustat customer segments with the
  customer's gvkey; sales to the customer (salecs, USD m) and the supplier's fiscal year end (srcdate).
* Supplier sales (comp.funda), CIKs (comp.company), CRSP/Compustat links (crsp.ccmxpf_lnkhist), CRSP daily
  returns (crsp.dsf) and the value-weighted market return (crsp.dsi).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import http, wrds
from .provenance import PROCESSED, record, write_csv_lf

FTS = ("https://efts.sec.gov/LATEST/search-index?q=%22Item%201.03%22&forms=8-K&dateRange=custom"
       "&startdt={a}&enddt={b}&from={k}")
EVENT_START, EVENT_END = "2004-08-23", "2024-11-29"


def bankruptcy_filings(start: str = EVENT_START, end: str = EVENT_END) -> pd.DataFrame:
    rows = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        for a, b in ((f"{y}-01-01", f"{y}-06-30"), (f"{y}-07-01", f"{y}-12-31")):
            a, b = max(a, start), min(b, end)
            if a > b:
                continue
            k = 0
            while True:
                js = json.loads(http.get(FTS.format(a=a, b=b, k=k)))
                hits = js["hits"]["hits"]
                for h in hits:
                    s = h["_source"]
                    if "1.03" not in (s.get("items") or []):
                        continue
                    for cik in s.get("ciks") or []:
                        rows.append({"cik": int(cik), "file_date": s["file_date"], "form": s.get("form"),
                                     "adsh": s.get("adsh"), "name": (s.get("display_names") or [""])[0]})
                k += len(hits)
                total = js["hits"]["total"]["value"]
                if not hits or k >= total or k >= 10_000:
                    break
    df = pd.DataFrame(rows).drop_duplicates(["cik", "adsh"]).sort_values(["cik", "file_date"])
    # episodes: first Item 1.03 filing; later ones within 365 days belong to the same case
    keep, last = [], {}
    for r in df.itertuples(index=False):
        d = pd.Timestamp(r.file_date)
        if r.cik in last and (d - last[r.cik]).days <= 365:
            continue
        last[r.cik] = d
        keep.append(r._asdict())
    ev = pd.DataFrame(keep)
    p = PROCESSED / "supplychain" / "bankruptcy_8k_item103.csv"
    write_csv_lf(ev, p)
    record("sec_8k_item103", p, source="sec", url=FTS.split("?")[0], kind="derived",
           notes=f"{len(ev)} bankruptcy episodes (8-K Item 1.03), {start}..{end}")
    return ev


def pull_wrds() -> dict[str, pd.DataFrame]:
    eng = wrds.engine()
    seg = wrds.pull("seglink", """select gvkey, cgvkey, cnms, cconm, conm, srcdate, salecs, stic, ctic
                                  from wrdsapps.seglink where srcdate >= '2002-01-01'""", eng)
    comp = wrds.pull("comp_company", """select gvkey, conm, cik, dldte, dlrsn, sic from comp.company
                                        where gvkey in (select gvkey from wrdsapps.seglink
                                                        union select cgvkey from wrdsapps.seglink)""", eng)
    funda = wrds.pull("comp_funda_sales", """select gvkey, datadate, fyear, sale from comp.funda
                                             where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C'
                                             and datadate >= '2002-01-01'
                                             and gvkey in (select gvkey from wrdsapps.seglink)""", eng)
    ccm = wrds.pull("ccm_link", """select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt
                                   from crsp.ccmxpf_lnkhist where linktype in ('LU','LC') and linkprim in ('P','C')
                                   and gvkey in (select gvkey from wrdsapps.seglink)""", eng)
    dsi = wrds.pull("crsp_dsi", "select date, vwretd from crsp.dsi where date >= '2003-01-01'", eng)
    return {"seglink": seg, "company": comp, "funda": funda, "ccm": ccm, "dsi": dsi}


def build_events(bk: pd.DataFrame, w: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Supplier-customer pairs around each customer bankruptcy (rules: docs/PREREGISTRATION.md, item 16)."""
    comp = w["company"].copy()
    comp["cik"] = pd.to_numeric(comp["cik"], errors="coerce")
    cik_of = comp.dropna(subset=["cik"]).set_index("gvkey")["cik"].astype(int)
    seg = w["seglink"].copy()
    seg["srcdate"] = pd.to_datetime(seg["srcdate"])
    seg["ccik"] = seg["cgvkey"].map(cik_of)
    bk = bk.copy()
    bk["file_date"] = pd.to_datetime(bk["file_date"])
    funda = w["funda"].copy()
    funda["datadate"] = pd.to_datetime(funda["datadate"])
    fy_by = {g: d.sort_values("datadate") for g, d in funda.groupby("gvkey")}
    rows = []
    for b in bk.itertuples(index=False):
        cust = seg[seg["ccik"] == b.cik]
        if cust.empty:
            continue
        for sup, d in cust.groupby("gvkey"):
            if sup in set(cust["cgvkey"]):
                continue
            f = fy_by.get(sup)
            if f is None:
                continue
            prior = f[f["datadate"] < b.file_date]
            if prior.empty:
                continue
            fy = prior.iloc[-1]
            if (b.file_date - fy["datadate"]).days > 456:
                continue
            match = d[(d["srcdate"] - fy["datadate"]).abs().dt.days <= 7]
            if match.empty:
                continue
            m = match.iloc[0]
            sales = float(fy["sale"]) if pd.notna(fy["sale"]) else np.nan
            amt = float(m["salecs"]) if pd.notna(m["salecs"]) else np.nan
            rows.append({"event_cik": b.cik, "event_date": b.file_date, "event_name": b.name,
                         "customer_gvkey": m["cgvkey"], "supplier_gvkey": sup, "srcdate": m["srcdate"],
                         "sales_to_customer": amt, "supplier_sales": sales,
                         "dependence": amt / sales if (sales and sales > 0 and np.isfinite(amt)) else np.nan})
    return pd.DataFrame(rows)


def attach_permno(ev: pd.DataFrame, ccm: pd.DataFrame) -> pd.DataFrame:
    c = ccm.copy()
    c["linkdt"] = pd.to_datetime(c["linkdt"])
    c["linkenddt"] = pd.to_datetime(c["linkenddt"]).fillna(pd.Timestamp("2099-12-31"))
    out = []
    for r in ev.itertuples(index=False):
        m = c[(c["gvkey"] == r.supplier_gvkey) & (c["linkdt"] <= r.event_date) & (c["linkenddt"] >= r.event_date)]
        if m.empty:
            continue
        m = m.sort_values("linkprim")  # 'C' before 'P' alphabetically; prefer primary below
        prim = m[m["linkprim"] == "P"]
        permno = int((prim if not prim.empty else m).iloc[0]["permno"])
        out.append(r._asdict() | {"permno": permno})
    return pd.DataFrame(out)


def pull_returns(permnos: list[int]) -> pd.DataFrame:
    ids = ",".join(str(int(p)) for p in sorted(set(permnos)))
    return wrds.pull("crsp_dsf_suppliers", f"""select permno, date, ret from crsp.dsf
                                               where permno in ({ids}) and date >= '2003-01-01'""")


def event_cars(ev: pd.DataFrame, dsf: pd.DataFrame, dsi: pd.DataFrame, shift_days: int = 0) -> pd.DataFrame:
    """Market-adjusted CARs; day 0 = first trading day on/after the event date (shifted by shift_days
    trading days for the placebo)."""
    mkt = dsi.copy()
    mkt["date"] = pd.to_datetime(mkt["date"])
    mkt = mkt.set_index("date")["vwretd"].sort_index()
    days = mkt.index
    r = dsf.copy()
    r["date"] = pd.to_datetime(r["date"])
    r["ret"] = pd.to_numeric(r["ret"], errors="coerce")
    by = {p: d.set_index("date")["ret"].sort_index() for p, d in r.groupby("permno")}
    out = []
    for e in ev.itertuples(index=False):
        k0 = days.searchsorted(e.event_date) + shift_days
        if k0 - 250 < 0 or k0 + 20 >= len(days):
            continue
        s = by.get(e.permno)
        if s is None or s.index.min() > days[k0 - 250] or s.index.max() < days[k0 + 20]:
            continue
        win = days[k0 - 10:k0 + 11]
        ar = (s.reindex(win) - mkt.reindex(win)).fillna(0.0).to_numpy()
        out.append(e._asdict() | {"day0": days[k0], "car_m1_p1": float(ar[9:12].sum()),
                                  "car_m10_p10": float(ar.sum())})
    return pd.DataFrame(out)
