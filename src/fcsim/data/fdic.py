"""FDIC BankFind Suite API: Call Report financials and the failed-bank list.

Amounts in the API are in thousands of dollars; ``financials`` converts every amount to USD millions.
Raw responses are cached (fcsim.data.http) and the tidy CSV written to data/raw/fdic/ is recorded in the
manifest with its sha256.
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from . import http
from .provenance import RAW, record, write_csv_lf

API = "https://banks.data.fdic.gov/api"

ID_FIELDS = ["CERT", "REPDTE", "NAMEFULL", "RSSDHCR", "STALP"]
AMOUNT_FIELDS = [
    # size, capital, funding
    "ASSET", "EQ", "RBCT1J", "DEP", "DEPDOM", "DEPUNA", "BRO", "OTHBFHLB", "OTHBOR", "FFPUR", "REPOPUR", "FREPP",
    # liquid assets and interbank assets
    "CHBAL", "CHBALI", "CHUS", "FREPO",
    # securities: totals, accounting buckets, types
    "SC", "SCAA", "SCAF", "SCHA", "SCHF", "SCUST", "SCUS", "SCAGE", "SCMUNI", "SCMTGBK", "SCEQ", "TRADE",
    # securities maturity / repricing buckets
    "SCNM3LES", "SCNM3T12", "SCNM1T3", "SCNM3T5", "SCNM5T15", "SCNMOV15",
    "SCPT3LES", "SCPT3T12", "SCPT1T3", "SCPT3T5", "SCPT5T15", "SCPTOV15", "SCO3YLES", "SCOOV3Y",
    # loans by type and repricing bucket
    "LNLSGR", "LNRE", "LNRECONS", "LNRENRES", "LNREMULT", "LNRERES", "LNCI", "LNCON", "LNAG",
    "LNRS3LES", "LNRS3T12", "LNRS1T3", "LNRS3T5", "LNRS5T15", "LNRSOV15",
    "LNOT3LES", "LNOT3T12", "LNOT1T3", "LNOT3T5", "LNOT5T15", "LNOTOV15",
]
RATIO_FIELDS = ["RBC1AAJ"]


def financials(repdte: str, fields: list[str] | None = None, page: int = 10_000) -> pd.DataFrame:
    """All institutions filing for report date ``repdte`` (YYYYMMDD). Amounts -> USD millions."""
    fields = fields or ID_FIELDS + AMOUNT_FIELDS + RATIO_FIELDS
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        url = (f"{API}/financials?filters=REPDTE:{repdte}&fields={','.join(fields)}&limit={page}"
               f"&offset={offset}&sort_by=CERT&sort_order=ASC&format=json")
        js = json.loads(http.get(url).decode("utf-8"))
        total = js["meta"]["total"]
        batch = [r["data"] for r in js["data"]]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    df = pd.DataFrame(rows)
    for c in fields:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[fields].copy()
    for c in AMOUNT_FIELDS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce") / 1000.0
    for c in RATIO_FIELDS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["CERT"] = df["CERT"].astype(int)
    out = RAW / "fdic" / f"financials_{repdte}.csv"
    write_csv_lf(df, out)
    record(f"fdic_financials_{repdte}", out, source="fdic", url=f"{API}/financials?filters=REPDTE:{repdte}",
           notes=f"{len(df)} institutions; amounts in USD millions (API thousands / 1000)")
    return df


def failures(start: str, end: str) -> pd.DataFrame:
    """Failed institutions with FAILDATE in [start, end] (YYYY-MM-DD)."""
    flds = "NAME,CERT,FAILDATE,QBFASSET,QBFDEP,COST,RESTYPE,RESTYPE1,CITYST"
    url = (f'{API}/failures?filters=FAILDATE:["{start}" TO "{end}"]&fields={flds}&limit=10000'
           f"&sort_by=FAILDATE&sort_order=ASC&format=json")
    js = json.loads(http.get(url).decode("utf-8"))
    df = pd.DataFrame([r["data"] for r in js["data"]])
    if df.empty:
        return df
    df["FAILDATE"] = pd.to_datetime(df["FAILDATE"], format="%m/%d/%Y")
    for c in ("QBFASSET", "QBFDEP", "COST"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce") / 1000.0
    df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce").astype("Int64")
    out = RAW / "fdic" / f"failures_{start}_{end}.csv"
    write_csv_lf(df, out)
    record(f"fdic_failures_{start}_{end}", out, source="fdic", url=f"{API}/failures", notes=f"{len(df)} failures")
    return df


def load_financials(repdte: str) -> pd.DataFrame:
    p = RAW / "fdic" / f"financials_{repdte}.csv"
    return pd.read_csv(p) if p.exists() else financials(repdte)


def quarter_ends(start: dt.date, end: dt.date) -> list[str]:
    out = []
    for y in range(start.year, end.year + 1):
        for md in ("0331", "0630", "0930", "1231"):
            d = dt.date(y, int(md[:2]), int(md[2:]))
            if start <= d <= end:
                out.append(d.strftime("%Y%m%d"))
    return out
