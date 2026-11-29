"""U.S. Treasury daily par yield curve (home.treasury.gov CSV, public domain)."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import http
from .provenance import RAW, record, write_csv_lf

URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
       "{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv")
TENORS = {"1 Mo": 1 / 12, "2 Mo": 2 / 12, "3 Mo": 0.25, "4 Mo": 4 / 12, "6 Mo": 0.5, "1 Yr": 1, "2 Yr": 2,
          "3 Yr": 3, "5 Yr": 5, "7 Yr": 7, "10 Yr": 10, "20 Yr": 20, "30 Yr": 30}


def par_curve_year(year: int) -> pd.DataFrame:
    url = URL.format(y=year)
    raw = http.get(url)
    df = pd.read_csv(io.BytesIO(raw))
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    out = RAW / "treasury" / f"par_curve_{year}.csv"
    write_csv_lf(df, out)
    record(f"treasury_par_{year}", out, source="treasury", url=url)
    return df.sort_values("Date")


def curve_on(date: str) -> tuple[np.ndarray, np.ndarray]:
    """Par yields (decimal) on the last business day on or before ``date`` (YYYY-MM-DD)."""
    d = pd.Timestamp(date)
    df = par_curve_year(d.year)
    df = df[df["Date"] <= d]
    if df.empty:
        df = par_curve_year(d.year - 1)
    row = df.iloc[-1]
    mats, ys = [], []
    for col, m in TENORS.items():
        if col in row and pd.notna(row[col]):
            mats.append(m)
            ys.append(float(row[col]) / 100.0)
    return np.array(mats), np.array(ys)


def par_bond_price(coupon: float, y: float, m: float) -> float:
    """Price per 1 face of a semiannual bond with annual coupon rate ``coupon`` and ``m`` years left."""
    n = max(int(round(m * 2)), 1)
    if m < 0.5:  # treat as a zero-coupon bill
        return (1 + coupon * m) / (1 + y * m)
    r = y / 2
    c = coupon / 2
    k = np.arange(1, n + 1)
    return float(np.sum(c / (1 + r) ** k) + 1 / (1 + r) ** n)


def repricing_return(m: float, curve0: tuple[np.ndarray, np.ndarray], curve1: tuple[np.ndarray, np.ndarray]) -> float:
    """Return over the period of a bond bought at par at the start (coupon = start yield at maturity m) and
    revalued at the end yield, ignoring the passage of time (a mark-to-market shock, not a holding return)."""
    y0 = float(np.interp(m, *curve0))
    y1 = float(np.interp(m, *curve1))
    return par_bond_price(y0, y1, m) - 1.0
