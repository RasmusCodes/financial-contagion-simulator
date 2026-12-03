"""Exchange rates for non-USD filers (USD per unit of currency on a date).

* ECB reference rates (data-api.ecb.europa.eu, EXR dataflow): currency per EUR and USD per EUR, crossed.
* Currencies the ECB does not publish (TWD): the convenience-translation rate that the company itself states in
  its annual report ("translated at the rate of NT$xx.xx to US$1.00"), read from the filing text.
"""
from __future__ import annotations

import io
import re

import pandas as pd

from . import http

ECB = ("https://data-api.ecb.europa.eu/service/data/EXR/D.{cur}.EUR.SP00.A?startPeriod={a}&endPeriod={b}"
       "&format=csvdata")


def ecb_per_eur(cur: str, date: str) -> float:
    d = pd.Timestamp(date)
    a = (d - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    raw = http.get(ECB.format(cur=cur, a=a, b=d.strftime("%Y-%m-%d")))
    df = pd.read_csv(io.BytesIO(raw))
    df = df.dropna(subset=["OBS_VALUE"]).sort_values("TIME_PERIOD")
    return float(df["OBS_VALUE"].iloc[-1])


def usd_per_unit(cur: str, date: str, filing_text: str | None = None) -> tuple[float, str]:
    cur = cur.upper()
    if cur == "USD":
        return 1.0, "identity"
    if cur == "EUR":
        return ecb_per_eur("USD", date), "ECB reference rate"
    if cur == "TWD":
        if filing_text:
            m = re.search(r"NT\$\s?(\d{2}\.\d{1,4})\s*(?:to|=|per)\s*US\$\s?1(?:\.00)?", filing_text)
            if m:
                return 1.0 / float(m.group(1)), "convenience translation rate stated in the filing"
        raise ValueError("TWD rate needs the filing text (convenience translation)")
    usd = ecb_per_eur("USD", date)
    other = ecb_per_eur(cur, date)
    return usd / other, "ECB reference rates (cross via EUR)"
