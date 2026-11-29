"""SEC EDGAR: filings, XBRL financial facts and relationship evidence from annual reports.

Every request goes through fcsim.data.http, which sends the SEC_USER_AGENT environment variable to sec.gov
hosts (SEC's fair-access policy asks automated clients to declare a contact) and caches responses.

Evidence extraction from a 10-K / 20-F:
* XBRL facts tagged us-gaap:ConcentrationRiskPercentage1 whose context names a customer through the
  MajorCustomersAxis (e.g. ``swks:AppleIncMember`` or ``us-gaap:CustomerAMember``) - the structured form of
  "Customer X accounted for 22% of revenue".
* Sentences of the filing text that mention another entity of the universe next to relationship words
  (customer, supplier, foundry, sole source, agreement, lease, credit facility, ...). They are candidates
  only: a relationship enters a network after review, with the verbatim sentence as its quote.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from . import http
from .provenance import RAW, record, write_text_lf

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUB_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
ARCH_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


def ticker_map() -> dict[str, int]:
    js = http.get_json(TICKERS_URL)
    out = {v["ticker"].upper(): int(v["cik_str"]) for v in js.values()}
    p = RAW / "sec" / "company_tickers.json"
    write_text_lf(p, json.dumps(js))
    record("sec_company_tickers", p, source="sec", url=TICKERS_URL)
    return out


def submissions(cik: int) -> dict:
    js = http.get_json(SUB_URL.format(cik=cik))
    return js


def recent_filings(cik: int, forms: tuple[str, ...]) -> list[dict]:
    js = submissions(cik)
    r = js["filings"]["recent"]
    out = []
    for i in range(len(r["accessionNumber"])):
        if r["form"][i] in forms:
            out.append({"form": r["form"][i], "accession": r["accessionNumber"][i], "filingDate": r["filingDate"][i],
                        "reportDate": r["reportDate"][i], "primaryDocument": r["primaryDocument"][i],
                        "items": r.get("items", [""] * len(r["form"]))[i]})
    return out


def latest_annual(cik: int) -> dict | None:
    fl = recent_filings(cik, ("10-K", "20-F", "40-F", "10-K/A", "20-F/A"))
    fl = [f for f in fl if not f["form"].endswith("/A")] or fl
    return fl[0] if fl else None


def document(cik: int, accession: str, doc: str) -> bytes:
    return http.get(ARCH_URL.format(cik=cik, acc=accession.replace("-", ""), doc=doc), timeout=120)


def doc_url(cik: int, accession: str, doc: str) -> str:
    return ARCH_URL.format(cik=cik, acc=accession.replace("-", ""), doc=doc)


def companyfacts(cik: int) -> dict:
    return http.get_json(FACTS_URL.format(cik=cik), timeout=120)


# ----------------------------------------------------------------------------- financial facts
TAGS = {
    "total_assets": [("us-gaap", "Assets"), ("ifrs-full", "Assets")],
    "equity": [("us-gaap", "StockholdersEquity"),
               ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
               ("ifrs-full", "EquityAttributableToOwnersOfParent"), ("ifrs-full", "Equity")],
    "revenue": [("us-gaap", "Revenues"), ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
                ("us-gaap", "SalesRevenueNet"), ("ifrs-full", "Revenue")],
    "cost_of_revenue": [("us-gaap", "CostOfRevenue"), ("us-gaap", "CostOfGoodsAndServicesSold"),
                        ("ifrs-full", "CostOfSales")],
    "operating_income": [("us-gaap", "OperatingIncomeLoss"), ("ifrs-full", "ProfitLossFromOperatingActivities")],
    "cash": [("us-gaap", "CashAndCashEquivalentsAtCarryingValue"), ("ifrs-full", "CashAndCashEquivalents")],
    "short_term_investments": [("us-gaap", "ShortTermInvestments"), ("us-gaap", "MarketableSecuritiesCurrent"),
                               ("us-gaap", "AvailableForSaleSecuritiesDebtSecuritiesCurrent")],
    "long_term_debt": [("us-gaap", "LongTermDebtNoncurrent"), ("us-gaap", "LongTermDebt"),
                       ("ifrs-full", "NoncurrentPortionOfNoncurrentBorrowings")],
    "current_debt": [("us-gaap", "LongTermDebtCurrent"), ("us-gaap", "DebtCurrent"),
                     ("us-gaap", "ShortTermBorrowings"), ("ifrs-full", "CurrentBorrowings")],
    "inventory": [("us-gaap", "InventoryNet"), ("ifrs-full", "Inventories")],
    "receivables": [("us-gaap", "AccountsReceivableNetCurrent"), ("ifrs-full", "TradeAndOtherCurrentReceivables")],
    "current_liabilities": [("us-gaap", "LiabilitiesCurrent"), ("ifrs-full", "CurrentLiabilities")],
}
FLOW = {"revenue", "cost_of_revenue", "operating_income"}


def latest_fact(facts: dict, key: str) -> dict | None:
    """Most recent annual (FY, 10-K/20-F/40-F) value of the first available tag, in USD.

    Flows take full-year values (duration about one year); stocks take the latest annual balance.
    Non-USD reporters (some 20-F filers) return their reporting currency and are flagged.
    """
    best = None
    for ns, tag in TAGS[key]:
        node = facts.get("facts", {}).get(ns, {}).get(tag)
        if not node:
            continue
        for unit, vals in node.get("units", {}).items():
            for v in vals:
                if v.get("form") not in ("10-K", "20-F", "40-F") or v.get("fp") not in ("FY", None):
                    continue
                if key in FLOW:
                    st = v.get("start")
                    if not st:
                        continue
                    days = (_d(v["end"]) - _d(st))
                    if not 330 <= days <= 400:
                        continue
                cand = {"value": float(v["val"]), "end": v["end"], "unit": unit, "tag": f"{ns}:{tag}",
                        "accession": v.get("accn"), "form": v.get("form"), "filed": v.get("filed")}
                if best is None or (cand["end"], cand["filed"] or "") > (best["end"], best["filed"] or ""):
                    best = cand
        if best is not None:
            break
    return best


def _d(s: str) -> int:
    import datetime as dt
    return dt.date.fromisoformat(s).toordinal()


# ----------------------------------------------------------------------------- iXBRL concentration facts
CTX_RE = re.compile(r"<xbrli:context\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</xbrli:context>", re.S | re.I)
MEM_RE = re.compile(r"<xbrldi:explicitMember\b[^>]*dimension=\"([^\"]+)\"[^>]*>\s*([^<\s]+)\s*</xbrldi:explicitMember>",
                    re.S | re.I)
END_RE = re.compile(r"<xbrli:(?:endDate|instant)>\s*([0-9-]+)\s*</xbrli:", re.I)
NF_RE = re.compile(r"<ix:nonFraction\b([^>]*)>(.*?)</ix:nonFraction>", re.S | re.I)
ATTR_RE = re.compile(r"(\w[\w:.-]*)=\"([^\"]*)\"")


def ixbrl_concentrations(raw: bytes) -> list[dict]:
    """ConcentrationRiskPercentage1 facts with their customer / benchmark / risk-type members."""
    t = raw.decode("utf-8", errors="ignore")
    ctx = {}
    for cid, body in CTX_RE.findall(t):
        dims = {d.split(":")[-1]: m for d, m in MEM_RE.findall(body)}
        end = END_RE.findall(body)
        ctx[cid] = {"dims": dims, "end": end[-1] if end else ""}
    out = []
    for attrs, inner in NF_RE.findall(t):
        a = dict(ATTR_RE.findall(attrs))
        if a.get("name", "").split(":")[-1] != "ConcentrationRiskPercentage1":
            continue
        c = ctx.get(a.get("contextRef", ""), {"dims": {}, "end": ""})
        txt = re.sub(r"<[^>]+>", "", inner).strip().replace(",", "")
        try:
            val = float(txt) if txt not in ("", "-", "—") else 0.0
        except ValueError:
            continue
        scale = int(a.get("scale", "0") or 0)
        val = val * (10.0 ** scale)
        if a.get("sign") == "-":
            val = -val
        out.append({"value": val, "end": c["end"], "customer": c["dims"].get("MajorCustomersAxis", ""),
                    "benchmark": c["dims"].get("ConcentrationRiskByBenchmarkAxis", ""),
                    "risk_type": c["dims"].get("ConcentrationRiskByTypeAxis", ""),
                    "other_dims": {k: v for k, v in c["dims"].items() if k not in
                                   ("MajorCustomersAxis", "ConcentrationRiskByBenchmarkAxis",
                                    "ConcentrationRiskByTypeAxis")}})
    return out


# ----------------------------------------------------------------------------- text and candidate sentences
class _Text(HTMLParser):
    BLOCK = {"p", "div", "br", "tr", "li", "td", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("script", "style", "ix:header"):
            self.skip += 1
        elif t in self.BLOCK:
            self.parts.append("\n")
        if t == "td":
            self.parts.append(" ")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style", "ix:header"):
            self.skip = max(0, self.skip - 1)
        elif t in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(raw: bytes) -> str:
    p = _Text()
    p.feed(raw.decode("utf-8", errors="ignore"))
    t = html.unescape("".join(p.parts)).replace("\xa0", " ")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t


SENT_RE = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\"'])")
REL_WORDS = re.compile(
    r"\b(customers?|accounted for|% of (?:our )?(?:total |net )?(?:revenue|revenues|sales)|"
    r"suppl(?:ier|iers|y|ied|ies)|foundr(?:y|ies)|manufactur(?:e|es|ed|ing|er|ers)|sole source|single source|"
    r"rel(?:y|ies|iance) (?:on|upon)|depend(?:s|ent|ence)? (?:on|upon)|agreement|contract(?:s|ed)?|lease[sd]?|"
    r"lender|credit (?:agreement|facility)|administrative agent|lead arranger|invest(?:ed|ment)|stake|warrant|"
    r"purchase(?:s|d)? (?:from|of)|offtake|power purchase)\b", re.I)


def sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if len(para) < 30:
            continue
        for s in SENT_RE.split(para):
            s = s.strip()
            if 40 <= len(s) <= 1200:
                out.append(s)
    return out


@dataclass
class Alias:
    entity: str
    pattern: re.Pattern


def alias_patterns(universe: list[dict]) -> list[Alias]:
    out = []
    for e in universe:
        eid = e.get("ticker") or e["id"]
        for a in e.get("aliases", []):
            out.append(Alias(eid, re.compile(r"(?<![\w-])" + re.escape(a) + r"(?![\w-])")))
    return out


def candidate_sentences(text: str, self_id: str, aliases: list[Alias], max_per_entity: int = 6) -> list[dict]:
    found: dict[str, list[str]] = {}
    for s in sentences(text):
        if not REL_WORDS.search(s):
            continue
        hits = {a.entity for a in aliases if a.entity != self_id and a.pattern.search(s)}
        for h in hits:
            lst = found.setdefault(h, [])
            if len(lst) < max_per_entity and s not in lst:
                lst.append(s)
    return [{"counterparty": k, "sentences": v} for k, v in sorted(found.items())]


def concentration_sentences(text: str, max_n: int = 12) -> list[str]:
    """Sentences about customer concentration even when the customer is unnamed."""
    pat = re.compile(r"(accounted for|represented|comprised)[^.]{0,120}\d{1,3}(?:\.\d+)?\s?%[^.]{0,120}"
                     r"(revenue|revenues|sales|receivable)", re.I)
    out = []
    for s in sentences(text):
        if pat.search(s) and re.search(r"customer|distributor|client|tenant", s, re.I):
            out.append(s)
            if len(out) >= max_n:
                break
    return out


def save_json(path: Path, obj: Any) -> None:
    write_text_lf(path, json.dumps(obj, indent=1, default=str) + "\n")
