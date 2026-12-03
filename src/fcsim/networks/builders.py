"""Network builders: BIS cross-border banking network, US bank network (FDIC), synthetic demo networks.

Each returns an fcsim.graph.Network whose nodes carry the balance-sheet attributes the engine reads and whose
edges carry verification levels and sources. Units: USD millions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import bis, fdic, us_banks
from ..graph.network import Edge, Network, Node, Source
from ..reconstruct import max_entropy
from ..research.synthetic import make_network

COUNTRY = {"AT": "Austria", "AU": "Australia", "BE": "Belgium", "CA": "Canada", "CH": "Switzerland", "CL": "Chile",
           "DE": "Germany", "ES": "Spain", "FI": "Finland", "FR": "France", "GB": "United Kingdom", "GR": "Greece",
           "IE": "Ireland", "IN": "India", "IT": "Italy", "JP": "Japan", "KR": "South Korea", "NL": "Netherlands",
           "PT": "Portugal", "SE": "Sweden", "SG": "Singapore", "TR": "Turkey", "TW": "Taiwan", "US": "United States",
           "BR": "Brazil", "MX": "Mexico", "DK": "Denmark", "NO": "Norway", "LU": "Luxembourg", "HK": "Hong Kong",
           "PA": "Panama", "CN": "China"}


def bis_network(period: str | None = None) -> Network:
    period = period or bis.periods()[-1]
    b = bis.bilateral(period)
    X, nodes = b["X"], b["nodes"]
    src = Source(doc="BIS consolidated banking statistics (WS_CBS_PUB), guarantor basis, claims on banks",
                 url="https://data.bis.org/topics/CBS", date=period)
    nds = []
    for k, c in enumerate(nodes):
        cap, ta = b["capital"][k], b["total_assets"][k]
        attrs = {"total_assets": float(ta) if np.isfinite(ta) else None,
                 "equity": float(cap) if np.isfinite(cap) else None,
                 "interbank_claims": float(X[k].sum()), "interbank_liabilities": float(X[:, k].sum()),
                 "liquid_assets": 0.0}
        nds.append(Node(c, f"{COUNTRY.get(c, c)} banks", "bank", sector="banking system", country=c,
                        attrs={k2: v for k2, v in attrs.items() if v is not None},
                        attr_sources={"equity": "BIS CBS capital/equity of domestic banks (4B, position K)",
                                      "total_assets": "BIS CBS total assets of domestic banks (4B, position F)"}))
    eds = []
    for i, j in zip(*np.nonzero(X)):
        eds.append(Edge(nodes[i], nodes[j], "interbank", amount=float(X[i, j]), verification="official_statistics",
                        as_of=period, sources=[src]))
    return Network(f"bis-banks-{period}", f"Cross-border bank claims, {period}", nds, eds,
                   description="Claims of each reporting country's domestic banks on banks resident in the other "
                               "reporting countries (BIS consolidated banking statistics, guarantor basis). Nodes "
                               "are national banking systems; capital is the reported capital of those banks.",
                   as_of=period, provenance={"datasets": ["bis_cbs_claims_on_banks", "bis_cbs_capital",
                                                          "bis_cbs_total_assets"]})


MARKET_DEPTH = {  # USD m of sales that would move the price by 100% under the linear impact rule.
    # Securities: Greenwood-Landier-Thesmar's 1e-13 per dollar ($10bn of sales -> 0.1%), i.e. $10tn. Loans are
    # ten times less liquid ($1tn). Both are labelled assumptions and adjustable in the terminal.
    "sec_treas_agency": 10_000_000.0, "sec_mbs": 10_000_000.0, "sec_muni": 10_000_000.0, "sec_other": 10_000_000.0,
    "ln_res": 1_000_000.0, "ln_cre": 1_000_000.0, "ln_constr": 1_000_000.0, "ln_ci": 1_000_000.0, "ln_other": 1_000_000.0}
SECURITIES = ("sec_treas_agency", "sec_mbs", "sec_muni", "sec_other")


def us_bank_network(repdte: str = "20221231", top: int = 40, curve=("2021-12-31", "2022-12-30")) -> Network:
    """The largest US banks at a report date with their asset-class holdings (fire-sale layer), uninsured
    deposits (runnable funding), duration-based rate sensitivity, and a maximum-entropy interbank layer."""
    df = fdic.load_financials(repdte)
    df = df[pd.to_numeric(df["ASSET"], errors="coerce") > 0].copy()
    df = df.sort_values("ASSET", ascending=False).head(top).reset_index(drop=True)
    H = us_banks.class_holdings(df)
    br = us_banks.bucket_returns(*curve)
    shocks = us_banks.class_shocks_from_buckets(fdic.load_financials(repdte), br)
    num = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(0.0)  # noqa: E731
    unreal = (num("SCAA") - num("SCAF")) + (num("SCHA") - num("SCHF"))
    # Rate sensitivity lives on the asset classes: price change per +100bp = the class's realised 2022 return
    # divided by the change in the 5-year par yield over the same year. Only securities are repriced; loans stay
    # at amortised cost, as on bank balance sheets (their rate risk is largely hedged by the deposit franchise).
    c0, c1 = br["curve_start"], br["curve_end"]
    dy5 = float(np.interp(5, c1["mat"], c1["yield"]) - np.interp(5, c0["mat"], c0["yield"])) * 100
    nds, eds = [], []
    src = Source(doc=f"FDIC Call Report {repdte}", url="https://banks.data.fdic.gov/api/financials", date=repdte)
    for i, r in df.iterrows():
        cid = f"CERT{int(r['CERT'])}"
        attrs = {"equity": float(num("EQ")[i]), "total_assets": float(num("ASSET")[i]),
                 "liquid_assets": float(num("CHBAL")[i]), "runnable_funding": float(num("DEPUNA")[i]),
                 "deposits": float(num("DEP")[i]), "uninsured_share": float(num("DEPUNA")[i] / max(num("DEP")[i], 1e-9)),
                 "unrealized_securities_loss": float(unreal[i]), "cert": int(r["CERT"])}
        nds.append(Node(cid, str(r["NAMEFULL"]).title(), "bank", sector="US bank", country="US", attrs=attrs,
                        attr_sources={k: f"FDIC Call Report {repdte}" for k in attrs}))
        for k in us_banks.CLASSES:
            if H.loc[i, k] > 0:
                eds.append(Edge(cid, f"AC:{k}", "asset_holding", amount=float(H.loc[i, k]),
                                verification="official_statistics", as_of=repdte, sources=[src]))
    for k in us_banks.CLASSES:
        rd = float(-shocks[k] / max(dy5, 1e-9)) if k in SECURITIES else 0.0
        nds.append(Node(f"AC:{k}", us_banks.CLASS_LABELS[k], "asset_class", sector="asset class",
                        attrs={"market_depth": MARKET_DEPTH[k], "shock_2022": shocks[k], "rate_duration": rd},
                        attr_sources={"market_depth": "hypothetical: sales that would move the price 100% under linear "
                                                      "impact (GLT 1e-13 per dollar for securities, 10x for loans)",
                                      "shock_2022": "derived: repricing buckets x Treasury curve 2021-12-31 -> 2022-12-30",
                                      "rate_duration": "derived: 2022 return / change in the 5-year yield (price change "
                                                       "per +100bp); loans 0 (amortised cost)"}))
    a = (num("CHUS") + num("FREPO")).to_numpy()
    liab = num("FREPP").to_numpy()
    if a.sum() > 0 and liab.sum() > 0:
        X = max_entropy(a, liab * a.sum() / liab.sum())
        for i, j in zip(*np.nonzero(X > 1.0)):
            eds.append(Edge(f"CERT{int(df['CERT'][i])}", f"CERT{int(df['CERT'][j])}", "interbank",
                            amount=float(X[i, j]), verification="derived", as_of=repdte,
                            attrs={"method": "maximum entropy from Call Report interbank assets / liabilities"}))
    return Network(f"us-banks-{repdte}", f"US banks, {repdte[:4]}-{repdte[4:6]}-{repdte[6:]}", nds, eds,
                   description=f"The {top} largest US insured banks (FDIC Call Reports): asset-class holdings for the "
                               "fire-sale channel, uninsured deposits as runnable funding, rate sensitivity from "
                               "repricing buckets, and a reconstructed (maximum-entropy) interbank layer.",
                   as_of=repdte, provenance={"datasets": [f"fdic_financials_{repdte}"], "class_shocks": shocks})


def synthetic_network(kind: str = "core_periphery", n: int = 30, z: float = 4.0, seed: int = 3,
                      capital_ratio: float = 0.04) -> Network:
    s = make_network(kind, n, z, seed=seed, capital_ratio=capital_ratio)
    scale = 1000.0
    nds = [Node(f"B{i:02d}", f"Bank {i:02d}", "bank", sector="synthetic",
                attrs={"equity": float(s.K[i] * scale), "total_assets": float(s.size[i] * scale),
                       "liquid_assets": float(0.05 * s.size[i] * scale), "runnable_funding": float(0.15 * s.size[i] * scale),
                       "pd": 0.02}) for i in range(n)]
    eds = [Edge(f"B{i:02d}", f"B{j:02d}", "interbank", amount=float(s.A[i, j] * scale), verification="hypothetical")
           for i, j in zip(*np.nonzero(s.A))]
    return Network(f"synthetic-{kind}", f"Synthetic {kind.replace('_', '-')} network ({n} banks)", nds, eds,
                   description="A synthetic interbank network (generator: fcsim.research.synthetic.make_network); "
                               "every number is hypothetical by construction.", as_of="",
                   provenance={"generator": {"kind": kind, "n": n, "z": z, "seed": seed, "capital_ratio": capital_ratio}})
