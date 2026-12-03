"""Industrial networks (built from SEC filings): systemic importance and sensitivity to missing relationships.

RQ1  Which nodes are systemically important? Impact of each node's default (share of others' equity lost) under
     a grid of the parameters a filing does not pin down (LGD, revenue horizon, input share and criticality of
     suppliers without disclosed shares). Rank stability = mean Kendall tau of the impact ranking across the grid.
RQ5  How sensitive are conclusions to missing relationships? (a) only verified links (filed with a name, or
     official data) vs all links; (b) random deletion of 10-50% of links; (c) where WRDS is available, how many of
     FactSet Revere's supplier-customer links among the same companies the public filings capture (aggregate).
Not pre-registered (exploratory and descriptive); labelled as such.
"""
from __future__ import annotations

import copy
import itertools

import numpy as np
from scipy import stats as st

from ..data.provenance import PROCESSED
from ..graph.network import VERIFIED_LEVELS, Network
from ..simulate.engine import EngineParams, inputs_from_network, systemic_importance

GRID = {"lgd": [0.4, 0.6, 0.8], "horizon_years": [0.25, 0.5], "default_input_share": [0.05, 0.15],
        "default_criticality": [0.3, 0.7]}


def _impact(net: Network, prm: EngineParams) -> tuple[list[str], np.ndarray]:
    """Average relative equity loss of all OTHER companies when one defaults (each company weighted equally:
    weighting by equity would let a few mega-caps' balance sheets swamp every other loss)."""
    inp = inputs_from_network(net, prm)
    si = systemic_importance(inp, prm)
    return inp.ids, si["impact_mean_rel_loss"]


def _tau(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(st.kendalltau(a[ok], b[ok]).statistic)


def systemic(networks: dict[str, Network]) -> dict:
    out = {}
    for nid, net in networks.items():
        base = EngineParams(lgd=0.6, horizon_years=0.25)
        ids, imp = _impact(net, base)
        names = {nd.id: nd.name for nd in net.nodes}
        order = [i for i in np.argsort(-np.nan_to_num(imp, nan=-1)) if np.isfinite(imp[i]) and imp[i] > 0]
        top = [{"id": ids[i], "name": names[ids[i]], "impact": float(imp[i])} for i in order[:10]]
        taus = []
        for vals in itertools.product(*GRID.values()):
            prm = EngineParams(**dict(zip(GRID.keys(), vals)))
            _, imp2 = _impact(net, prm)
            taus.append(_tau(imp, imp2))
        defaultable = int(np.isfinite(imp).sum())
        out[nid] = {"title": net.title, "nodes": net.n, "edges": len(net.edges), "defaultable_nodes": defaultable,
                    "top": top, "rank_stability": float(np.nanmean(taus)), "rank_stability_min": float(np.nanmin(taus)),
                    "mean_impact": float(np.nanmean(imp)), "max_impact": float(np.nanmax(imp)) if defaultable else 0.0,
                    "share_nodes_with_impact": float(np.mean(np.nan_to_num(imp) > 1e-6))}
    return out


def missing_links(networks: dict[str, Network], fractions=(0.1, 0.2, 0.3, 0.5), draws: int = 100, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    prm = EngineParams(lgd=0.6, horizon_years=0.25)
    out = {}
    for nid, net in networks.items():
        ids, full = _impact(net, prm)
        ver = net.filter_edges(levels=VERIFIED_LEVELS)
        ids_v, imp_v = _impact(ver, prm)
        assert ids_v == ids
        res = {"edges": len(net.edges), "verified_edges": len(ver.edges),
               "tau_verified_vs_all": _tau(full, imp_v),
               "total_impact_all": float(np.nansum(full)), "total_impact_verified": float(np.nansum(imp_v)),
               "deletion": []}
        top_full = set(np.argsort(-np.nan_to_num(full, nan=-1))[:5])
        for f in fractions:
            taus, tot, overlap = [], [], []
            for _ in range(draws):
                keep = rng.random(len(net.edges)) >= f
                sub = copy.copy(net)
                sub = Network(net.id, net.title, net.nodes, [e for e, k in zip(net.edges, keep) if k],
                              description=net.description, as_of=net.as_of, currency=net.currency)
                _, imp = _impact(sub, prm)
                taus.append(_tau(full, imp))
                tot.append(np.nansum(imp) / max(np.nansum(full), 1e-12))
                overlap.append(len(top_full & set(np.argsort(-np.nan_to_num(imp, nan=-1))[:5])) / 5)
            res["deletion"].append({"fraction": f, "mean_tau": float(np.nanmean(taus)),
                                    "p10_tau": float(np.nanpercentile(taus, 10)),
                                    "mean_total_impact_ratio": float(np.mean(tot)),
                                    "mean_top5_overlap": float(np.mean(overlap))})
        out[nid] = res
    return out


def load_networks() -> dict[str, Network]:
    d = PROCESSED / "industrial"
    return {p.stem.replace("industrial-", ""): Network.load(p) for p in sorted(d.glob("industrial-*.json"))}


def revere_coverage(networks: dict[str, Network]) -> dict | None:
    """Share of FactSet Revere supplier->customer links (current, among universe companies with tickers) that the
    SEC-based networks contain. Needs WRDS; returns None without it. Aggregates only."""
    try:
        from ..data import wrds
        eng = wrds.engine()
    except Exception:  # noqa: BLE001
        return None
    tickers = sorted({nd.id for net in networks.values() for nd in net.nodes if nd.id.isupper() and ":" not in nd.id
                      and len(nd.id) <= 5})
    tl = ",".join(f"'{t}'" for t in tickers)
    try:
        # Revere marks relationships that are still current with end_ = 4000-01-01
        df = wrds.pull("revere_universe_links_current", f"""
            select s.ticker as supplier, c.ticker as customer, max(sc.revenue_percent) as revenue_percent
            from revere.supply_chain sc
            join revere.wrds_company s on s.id = sc.supplier_id
            join revere.wrds_company c on c.id = sc.customer_id
            where sc.end_ = '4000-01-01' and s.ticker in ({tl}) and c.ticker in ({tl}) and s.ticker <> c.ticker
            group by s.ticker, c.ticker""", eng)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:200]}
    ours = {(e.source, e.target) for net in networks.values() for e in net.edges if e.type in ("supply", "contract")}
    rv = {(a, b) for a, b in zip(df["supplier"], df["customer"])}
    both = rv & ours
    return {"revere_links_among_universe": len(rv), "sec_supply_links": len(ours), "captured": len(both),
            "share_of_revere_captured": len(both) / len(rv) if rv else float("nan"),
            "share_of_sec_links_in_revere": len(both) / len(ours) if ours else float("nan"),
            "note": "FactSet Revere via WRDS, relationships still current (end_ = 4000-01-01); counts only (licensed data)."}
