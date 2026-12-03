"""The eight shock types of the simulator and the interventions used in the research.

Each shock maps to initial conditions of the engine (fcsim.simulate.engine.ShockState). Parameters are
explicit; nothing is calibrated silently. Node attributes used (all optional, missing -> no effect):

  rate_sensitivity      equity loss per +100bp parallel rate rise, as a share of total assets
                        (duration gap x assets / 100; banks: from repricing buckets; companies: floating debt)
  floating_debt         floating-rate debt (USD m): extra interest over the horizon = debt x dr x horizon
  commodity_exposure    dict commodity -> share of revenue that moves one-for-one with that price
                        (negative for consumers: fuel is a cost for airlines; positive for producers)
  short_term_debt       debt maturing within the stress horizon (credit-market freeze)
  runnable_funding      uninsured deposits / wholesale funding that can run (liquidity shock)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..graph.network import Network
from .engine import EngineInputs, EngineParams, ShockState

SHOCK_TYPES = {
    "bank_failure": "Selected banks fail at t = 0; creditors lose lgd x exposure, borrowers lose funding.",
    "corporate_bankruptcy": "Selected companies default; they keep operating at default_capacity (Chapter 11).",
    "supplier_disruption": "Selected suppliers lose a share of capacity (severity) for disruption_weeks.",
    "liquidity_shock": "A share (severity) of runnable funding is withdrawn from the selected nodes.",
    "interest_rate_shock": "Parallel rate rise of `bp` basis points: duration losses and higher floating interest.",
    "commodity_shock": "Price of `commodity` moves by `severity` (e.g. -0.3 or +0.5) for the horizon.",
    "semiconductor_shortage": "Every node in the semiconductor sector loses `severity` of capacity.",
    "credit_market_freeze": "Maturing debt cannot be rolled over: severity x short_term_debt becomes a need.",
}


@dataclass
class Shock:
    type: str
    targets: list[str] = field(default_factory=list)   # node ids; empty = rule-based (sector / all)
    severity: float = 1.0
    bp: float = 0.0
    commodity: str = ""
    sector: str = ""
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _attr_lists(net: Network, ids: list[str], name: str) -> list[Any]:
    by = {nd.id: nd for nd in net.nodes}
    return [by[i].attrs.get(name) for i in ids]


def apply_shocks(net: Network, inp: EngineInputs, shocks: list[Shock], prm: EngineParams | None = None) -> ShockState:
    """Combine several shocks into one ShockState (effects add up; capacities multiply)."""
    prm = prm or EngineParams()
    n, K = inp.n, inp.holdings.shape[1]
    st = ShockState.empty(n, K, " + ".join(s.label or s.type for s in shocks))
    idx = {nid: k for k, nid in enumerate(inp.ids)}
    by_id = {nd.id: nd for nd in net.nodes}
    sector = [by_id[i].sector for i in inp.ids]
    own = np.ones(n)
    for s in shocks:
        if s.type not in SHOCK_TYPES:
            raise ValueError(f"unknown shock type {s.type}")
        tgt = np.zeros(n, bool)
        for t in s.targets:
            if t in idx:
                tgt[idx[t]] = True
        if s.type in ("bank_failure", "corporate_bankruptcy"):
            st.initial_default |= tgt
        elif s.type == "supplier_disruption":
            own = own * np.where(tgt, 1.0 - np.clip(s.severity, 0, 1), 1.0)
        elif s.type == "semiconductor_shortage":
            sem = np.array([sec == (s.sector or "semiconductors") for sec in sector]) | tgt
            own = own * np.where(sem, 1.0 - np.clip(s.severity, 0, 1), 1.0)
        elif s.type == "liquidity_shock":
            mask = tgt if tgt.any() else np.ones(n, bool)
            st.liquidity_outflow += np.where(mask, np.clip(s.severity, 0, 1) * inp.runnable, 0.0)
        elif s.type == "interest_rate_shock":
            sens = np.nan_to_num(np.array([v if v is not None else 0.0
                                           for v in _attr_lists(net, inp.ids, "rate_sensitivity")], float))
            flo = np.nan_to_num(np.array([v if v is not None else 0.0
                                          for v in _attr_lists(net, inp.ids, "floating_debt")], float))
            mask = tgt if tgt.any() else np.ones(n, bool)
            dr = s.bp / 100.0  # in percentage points
            hit = sens * inp.total_assets * dr + flo * (s.bp / 10_000.0) * prm.horizon_years
            st.equity_hit += np.where(mask, hit, 0.0)
            # asset classes with a rate duration are repriced; holders are marked through the fire-sale layer
            assets = [nd for nd in net.nodes if nd.kind == "asset_class"]
            for k, a in enumerate(assets):
                rd = a.attrs.get("rate_duration")
                if rd:
                    st.asset_return[k] += -float(rd) * dr
        elif s.type == "commodity_shock":
            ce = _attr_lists(net, inp.ids, "commodity_exposure")
            expo = np.array([float((d or {}).get(s.commodity, 0.0)) for d in ce])
            mask = tgt if tgt.any() else np.ones(n, bool)
            # revenue-equivalent share times price change times horizon; gains reduce losses
            st.equity_hit += np.where(mask, -expo * s.severity * inp.revenue * prm.horizon_years, 0.0)
        elif s.type == "credit_market_freeze":
            std = np.nan_to_num(np.array([v if v is not None else 0.0
                                          for v in _attr_lists(net, inp.ids, "short_term_debt")], float))
            mask = tgt if tgt.any() else np.ones(n, bool)
            st.liquidity_outflow += np.where(mask, np.clip(s.severity, 0, 1) * std, 0.0)
    st.capacity_cut = 1.0 - own
    st.initial_default &= ~inp.immune_mask()
    return st


# ----------------------------------------------------------------------------- interventions
INTERVENTIONS = {
    "capital_uniform": "Raise every defaultable node's equity by `amount` x its own equity (same proportional buffer).",
    "capital_targeted": "Spend the same total extra capital on the top-k nodes by systemic impact.",
    "exposure_cap": "Cap each credit exposure at `cap` x the creditor's equity (excess assumed collateralised).",
    "compression": "Net bilateral exposures: A <- max(A - A^T, 0) (portfolio compression / netting).",
    "liquidity_backstop": "Lender of last resort: liquid assets of solvent defaultable nodes raised by `amount` x runnable.",
    "dual_sourcing": "Criticality of every supply link to the targeted suppliers multiplied by `factor`.",
    "inventory_buffer": "Inventory of all companies raised by `weeks`.",
    "deposit_guarantee": "Runnable funding of banks set to zero (blanket guarantee, as in March 2023).",
}


def apply_intervention(inp: EngineInputs, kind: str, *, amount: float = 0.0, cap: float = 0.25, k: int = 5,
                       targets: list[str] | None = None, factor: float = 0.5, weeks: float = 4.0,
                       ranking: np.ndarray | None = None) -> EngineInputs:
    out = copy.deepcopy(inp)
    finite = np.isfinite(out.equity) & ~out.no_default
    if kind == "capital_uniform":
        out.equity = np.where(finite, out.equity * (1 + amount), out.equity)
    elif kind == "capital_targeted":
        if ranking is None:
            raise ValueError("capital_targeted needs a ranking (e.g. systemic impact)")
        budget = float((np.where(finite, out.equity, 0.0) * amount).sum())
        order = [i for i in np.argsort(-np.nan_to_num(ranking, nan=-np.inf)) if finite[i]][:k]
        w = np.array([out.equity[i] for i in order])
        for i, add in zip(order, budget * w / w.sum()):
            out.equity[i] += add
    elif kind == "exposure_cap":
        E = np.where(finite, out.equity, np.inf)
        out.A = np.minimum(out.A, cap * E[:, None])
    elif kind == "compression":
        out.A = np.maximum(out.A - out.A.T, 0.0)
    elif kind == "liquidity_backstop":
        out.liquid = np.where(finite, out.liquid + amount * out.runnable, out.liquid)
    elif kind == "dual_sourcing":
        idx = {nid: j for j, nid in enumerate(out.ids)}
        cols = [idx[t] for t in (targets or []) if t in idx]
        out.C[:, cols] *= factor
    elif kind == "inventory_buffer":
        comp = np.array([kd == "company" for kd in out.kind])
        out.inventory_weeks = np.where(comp, out.inventory_weeks + weeks, out.inventory_weeks)
    elif kind == "deposit_guarantee":
        bank = np.array([kd == "bank" for kd in out.kind])
        out.runnable = np.where(bank, 0.0, out.runnable)
    else:
        raise ValueError(f"unknown intervention {kind}")
    return out


def capital_cost(before: EngineInputs, after: EngineInputs) -> float:
    fin = np.isfinite(before.equity) & np.isfinite(after.equity)
    return float((after.equity[fin] - before.equity[fin]).sum())
