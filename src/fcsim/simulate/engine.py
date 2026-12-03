"""Multi-channel contagion engine (the simulator behind the terminal; JavaScript port in web/js/engine.js).

The engine composes simplified versions of the classical models in one round-based process. Each node has
a stylised balance sheet (equity E, liquid assets, runnable funding, revenue and margin, inventories) and
the network supplies six channels:

  credit     A[i, j]  exposure of i to j            i loses lgd * A[i, j] when j defaults        (Furfine)
  funding    F[i, j]  funding i receives from j      i must replace it when j fails             (liquidity)
  supply     S[i, j]  share of i's inputs from j     i's capacity falls when j's falls      (production)
  demand     Dm[i, j] share of i's revenue from j    i sells less when j produces less      (production)
  equity     H[i, j]  value of i's stake in j        i marks the stake down with j's equity  (DebtRank)
  fire sale  holdings[i, k], market depth[k]         forced sales move prices for all holders   (GLT/CFS)

Round r: (1) capacities and demand update from last round's activity; (2) lost revenue x margin x horizon is
booked against equity; (3) credit losses from newly defaulted obligors; (4) equity stakes are marked; (5)
funding from failed lenders and runs create liquidity needs, met from liquid assets and then by selling
holdings, which moves prices; (6) nodes with equity <= 0 (insolvent) or an unmet need (illiquid) default.
Defaults are permanent and every loss term only grows, so the process stops after at most n rounds with new
defaults. The order of steps is part of the specification: the JavaScript port follows it exactly.

Reductions checked in the tests: credit channel only with lgd = 1 equals the Gai-Kapadia / Furfine threshold
cascade; supply/demand channels only equal fcsim.models.production.supply_cascade.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..graph.network import CREDIT_TYPES, FUNDING_TYPES, Network

CHANNELS = ("credit", "funding", "supply", "demand", "equity", "fire_sale")


@dataclass
class EngineParams:
    lgd: float = 0.6                  # loss given default on credit exposures
    horizon_years: float = 0.25       # how long lost revenue keeps hitting profits
    disruption_weeks: float = 13.0    # length of supply disruptions (vs inventory buffers)
    replacement: float = 0.0          # share of a lost customer's purchases that other customers replace
    technology: str = "linear"        # "linear" (partial substitution) or "leontief" (bottleneck)
    rollover_loss: float = 1.0        # share of funding from a failed lender that is not replaced
    run_trigger: float = 0.5          # equity-loss share that triggers a run on runnable funding
    run_rate: float = 0.0             # share of runnable funding withdrawn in a run (0 = runs off)
    receivable_days: float = 45.0     # trade credit: supplier exposure = sales * days / 365
    default_drawn_share: float = 0.5  # share of a credit facility assumed drawn when not disclosed
    default_input_share: float = 0.05 # S[i, j] when a supply edge has no disclosed share
    default_criticality: float = 0.5  # share of a supplier's input that cannot be replaced in the window
    depth_scale: float = 1.0          # multiplies every asset class's market depth (higher = more liquid)
    channels: tuple[str, ...] = CHANNELS
    max_rounds: int = 60
    tol: float = 1e-9

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["channels"] = list(self.channels)
        return d


@dataclass
class EngineInputs:
    ids: list[str]
    names: list[str]
    kind: list[str]
    equity: np.ndarray
    total_assets: np.ndarray
    liquid: np.ndarray
    revenue: np.ndarray
    margin: np.ndarray
    runnable: np.ndarray
    no_default: np.ndarray
    default_capacity: np.ndarray
    inventory_weeks: np.ndarray
    A: np.ndarray
    F: np.ndarray
    S: np.ndarray
    C: np.ndarray
    Dm: np.ndarray
    H: np.ndarray
    holdings: np.ndarray          # (n, K)
    depth: np.ndarray             # (K,)
    asset_names: list[str] = field(default_factory=list)
    unknown_equity: list[str] = field(default_factory=list)
    # immune: can never be in default (governments). Nodes with unknown equity are no_default (never default
    # endogenously) but a scenario may still force them into default (e.g. a private company stops paying).
    immune: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.ids)

    def immune_mask(self) -> np.ndarray:
        if self.immune is None or len(self.immune) != self.n:
            return np.zeros(self.n, bool)
        return np.asarray(self.immune, bool)

    def to_dict(self) -> dict[str, Any]:
        """Compact JSON form consumed by the browser engine (sparse edge lists for the matrices)."""
        def sparse(M):
            i, j = np.nonzero(M)
            return [[int(a), int(b), float(M[a, b])] for a, b in zip(i, j)]

        def num(x):
            return [None if not np.isfinite(v) else float(v) for v in x]

        return {"ids": self.ids, "names": self.names, "kind": self.kind, "equity": num(self.equity),
                "total_assets": num(self.total_assets), "liquid": num(self.liquid), "revenue": num(self.revenue),
                "margin": num(self.margin), "runnable": num(self.runnable),
                "no_default": [bool(x) for x in self.no_default], "default_capacity": num(self.default_capacity),
                "inventory_weeks": num(self.inventory_weeks), "A": sparse(self.A), "F": sparse(self.F),
                "S": sparse(self.S), "C": sparse(self.C), "Dm": sparse(self.Dm), "H": sparse(self.H),
                "holdings": sparse(self.holdings), "depth": num(self.depth), "asset_names": self.asset_names,
                "unknown_equity": self.unknown_equity, "immune": [bool(x) for x in self.immune_mask()]}


@dataclass
class ShockState:
    """Initial conditions created by a shock (see fcsim.simulate.shocks)."""
    initial_default: np.ndarray
    equity_hit: np.ndarray        # losses booked at t = 0 (USD m)
    capacity_cut: np.ndarray      # reduction of own production capacity, 0..1
    liquidity_outflow: np.ndarray # liquidity needed at t = 0 (USD m)
    asset_return: np.ndarray      # (K,) price change of asset classes at t = 0
    label: str = ""

    @classmethod
    def empty(cls, n: int, K: int = 0, label: str = "") -> "ShockState":
        return cls(np.zeros(n, bool), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(K), label)


@dataclass
class EngineResult:
    equity: np.ndarray
    loss: np.ndarray                      # E0 - E (can exceed E0: shortfall passed to creditors)
    loss_by_channel: dict[str, np.ndarray]
    defaulted: np.ndarray
    default_round: np.ndarray
    cause: list[str]
    capacity: np.ndarray
    demand: np.ndarray
    activity: np.ndarray
    unmet_liquidity: np.ndarray
    fire_sold: np.ndarray                 # value each node sold
    prices: np.ndarray
    rounds: int
    parents: dict[int, list[tuple[int, str, float]]]   # defaulted node -> top contributors
    history: list[dict[str, Any]]                     # per-round snapshots for animation

    def system(self, inputs: EngineInputs, shock: ShockState) -> dict[str, Any]:
        finite = np.isfinite(inputs.equity) & ~inputs.no_default
        E0 = inputs.equity[finite].sum()
        loss_capped = np.minimum(np.maximum(self.loss, 0.0), np.where(np.isfinite(inputs.equity), inputs.equity, 0.0))
        counted = finite | (shock.initial_default.astype(bool) & ~inputs.immune_mask())
        defaults = self.defaulted & counted
        init = shock.initial_default & counted
        by_round = np.bincount(self.default_round[defaults], minlength=self.rounds + 1).tolist() if defaults.any() else [0]
        return {
            "n_nodes": int(finite.sum()),
            "n_defaults": int(defaults.sum()),
            "initial_defaults": int(init.sum()),
            "contagion_defaults": int((defaults & ~init).sum()),
            "defaults_by_round": by_round,
            "equity_loss": float(loss_capped[finite].sum()),
            "equity_loss_pct": float(loss_capped[finite].sum() / E0) if E0 > 0 else 0.0,
            "defaulted_assets": float(inputs.total_assets[defaults].sum()),
            "defaulted_assets_pct": float(inputs.total_assets[defaults].sum() / inputs.total_assets[finite].sum())
            if inputs.total_assets[finite].sum() > 0 else 0.0,
            "liquidity_shortfall": float(self.unmet_liquidity.sum()),
            "fire_sale_volume": float(self.fire_sold.sum()),
            "min_price": float(self.prices.min()) if len(self.prices) else 1.0,
            "rounds": int(self.rounds),
            "loss_by_channel": {k: float(v[finite].sum()) for k, v in self.loss_by_channel.items()},
        }


def run_engine(inp: EngineInputs, shock: ShockState, prm: EngineParams | None = None,
               record_history: bool = True) -> EngineResult:
    with np.errstate(divide="ignore", invalid="ignore"):
        return _run_engine(inp, shock, prm or EngineParams(), record_history)


def _run_engine(inp: EngineInputs, shock: ShockState, prm: EngineParams, record_history: bool) -> EngineResult:
    ch = set(prm.channels)
    n, K = inp.n, inp.holdings.shape[1]
    E0 = inp.equity.astype(float)
    fin = np.isfinite(E0)
    E = E0 - shock.equity_hit
    loss_ch = {c: np.zeros(n) for c in ("initial", "credit", "operating", "equity", "fire_sale")}
    loss_ch["initial"] = shock.equity_hit.astype(float).copy()
    own = np.clip(1.0 - shock.capacity_cut, 0.0, 1.0)
    cap = own.copy()
    dem = np.ones(n)
    act = np.minimum(cap, dem)
    liq = inp.liquid.astype(float).copy()
    need = shock.liquidity_outflow.astype(float).copy()
    unmet = np.zeros(n)
    unmet_record = np.zeros(n)
    sold_val = np.zeros(n)
    H_hold = inp.holdings.astype(float).copy()
    price = np.ones(K)
    # exogenous asset-price shock at t = 0
    if K and np.any(shock.asset_return != 0):
        dl = H_hold @ shock.asset_return
        E = E + dl
        loss_ch["initial"] -= dl
        H_hold = H_hold * (1 + shock.asset_return)
        price = price * (1 + shock.asset_return)
    defaulted = shock.initial_default.astype(bool) & ~inp.immune_mask()
    rnd = np.where(defaulted, 0, -1)
    cause = ["initial" if d else "" for d in defaulted]
    credit_applied = np.zeros(n, bool)
    funding_applied = np.zeros(n, bool)
    run_started = np.zeros(n, bool)
    op_applied = np.zeros(n)
    rel_applied = np.zeros(n)
    tau = inp.inventory_weeks
    bite = np.clip(1.0 - tau / max(prm.disruption_weeks, 1e-9), 0.0, 1.0)
    scale_op = inp.revenue * inp.margin * prm.horizon_years
    SC = inp.S * inp.C
    peck = sorted(range(K), key=lambda k: (-(inp.depth[k] if np.isfinite(inp.depth[k]) else 1e300), k))
    parents: dict[int, list[tuple[int, str, float]]] = {}
    history: list[dict[str, Any]] = []
    E0_safe = np.where((E0 > 0) & fin, E0, np.nan)
    e_scale = max(1.0, float(np.abs(E0[fin]).max())) if fin.any() else 1.0

    def snapshot(r: int) -> None:
        if record_history:
            history.append({"round": r, "defaulted": defaulted.copy(), "equity": E.copy(), "activity": act.copy(),
                            "capacity": cap.copy(), "prices": price.copy(), "unmet": unmet.copy()})

    snapshot(0)
    r = 0
    for r in range(1, prm.max_rounds + 1):
        E_start = E.copy()
        act_start = act.copy()
        dmult = np.where(defaulted, inp.default_capacity, 1.0)
        cap_eff = cap * dmult
        act_eff = act * dmult
        # (1) production network
        if "supply" in ch:
            if prm.technology == "linear":
                hit = SC @ (1.0 - cap_eff)
            else:
                Mx = np.where(inp.S > 0, inp.C * (1.0 - cap_eff)[None, :], 0.0)
                hit = Mx.max(1) if n else np.zeros(0)
            cap = own * (1.0 - np.clip(hit * bite, 0.0, 1.0))
        if "demand" in ch:
            dem = 1.0 - (1.0 - prm.replacement) * np.clip(inp.Dm @ (1.0 - act_eff), 0.0, 1.0)
        act = np.minimum(cap, dem)
        # (2) operating losses (cumulative target minus what was already booked)
        act_eff_now = act * np.where(defaulted, inp.default_capacity, 1.0)
        op_target = scale_op * (1.0 - act_eff_now)
        d_op = np.maximum(op_target - op_applied, 0.0)
        E -= d_op
        loss_ch["operating"] += d_op
        op_applied += d_op
        # (3) credit losses from newly defaulted obligors
        newly = defaulted & ~credit_applied
        if "credit" in ch and newly.any():
            dl = prm.lgd * (inp.A[:, newly].sum(1))
            E -= dl
            loss_ch["credit"] += dl
        credit_applied |= newly
        # (4) equity stakes marked to the issuer's relative equity loss
        if "equity" in ch:
            rel = np.where(defaulted, 1.0, np.clip((E0 - E) / E0_safe, 0.0, 1.0))
            rel = np.nan_to_num(rel, nan=0.0)
            drel = np.maximum(rel - rel_applied, 0.0)
            dl = inp.H @ drel
            E -= dl
            loss_ch["equity"] += dl
            rel_applied = np.maximum(rel_applied, rel)
        # (5) liquidity: lost funding from failed lenders, runs, then forced sales
        new_lenders = defaulted & ~funding_applied
        if "funding" in ch and new_lenders.any():
            need += prm.rollover_loss * inp.F[:, new_lenders].sum(1)
        funding_applied |= new_lenders
        if prm.run_rate > 0:
            trig = (~run_started) & (np.nan_to_num((E0 - E) / E0_safe, nan=0.0) >= prm.run_trigger)
            need += np.where(trig, prm.run_rate * inp.runnable, 0.0)
            run_started |= trig
        use = np.minimum(liq, need)
        liq -= use
        need -= use
        if "fire_sale" in ch and K and (need > prm.tol).any():
            # pecking order: sell the classes with the deepest markets first (stable by class index)
            sold = np.zeros_like(H_hold)
            for i in np.flatnonzero(need > prm.tol):
                rem = need[i]
                for k in peck:
                    if rem <= 0:
                        break
                    take = min(H_hold[i, k], rem)
                    sold[i, k] = take
                    rem -= take
            sell = sold.sum(1)
            sales_k = sold.sum(0)
            H_hold = H_hold - sold
            sold_val += sell
            need -= sell
            dep = inp.depth * prm.depth_scale
            ret = -np.minimum(np.where(dep > 0, sales_k / np.where(dep > 0, dep, 1.0), 0.0), 0.95)
            dl = -(H_hold @ ret)           # remaining holders mark to the lower price
            E -= dl
            loss_ch["fire_sale"] += dl
            H_hold = H_hold * (1 + ret)
            price = price * (1 + ret)
        unmet = np.where(need > prm.tol, need, 0.0)
        unmet_record = np.maximum(unmet_record, unmet)
        # (6) defaults
        insolvent = fin & (E <= prm.tol * np.maximum(1.0, np.abs(np.where(fin, E0, 0.0))))
        illiquid = unmet > prm.tol
        new = (~defaulted) & (~inp.no_default) & (insolvent | illiquid)
        for i in np.flatnonzero(new):
            if insolvent[i]:
                contrib = {c: loss_ch[c][i] for c in ("initial", "credit", "operating", "equity", "fire_sale")}
                cause[i] = max(contrib, key=contrib.get)
            else:
                cause[i] = "liquidity"
            parents[int(i)] = _parents(i, inp, prm, defaulted, cap_eff, act_eff, scale_op, bite, rel_applied, ch)
        defaulted |= new
        rnd[new] = r
        need[defaulted] = 0.0  # a failed node is resolved; it no longer seeks liquidity
        snapshot(r)
        dE = np.abs(np.where(fin, E - E_start, 0.0))
        moved = max(float(dE.max()) / e_scale if n else 0.0, float(np.abs(act - act_start).max()) if n else 0.0)
        if not new.any() and moved < prm.tol:
            break
    loss = np.where(fin, E0 - E, 0.0)
    return EngineResult(equity=E, loss=loss, loss_by_channel={k: v.copy() for k, v in loss_ch.items()},
                        defaulted=defaulted, default_round=rnd, cause=cause, capacity=cap, demand=dem, activity=act,
                        unmet_liquidity=unmet_record, fire_sold=sold_val, prices=price, rounds=r, parents=parents,
                        history=history)


def _parents(i, inp, prm, defaulted, cap_eff, act_eff, scale_op, bite, rel_applied, ch, top: int = 3):
    """Largest single-counterparty contributions to node i's losses up to now (for propagation paths)."""
    c: list[tuple[int, str, float]] = []
    if "credit" in ch:
        for j in np.flatnonzero(defaulted & (inp.A[i] > 0)):
            c.append((int(j), "credit", float(prm.lgd * inp.A[i, j])))
    if "supply" in ch:
        for j in np.flatnonzero((inp.S[i] > 0) & (cap_eff < 1)):
            c.append((int(j), "supply", float(scale_op[i] * inp.S[i, j] * inp.C[i, j] * (1 - cap_eff[j]) * bite[i])))
    if "demand" in ch:
        for j in np.flatnonzero((inp.Dm[i] > 0) & (act_eff < 1)):
            c.append((int(j), "demand", float(scale_op[i] * (1 - prm.replacement) * inp.Dm[i, j] * (1 - act_eff[j]))))
    if "equity" in ch:
        for j in np.flatnonzero((inp.H[i] > 0) & (rel_applied > 0)):
            c.append((int(j), "equity", float(inp.H[i, j] * rel_applied[j])))
    if "funding" in ch:
        for j in np.flatnonzero(defaulted & (inp.F[i] > 0)):
            c.append((int(j), "funding", float(prm.rollover_loss * inp.F[i, j])))
    c = [x for x in c if x[2] > 0]
    c.sort(key=lambda x: -x[2])
    return c[:top]


# ----------------------------------------------------------------------------- network -> inputs
KIND_DEFAULTS = {
    #               margin  default_capacity  inventory_weeks  no_default
    "bank":         (0.0,   0.0,              0.0,             False),
    "nonbank_financial": (0.0, 0.0,           0.0,             False),
    "company":      (0.35,  0.6,              4.0,             False),
    "fund":         (0.0,   0.0,              0.0,             False),
    "government":   (0.0,   1.0,              0.0,             True),
    "industry":     (0.35,  1.0,              4.0,             True),
}


def inputs_from_network(net: Network, prm: EngineParams | None = None) -> EngineInputs:
    """Map a typed network to engine arrays. Missing attributes fall back to documented defaults and the
    fallback is visible in the node's ``attr_sources`` (set by the network builders)."""
    prm = prm or EngineParams()
    agents = [nd for nd in net.nodes if nd.kind != "asset_class"]
    assets = [nd for nd in net.nodes if nd.kind == "asset_class"]
    ai = {nd.id: k for k, nd in enumerate(agents)}
    ki = {nd.id: k for k, nd in enumerate(assets)}
    n, K = len(agents), len(assets)

    def arr(name, fallback):
        out = np.zeros(n)
        for k, nd in enumerate(agents):
            v = nd.attrs.get(name)
            out[k] = fallback(nd) if v is None else float(v)
        return out

    kd = {nd.id: KIND_DEFAULTS.get(nd.kind, KIND_DEFAULTS["company"]) for nd in agents}
    no_def = np.array([bool(nd.attrs.get("no_default", kd[nd.id][3])) for nd in agents], dtype=bool)
    immune = no_def.copy()
    equity = arr("equity", lambda nd: np.nan)
    # Nodes without a known capital buffer cannot be judged solvent or insolvent: they transmit shocks
    # (their activity still matters) but are never declared in default. Listed in EngineInputs.unknown_equity.
    unknown = (~np.isfinite(equity) | (equity <= 0)) & ~no_def
    no_def = no_def | unknown
    equity = np.where(no_def, np.inf, equity)
    revenue = arr("revenue", lambda nd: 0.0)
    total_assets = arr("total_assets", lambda nd: 0.0)
    cogs = arr("cogs", lambda nd: np.nan)
    A = np.zeros((n, n)); F = np.zeros((n, n)); S = np.zeros((n, n)); C = np.zeros((n, n))
    Dm = np.zeros((n, n)); Hm = np.zeros((n, n)); hold = np.zeros((n, K))
    for e in net.edges:
        if e.type == "asset_holding":
            if e.source in ai and e.target in ki and e.amount:
                hold[ai[e.source], ki[e.target]] += e.amount
            continue
        if e.source not in ai or e.target not in ai:
            continue
        s, t = ai[e.source], ai[e.target]
        amt = e.amount
        if e.type in CREDIT_TYPES and amt:
            expo = amt
            if e.type == "credit_facility":
                expo = e.attrs.get("drawn", amt * prm.default_drawn_share)
            A[s, t] += expo
        if e.type in FUNDING_TYPES and amt:
            F[t, s] += amt if e.type != "credit_facility" else e.attrs.get("drawn", amt * prm.default_drawn_share)
        if e.type in ("supply", "contract"):
            # customer t depends on supplier s for inputs
            share_t = e.share_of_target
            if share_t is None and amt and np.isfinite(cogs[t]) and cogs[t] > 0:
                share_t = amt / cogs[t]
            if share_t is None and amt and revenue[t] > 0:
                share_t = amt / (revenue[t] * 0.65)
            S[t, s] += min(1.0, share_t if share_t is not None else prm.default_input_share)
            C[t, s] = max(C[t, s], float(e.attrs.get("criticality", prm.default_criticality)))
            # supplier s depends on customer t for revenue
            share_s = e.share_of_source
            if share_s is None and amt and revenue[s] > 0:
                share_s = amt / revenue[s]
            if share_s is not None:
                Dm[s, t] += min(1.0, share_s)
            # trade receivables of the supplier on the customer
            sales = amt if amt else (share_s * revenue[s] if share_s is not None else 0.0)
            A[s, t] += sales * prm.receivable_days / 365.0
        if e.type in ("equity_holding", "ownership") and amt:
            Hm[s, t] += amt
    S = np.minimum(S, 1.0)
    rowS = S.sum(1)
    S = np.where(rowS[:, None] > 1, S / np.maximum(rowS, 1e-12)[:, None], S)
    rowD = Dm.sum(1)
    Dm = np.where(rowD[:, None] > 1, Dm / np.maximum(rowD, 1e-12)[:, None], Dm)
    return EngineInputs(
        ids=[nd.id for nd in agents], names=[nd.name for nd in agents], kind=[nd.kind for nd in agents],
        equity=equity, total_assets=total_assets, liquid=arr("liquid_assets", lambda nd: 0.0), revenue=revenue,
        margin=arr("contribution_margin", lambda nd: kd[nd.id][0]), runnable=arr("runnable_funding", lambda nd: 0.0),
        no_default=no_def, default_capacity=arr("default_capacity", lambda nd: kd[nd.id][1]),
        inventory_weeks=arr("inventory_weeks", lambda nd: kd[nd.id][2]), A=A, F=F, S=S, C=C, Dm=Dm, H=Hm,
        holdings=hold, depth=np.array([float(a.attrs.get("market_depth", np.inf)) for a in assets]),
        asset_names=[a.name for a in assets], unknown_equity=[agents[k].id for k in np.flatnonzero(unknown)],
        immune=immune)


def systemic_importance(inp: EngineInputs, prm: EngineParams | None = None,
                        weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Run 'node i defaults' for every node: impact (losses it causes others) and vulnerability (losses a
    node suffers, averaged over all other nodes' defaults)."""
    prm = prm or EngineParams()
    n = inp.n
    impact_loss = np.zeros(n)
    impact_defaults = np.zeros(n)
    impact_mean = np.zeros(n)
    impact_max = np.zeros(n)
    vuln = np.zeros(n)
    finite = np.isfinite(inp.equity) & ~inp.no_default
    E0 = np.where(finite, inp.equity, 0.0)
    imm = inp.immune_mask()
    for i in range(n):
        if imm[i]:
            impact_loss[i] = impact_defaults[i] = impact_mean[i] = impact_max[i] = np.nan
            continue
        sh = ShockState.empty(n, inp.holdings.shape[1], f"default:{inp.ids[i]}")
        sh.initial_default[i] = True
        res = run_engine(inp, sh, prm, record_history=False)
        others = finite.copy()
        others[i] = False
        lc = np.minimum(np.maximum(res.loss, 0), E0)
        rel = np.where(others, lc / np.where(E0 > 0, E0, 1.0), 0.0)
        impact_loss[i] = lc[others].sum() / max(E0[others].sum(), 1e-12)
        impact_defaults[i] = (res.defaulted & others).sum()
        impact_mean[i] = rel[others].mean() if others.any() else 0.0
        impact_max[i] = rel[others].max() if others.any() else 0.0
        vuln += rel
    vuln /= max(int((~imm).sum()) - 1, 1)
    return {"impact_equity_loss_pct": impact_loss, "impact_defaults": impact_defaults,
            "impact_mean_rel_loss": impact_mean, "impact_max_rel_loss": impact_max, "vulnerability": vuln}
