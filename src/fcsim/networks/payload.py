"""Run the exported networks (schema ``fcsim.web-network/1``) from Python.

This is the shared backend of the command line (``fcsim``), the HTTP API (``fcsim.api``) and the JavaScript parity
vectors. It runs exactly the payload the browser terminal runs, so a scenario computed here and the same scenario in
the terminal give the same numbers (checked by ``web/test/parity.mjs`` and ``tests/test_parity_vectors.py``).

Every result carries a provenance block: schema, run id (hash of the request and of the network file), UTC time,
model and package versions and the sha256 of the network file it was computed from.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._version import MODEL_VERSION, __version__
from ..data.provenance import ROOT, utc_now
from ..graph.network import Network, Node
from ..simulate.engine import EngineInputs, EngineParams, ShockState, run_engine, systemic_importance
from ..simulate.portable import run_monte_carlo_portable, summarize_portable
from ..simulate.shocks import INTERVENTIONS, SHOCK_TYPES, Shock, apply_intervention, apply_shocks, capital_cost

SCENARIO_SCHEMA = "fcsim.scenario-result/1"
MC_SCHEMA = "fcsim.montecarlo-result/1"
IMPORTANCE_SCHEMA = "fcsim.importance-result/1"
SHOCK_FIELDS = ("type", "targets", "severity", "bp", "commodity", "sector", "label")
MC_DEFAULTS = {"n_paths": 1000, "seed": 20261127, "mode": "pd", "rho_global": 0.15, "rho_sector": 0.1,
               "pd_default": 0.02, "asset_vol_default": 0.08, "systemic_threshold": 0.1}
MAX_MC_PATHS = 20000


def default_data_dir() -> Path:
    """Directory with index.json and networks/: $FCSIM_DATA_DIR, else the repository's web/data."""
    return Path(os.environ.get("FCSIM_DATA_DIR") or ROOT / "web" / "data")


# ----------------------------------------------------------------------------- payload -> engine objects
def inputs_from_payload(p: dict) -> EngineInputs:
    e = p["engine"]
    n, K = len(e["ids"]), len(e["asset_names"])

    def dense(trip, r, c):
        M = np.zeros((r, c))
        for i, j, v in trip:
            M[i, j] = v
        return M

    def arr(a, fill=0.0):
        return np.array([fill if v is None else v for v in a], float)

    return EngineInputs(ids=e["ids"], names=e["names"], kind=e["kind"], equity=arr(e["equity"], np.inf),
                        total_assets=arr(e["total_assets"]), liquid=arr(e["liquid"]), revenue=arr(e["revenue"]),
                        margin=arr(e["margin"]), runnable=arr(e["runnable"]),
                        no_default=np.array(e["no_default"], bool), default_capacity=arr(e["default_capacity"]),
                        inventory_weeks=arr(e["inventory_weeks"]), A=dense(e["A"], n, n), F=dense(e["F"], n, n),
                        S=dense(e["S"], n, n), C=dense(e["C"], n, n), Dm=dense(e["Dm"], n, n), H=dense(e["H"], n, n),
                        holdings=dense(e["holdings"], n, K), depth=arr(e["depth"], np.inf), asset_names=e["asset_names"],
                        immune=np.array(e.get("immune") or [False] * n, bool))


def network_from_payload(p: dict) -> Network:
    """Nodes with their attributes (what the shock rules read); edges are already inside the engine matrices."""
    nodes = [Node(n["id"], n["name"], n["kind"], sector=n.get("sector", ""), attrs=n.get("attrs") or {})
             for n in p["nodes"]]
    return Network(p["id"], p["title"], nodes, [])


def params_from_payload(p: dict, overrides: dict | None = None) -> EngineParams:
    d = dict(p["params"])
    for k, v in (overrides or {}).items():
        if k not in EngineParams.__dataclass_fields__:
            raise ValueError(f"unknown parameter {k!r}; known: {', '.join(sorted(EngineParams.__dataclass_fields__))}")
        d[k] = v
    d["channels"] = tuple(d["channels"])
    return EngineParams(**d)


def resolve_shocks(p: dict, shocks: list[dict]) -> list[dict]:
    """Replace the preset placeholder ``__largest__`` by the node with the largest total assets."""
    ta = {n["id"]: (n.get("attrs") or {}).get("total_assets", 0) or 0 for n in p["nodes"]}
    out = []
    for s in shocks:
        s = dict(s)
        if s.get("targets") == ["__largest__"]:
            s["targets"] = [max(ta, key=ta.get)]
        out.append(s)
    return out


def mc_meta_from_payload(p: dict) -> dict:
    """Per-agent PD, asset volatility and sector index, built exactly as mcMeta() in web/js/views/montecarlo.js."""
    agents = [p["nodes"][k] for k in p["agents"]]

    def num(n, key):
        v = (n.get("attrs") or {}).get(key)
        return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None

    sectors = list(dict.fromkeys(n.get("sector") or "" for n in agents))
    return {"pd": [num(n, "pd") for n in agents], "asset_vol": [num(n, "asset_vol") for n in agents],
            "sector": [sectors.index(n.get("sector") or "") for n in agents]}


def _clean(v: Any) -> Any:
    """JSON-safe: numpy scalars to Python, non-finite floats to None."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return v


# ----------------------------------------------------------------------------- catalog
@dataclass
class LoadedNetwork:
    file: str
    payload: dict
    sha256: str
    inputs: EngineInputs = field(repr=False)
    net: Network = field(repr=False)

    @property
    def id(self) -> str:
        return self.payload["id"]

    def ref(self) -> dict:
        p = self.payload
        return {"id": p["id"], "file": self.file, "title": p["title"], "sha256": self.sha256, "as_of": p.get("as_of"),
                "generated_at_utc": p.get("generated_at_utc"), "model_version": p.get("model_version")}


class Catalog:
    """The exported networks: ``index.json`` plus ``networks/*.json`` (the same files the terminal loads)."""

    def __init__(self, data_dir: str | Path | None = None):
        self.dir = Path(data_dir) if data_dir else default_data_dir()
        idx = self.dir / "index.json"
        if not idx.exists():
            raise FileNotFoundError(f"no network catalog at {idx} (set FCSIM_DATA_DIR or pass data_dir; "
                                    "scripts/export_web.py writes it)")
        self.index = json.loads(idx.read_text(encoding="utf-8"))
        self._cache: dict[str, LoadedNetwork] = {}

    def list(self) -> list[dict]:
        return list(self.index["networks"])

    def entry(self, key: str) -> dict:
        k = key.removesuffix(".json")
        for e in self.index["networks"]:
            if k in (e["id"], e["file"].removesuffix(".json")):
                return e
        raise KeyError(f"unknown network {key!r}; known: {', '.join(e['id'] for e in self.index['networks'])}")

    def load(self, key: str) -> LoadedNetwork:
        e = self.entry(key)
        if e["file"] not in self._cache:
            raw = (self.dir / "networks" / e["file"]).read_bytes()
            p = json.loads(raw.decode("utf-8"))
            self._cache[e["file"]] = LoadedNetwork(e["file"], p, hashlib.sha256(raw).hexdigest(),
                                                   inputs_from_payload(p), network_from_payload(p))
        return self._cache[e["file"]]


# ----------------------------------------------------------------------------- runs
def _run_id(kind: str, ln: LoadedNetwork, request: dict) -> str:
    blob = json.dumps({"kind": kind, "network_sha256": ln.sha256, "model_version": MODEL_VERSION, "request": request},
                      sort_keys=True, default=str)
    return f"{kind}-{hashlib.sha256(blob.encode()).hexdigest()[:16]}"


def _envelope(schema: str, kind: str, ln: LoadedNetwork, request: dict) -> dict:
    return {"schema": schema, "run_id": _run_id(kind, ln, request), "created_at_utc": utc_now(),
            "model_version": MODEL_VERSION, "package_version": __version__, "result_type": "simulation",
            "network": ln.ref(), "request": request}


def parse_shocks(ln: LoadedNetwork, shocks: list[dict]) -> list[Shock]:
    out = []
    ids = set(ln.inputs.ids)
    for s in resolve_shocks(ln.payload, shocks):
        s["targets"] = list(s.get("targets") or [])
        unknown = set(s) - set(SHOCK_FIELDS)
        if unknown:
            raise ValueError(f"unknown shock field(s) {sorted(unknown)}; allowed: {', '.join(SHOCK_FIELDS)}")
        if s.get("type") not in SHOCK_TYPES:
            raise ValueError(f"unknown shock type {s.get('type')!r}; known: {', '.join(SHOCK_TYPES)}")
        bad = [t for t in s.get("targets") or [] if t not in ids]
        if bad:
            raise ValueError(f"unknown target node(s) {bad} in network {ln.id}")
        out.append(Shock(**s))
    return out


def preset_request(ln: LoadedNetwork, key: str | int) -> tuple[list[dict], dict]:
    """A network preset by index or by (case-insensitive) label substring: (shocks, parameter overrides)."""
    presets = ln.payload.get("presets") or []
    if isinstance(key, int) or str(key).isdigit():
        pr = presets[int(key)]
    else:
        hits = [p for p in presets if str(key).lower() in p["label"].lower()]
        if len(hits) != 1:
            raise KeyError(f"preset {key!r} matches {len(hits)} presets: {[p['label'] for p in presets]}")
        pr = hits[0]
    return pr["shocks"], dict(pr.get("params") or {})


def _intervene(ln: LoadedNetwork, prm: EngineParams, intervention: dict | None) -> tuple[EngineInputs, float]:
    if not intervention:
        return ln.inputs, 0.0
    kw = dict(intervention)
    kind = kw.pop("kind")
    if kind not in INTERVENTIONS:
        raise ValueError(f"unknown intervention {kind!r}; known: {', '.join(INTERVENTIONS)}")
    if kind == "capital_targeted" and "ranking" not in kw:
        kw["ranking"] = systemic_importance(ln.inputs, prm)["impact_equity_loss_pct"]
    after = apply_intervention(ln.inputs, kind, **kw)
    return after, capital_cost(ln.inputs, after)


def simulate(ln: LoadedNetwork, shocks: list[dict], params: dict | None = None,
             intervention: dict | None = None) -> dict:
    """One deterministic scenario: shocks at t = 0, then the multi-channel cascade until it stops."""
    request = {"shocks": shocks, "params": params or {}, "intervention": intervention}
    prm = params_from_payload(ln.payload, params)
    inp, extra = _intervene(ln, prm, intervention)
    st = apply_shocks(ln.net, inp, parse_shocks(ln, shocks), prm)
    res = run_engine(inp, st, prm, record_history=False)
    system = res.system(inp, st)
    fin = np.isfinite(inp.equity)
    nodes = []
    for i, nid in enumerate(inp.ids):
        e0 = float(inp.equity[i]) if fin[i] else None
        lost = float(min(max(res.loss[i], 0.0), inp.equity[i])) if fin[i] else None
        nodes.append({"id": nid, "name": inp.names[i], "kind": inp.kind[i], "defaulted": bool(res.defaulted[i]),
                      "default_round": int(res.default_round[i]) if res.defaulted[i] else None,
                      "cause": res.cause[i] or None, "equity_before": e0, "equity_lost": lost,
                      "equity_lost_pct": (lost / e0) if (e0 and lost is not None and e0 > 0) else None,
                      "capacity": float(res.capacity[i]), "activity": float(res.activity[i]),
                      "unmet_liquidity": float(res.unmet_liquidity[i]), "fire_sold": float(res.fire_sold[i])})
    out = _envelope(SCENARIO_SCHEMA, "scenario", ln, request)
    out.update({"params": prm.to_dict(), "system": system, "extra_capital": extra,
                "asset_prices": dict(zip(inp.asset_names, res.prices.tolist())), "nodes": nodes,
                "units": {"money": f"{ln.payload.get('currency', 'USD')} millions", "shares": "fractions (0.25 = 25%)"}})
    return _clean(out)


def monte_carlo(ln: LoadedNetwork, config: dict | None = None, params: dict | None = None,
                shocks: list[dict] | None = None, intervention: dict | None = None, include_paths: bool = False) -> dict:
    """Correlated fundamental defaults (Gaussian factor copula) on every path, then the cascade.

    Same generator and draw order as the terminal: the same seed gives the same paths in both."""
    cfg = dict(MC_DEFAULTS)
    for k, v in (config or {}).items():
        if k not in MC_DEFAULTS:
            raise ValueError(f"unknown Monte Carlo setting {k!r}; known: {', '.join(MC_DEFAULTS)}")
        cfg[k] = v
    cfg["n_paths"] = int(cfg["n_paths"])
    if not 1 <= cfg["n_paths"] <= MAX_MC_PATHS:
        raise ValueError(f"n_paths must be between 1 and {MAX_MC_PATHS}")
    if cfg["mode"] not in ("pd", "asset"):
        raise ValueError("mode must be 'pd' or 'asset'")
    if cfg["rho_global"] < 0 or cfg["rho_sector"] < 0 or cfg["rho_global"] + cfg["rho_sector"] >= 1:
        raise ValueError("need rho_global >= 0, rho_sector >= 0 and rho_global + rho_sector < 1")
    request = {"config": cfg, "params": params or {}, "shocks": shocks or [], "intervention": intervention}
    prm = params_from_payload(ln.payload, params)
    inp, extra = _intervene(ln, prm, intervention)
    base = apply_shocks(ln.net, inp, parse_shocks(ln, shocks), prm) if shocks else None
    mc = run_monte_carlo_portable(inp, prm, cfg, mc_meta_from_payload(ln.payload), base_shock=base)
    out = _envelope(MC_SCHEMA, "montecarlo", ln, request)
    out.update({"params": prm.to_dict(), "extra_capital": extra,
                "summary": summarize_portable(mc, cfg["systemic_threshold"]),
                "nodes": [{"id": nid, "name": inp.names[i], "p_default": mc["node_default_freq"][i],
                           "p_fundamental": mc["node_fundamental_freq"][i]} for i, nid in enumerate(inp.ids)]})
    if include_paths:
        out["paths"] = {k: mc[k] for k in ("n_defaults", "fundamental_defaults", "contagion_defaults", "equity_loss_pct")}
    return _clean(out)


def importance(ln: LoadedNetwork, params: dict | None = None) -> dict:
    """'What if node i defaults?' for every node: losses it causes others, and losses each node suffers."""
    request = {"params": params or {}}
    prm = params_from_payload(ln.payload, params)
    si = systemic_importance(ln.inputs, prm)
    rows = [{"id": nid, "name": ln.inputs.names[i], "kind": ln.inputs.kind[i],
             **{k: float(v[i]) for k, v in si.items()}} for i, nid in enumerate(ln.inputs.ids)]
    rows.sort(key=lambda r: -(r["impact_mean_rel_loss"] if np.isfinite(r["impact_mean_rel_loss"]) else -1.0))
    out = _envelope(IMPORTANCE_SCHEMA, "importance", ln, request)
    out.update({"params": prm.to_dict(), "nodes": rows, "definitions": {
        "impact_equity_loss_pct": "equity the other defaultable nodes lose when this node defaults, share of their total",
        "impact_mean_rel_loss": "average over the other nodes of the share of own equity lost (each node weighted equally)",
        "impact_max_rel_loss": "largest share of own equity lost by any other node",
        "impact_defaults": "number of other nodes that default",
        "vulnerability": "share of own equity lost, averaged over every other node's default"}})
    return _clean(out)
