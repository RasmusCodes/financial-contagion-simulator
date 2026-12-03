"""Export networks for the browser terminal (schema fcsim.web-network/1, documented in docs/SCHEMAS.md).

The payload carries display data (nodes with layout coordinates, edges with verification and sources), the
engine inputs in the exact order the JavaScript engine expects, default parameters and scenario presets.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .._version import MODEL_VERSION, __version__
from ..data.provenance import utc_now, write_text_lf
from ..graph.network import Network
from ..simulate.engine import EngineParams, inputs_from_network


def layout(net: Network, seed: int = 7, iterations: int = 300) -> np.ndarray:
    """Spring layout (networkx, seeded) on the undirected weighted projection, scaled to [0.04, 0.96]^2."""
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(net.n))
    idx = {nd.id: k for k, nd in enumerate(net.nodes)}
    for e in net.edges:
        a, b = idx[e.source], idx[e.target]
        if a == b:
            continue
        w = np.log1p(abs(e.amount or 1.0))
        if G.has_edge(a, b):
            G[a][b]["weight"] += w
        else:
            G.add_edge(a, b, weight=w)
    pos = nx.spring_layout(G, seed=seed, iterations=iterations, weight="weight", k=1.6 / np.sqrt(max(net.n, 1)))
    P = np.array([pos[k] for k in range(net.n)])
    lo, hi = P.min(0), P.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return 0.04 + 0.92 * (P - lo) / span


def _num(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {k: _num(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_num(x) for x in v]
    return v


def export(net: Network, out: Path, presets: list[dict] | None = None, params: EngineParams | None = None,
           notes: list[str] | None = None) -> dict:
    params = params or EngineParams()
    P = layout(net)
    inp = inputs_from_network(net, params)
    idx = {nd.id: k for k, nd in enumerate(net.nodes)}
    nodes = []
    for k, nd in enumerate(net.nodes):
        nodes.append({"id": nd.id, "name": nd.name, "kind": nd.kind, "sector": nd.sector, "country": nd.country,
                      "x": round(float(P[k, 0]), 4), "y": round(float(P[k, 1]), 4), "attrs": _num(nd.attrs),
                      "attr_sources": nd.attr_sources})
    edges = []
    for e in net.edges:
        d = {"s": idx[e.source], "t": idx[e.target], "type": e.type, "ver": e.verification}
        if e.amount is not None:
            d["amount"] = _num(e.amount)
        if e.share_of_source is not None:
            d["share_s"] = _num(e.share_of_source)
        if e.share_of_target is not None:
            d["share_t"] = _num(e.share_of_target)
        if e.as_of:
            d["as_of"] = e.as_of
        if e.attrs:
            d["attrs"] = _num(e.attrs)
        if e.sources:
            d["src"] = [{k: v for k, v in s.__dict__.items() if v} for s in e.sources]
        edges.append(d)
    payload = {
        "schema": "fcsim.web-network/1", "id": net.id, "title": net.title, "description": net.description,
        "as_of": net.as_of, "currency": net.currency, "generated_at_utc": utc_now(), "model_version": MODEL_VERSION,
        "package_version": __version__, "summary": net.summary(), "nodes": nodes, "edges": edges,
        "agents": [idx[i] for i in inp.ids], "engine": inp.to_dict(), "params": params.to_dict(),
        "presets": presets or [], "notes": notes or [], "provenance": _num(net.provenance),
    }
    write_text_lf(out, json.dumps(payload, separators=(",", ":")))
    return payload
