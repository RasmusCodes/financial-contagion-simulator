"""Typed, multi-layer financial network.

A :class:`Network` holds nodes (institutions, companies, governments, asset classes, industries) and typed,
directed edges (relationships). Every edge carries a verification level and its sources, so that verified
relationships, official statistics, derived estimates and hypothetical links are never mixed silently.

Direction convention (used everywhere in this package)
------------------------------------------------------
An edge ``source -> target`` reads as the relationship's natural sentence:

=====================  =========================================  =================================================
type                   sentence                                   who is exposed to whom
=====================  =========================================  =================================================
loan / interbank       source lends to target                     source (creditor) is exposed to target's default
credit_facility        source commits a credit line to target     source exposed if drawn; target depends on funding
bond_holding           source holds bonds issued by target        source exposed to target's default
equity_holding         source holds shares of target              source exposed to target's equity value
deposit                source keeps deposits at target (a bank)   source exposed; target depends on the funding
supply                 source sells inputs to target              target depends on source's output (supply shock
                                                                  flows source -> target); source depends on target's
                                                                  purchases (demand shock flows target -> source)
contract               source provides capacity/services to       as supply, plus source's revenue backlog depends
                       target under a disclosed contract          on target's ability to pay
guarantee              source guarantees obligations of target    source exposed to target's default
ownership              source owns target                         source exposed to target's equity value
government_support     source (a government) supports target     target depends on source
asset_holding          source holds asset class target            fire-sale layer: source marked to target's price
io_flow                industry source sells to industry target   input-output layer
=====================  =========================================  =================================================

Matrices built from a network use ``W[i, j] = amount of edges i -> j``. The *exposure* matrix of the credit
channel is therefore ``A[i, j]`` = exposure of creditor i to obligor j, and losses flow against the edge
direction (from the defaulting obligor j back to its creditor i).

Node kinds vs roles: the specification lists banks, financial institutions, public companies, suppliers,
customers, lenders, funds and governments. *Supplier*, *customer* and *lender* are roles that follow from
edges (a company can be both supplier and customer), so a node has one ``kind`` and its roles are derived
by :meth:`Network.roles`.
"""
from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

NODE_KINDS: dict[str, str] = {
    "bank": "Deposit-taking bank, bank holding company or a national banking system",
    "nonbank_financial": "Financial institution that is not a bank: broker-dealer, insurer, private-credit lender",
    "company": "Non-financial company (attrs.listed says whether it is publicly listed)",
    "fund": "Investment fund or asset manager acting as a holder of securities",
    "government": "Government, government agency or central bank",
    "asset_class": "Traded asset class in the fire-sale layer",
    "industry": "Industry of an input-output table",
}

EDGE_TYPES: dict[str, str] = {
    "loan": "source lends to target",
    "interbank": "source bank lends to target bank",
    "credit_facility": "source commits a credit facility to target",
    "bond_holding": "source holds bonds issued by target",
    "equity_holding": "source holds shares of target",
    "deposit": "source keeps deposits at target",
    "supply": "source sells inputs to target",
    "contract": "source provides capacity or services to target under a disclosed contract",
    "guarantee": "source guarantees obligations of target",
    "ownership": "source owns target",
    "government_support": "source (government) supports target with grants, loans or guarantees",
    "asset_holding": "source holds asset class target",
    "io_flow": "industry source sells intermediate inputs to industry target",
}

VERIFICATION: dict[str, str] = {
    "filed_quantified": "Counterparty named and amount or share stated in a regulatory filing",
    "filed_named": "Counterparty named in a regulatory filing; amount not stated",
    "filed_anonymized": "Amount stated in a filing for an unnamed counterparty; the identity shown is an attribution",
    "official_statistics": "From an official statistical or supervisory dataset (FDIC, BIS, BEA)",
    "company_release": "Company press release or investor material that is not an SEC filing",
    "press_reported": "Reported by the press; not confirmed in a filing",
    "derived": "Computed by this project from data (reconstruction, allocation of a total across lenders)",
    "hypothetical": "Assumed for a scenario; not a claim about the world",
}

# Verification levels that count as evidence of a real relationship.
VERIFIED_LEVELS = ("filed_quantified", "filed_named", "official_statistics")

# Channels and the edge types that feed them (see fcsim.simulate.engine).
CREDIT_TYPES = ("loan", "interbank", "credit_facility", "bond_holding", "deposit", "guarantee")
FUNDING_TYPES = ("loan", "interbank", "credit_facility", "deposit")
EQUITY_TYPES = ("equity_holding", "ownership")
SUPPLY_TYPES = ("supply", "contract")


@dataclass
class Source:
    """Where a fact comes from. ``quote`` is the verbatim sentence that supports the fact."""
    doc: str = ""                 # e.g. "Skyworks 10-K FY2025"
    url: str = ""
    accession: str = ""           # SEC accession number when applicable
    date: str = ""                # filing or publication date (YYYY-MM-DD)
    quote: str = ""
    note: str = ""


@dataclass
class Node:
    id: str
    name: str
    kind: str
    sector: str = ""
    country: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)      # balance sheet and model inputs
    attr_sources: dict[str, str] = field(default_factory=dict)  # attribute -> provenance label

    def __post_init__(self) -> None:
        if self.kind not in NODE_KINDS:
            raise ValueError(f"node {self.id}: unknown kind {self.kind!r}")


@dataclass
class Edge:
    source: str
    target: str
    type: str
    amount: float | None = None        # in the network's currency unit (USD millions unless stated)
    share_of_source: float | None = None   # e.g. share of the supplier's revenue that this customer accounts for
    share_of_target: float | None = None   # e.g. share of the customer's inputs bought from this supplier
    verification: str = "hypothetical"
    as_of: str = ""
    sources: list[Source] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)  # e.g. criticality, maturity, committed vs drawn

    def __post_init__(self) -> None:
        if self.type not in EDGE_TYPES:
            raise ValueError(f"edge {self.source}->{self.target}: unknown type {self.type!r}")
        if self.verification not in VERIFICATION:
            raise ValueError(f"edge {self.source}->{self.target}: unknown verification {self.verification!r}")
        self.sources = [s if isinstance(s, Source) else Source(**s) for s in self.sources]


@dataclass
class Network:
    id: str
    title: str
    nodes: list[Node]
    edges: list[Edge]
    description: str = ""
    as_of: str = ""
    currency: str = "USD millions"
    provenance: dict[str, Any] = field(default_factory=dict)

    # ----------------------------------------------------------------- structure
    def __post_init__(self) -> None:
        self._index: dict[str, int] = {}
        self.reindex()

    def reindex(self) -> None:
        ids = [n.id for n in self.nodes]
        dup = [k for k, c in Counter(ids).items() if c > 1]
        if dup:
            raise ValueError(f"duplicate node ids: {dup[:5]}")
        self._index = {nid: i for i, nid in enumerate(ids)}
        missing = {e.source for e in self.edges if e.source not in self._index} | \
                  {e.target for e in self.edges if e.target not in self._index}
        if missing:
            raise ValueError(f"edges reference unknown nodes: {sorted(missing)[:5]}")

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def ids(self) -> list[str]:
        return [n.id for n in self.nodes]

    def index(self, node_id: str) -> int:
        return self._index[node_id]

    def node(self, node_id: str) -> Node:
        return self.nodes[self._index[node_id]]

    # ----------------------------------------------------------------- matrices
    def matrix(self, types: Iterable[str] | None = None, *, value: str = "amount",
               levels: Iterable[str] | None = None, default: float = 0.0) -> np.ndarray:
        """Dense ``W[i, j]`` = sum over edges i -> j of the requested value.

        ``value`` is ``"amount"``, ``"share_of_source"``, ``"share_of_target"``, ``"binary"`` or an edge attr.
        Edges whose value is missing contribute ``default`` (use a positive default to keep them as links).
        """
        types = set(types) if types is not None else None
        levels = set(levels) if levels is not None else None
        W = np.zeros((self.n, self.n))
        for e in self.edges:
            if types is not None and e.type not in types:
                continue
            if levels is not None and e.verification not in levels:
                continue
            if value == "binary":
                v = 1.0
            elif value in ("amount", "share_of_source", "share_of_target"):
                v = getattr(e, value)
            else:
                v = e.attrs.get(value)
            v = default if v is None else float(v)
            W[self._index[e.source], self._index[e.target]] += v
        return W

    def attr(self, name: str, default: float = np.nan) -> np.ndarray:
        """Node attribute as a float array (missing -> default)."""
        out = np.full(self.n, default, dtype=float)
        for i, nd in enumerate(self.nodes):
            v = nd.attrs.get(name)
            if v is not None:
                out[i] = float(v)
        return out

    def kinds(self) -> np.ndarray:
        return np.array([n.kind for n in self.nodes])

    def roles(self) -> dict[str, set[str]]:
        """Roles implied by edges: supplier, customer, lender, borrower, holder, issuer, guarantor ..."""
        out: dict[str, set[str]] = defaultdict(set)
        role_map = {
            "loan": ("lender", "borrower"), "interbank": ("lender", "borrower"),
            "credit_facility": ("lender", "borrower"), "bond_holding": ("bondholder", "issuer"),
            "equity_holding": ("shareholder", "issuer"), "deposit": ("depositor", "deposit_taker"),
            "supply": ("supplier", "customer"), "contract": ("supplier", "customer"),
            "guarantee": ("guarantor", "guaranteed"), "ownership": ("parent", "subsidiary"),
            "government_support": ("supporter", "supported"), "asset_holding": ("holder", "asset"),
            "io_flow": ("supplier", "customer"),
        }
        for e in self.edges:
            a, b = role_map[e.type]
            out[e.source].add(a)
            out[e.target].add(b)
        return {k: v for k, v in out.items()}

    # ----------------------------------------------------------------- filters
    def subnetwork(self, node_ids: Iterable[str], *, id: str | None = None, title: str | None = None) -> "Network":
        keep = set(node_ids)
        nodes = [copy.deepcopy(n) for n in self.nodes if n.id in keep]
        edges = [copy.deepcopy(e) for e in self.edges if e.source in keep and e.target in keep]
        return Network(id=id or self.id, title=title or self.title, nodes=nodes, edges=edges,
                       description=self.description, as_of=self.as_of, currency=self.currency,
                       provenance=copy.deepcopy(self.provenance))

    def filter_edges(self, *, types: Iterable[str] | None = None, levels: Iterable[str] | None = None,
                     drop_isolated: bool = False) -> "Network":
        types = set(types) if types is not None else None
        levels = set(levels) if levels is not None else None
        edges = [copy.deepcopy(e) for e in self.edges
                 if (types is None or e.type in types) and (levels is None or e.verification in levels)]
        nodes = [copy.deepcopy(n) for n in self.nodes]
        if drop_isolated:
            used = {e.source for e in edges} | {e.target for e in edges}
            nodes = [n for n in nodes if n.id in used]
        return Network(id=self.id, title=self.title, nodes=nodes, edges=edges, description=self.description,
                       as_of=self.as_of, currency=self.currency, provenance=copy.deepcopy(self.provenance))

    # ----------------------------------------------------------------- summaries
    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id, "nodes": self.n, "edges": len(self.edges),
            "node_kinds": dict(Counter(n.kind for n in self.nodes)),
            "edge_types": dict(Counter(e.type for e in self.edges)),
            "verification": dict(Counter(e.verification for e in self.edges)),
        }

    # ----------------------------------------------------------------- io
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "fcsim.network/1", "id": self.id, "title": self.title, "description": self.description,
            "as_of": self.as_of, "currency": self.currency, "provenance": self.provenance,
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [_edge_dict(e) for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Network":
        nodes = [Node(**n) for n in d["nodes"]]
        edges = [Edge(**{k: v for k, v in e.items()}) for e in d["edges"]]
        return cls(id=d["id"], title=d.get("title", d["id"]), nodes=nodes, edges=edges,
                   description=d.get("description", ""), as_of=d.get("as_of", ""),
                   currency=d.get("currency", "USD millions"), provenance=d.get("provenance", {}))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, default=_json_default), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Network":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_networkx(self, types: Iterable[str] | None = None, value: str = "amount"):
        """networkx.DiGraph with summed weights (used only to cross-check our own algorithms)."""
        import networkx as nx
        W = self.matrix(types, value=value, default=1.0)
        G = nx.DiGraph()
        G.add_nodes_from(range(self.n))
        for i, j in zip(*np.nonzero(W)):
            G.add_edge(int(i), int(j), weight=float(W[i, j]))
        return G


def _edge_dict(e: Edge) -> dict[str, Any]:
    d = asdict(e)
    # drop empty optional fields to keep exports compact
    return {k: v for k, v in d.items() if v not in (None, "", [], {})} | {"source": e.source, "target": e.target,
                                                                         "type": e.type,
                                                                         "verification": e.verification}


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")
