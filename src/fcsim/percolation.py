"""Percolation on networks (derivations: docs/math/04-percolation.md).

* Newman-Ziff (2001): bond or site percolation for every occupation level in one pass with union-find,
  then a binomial convolution turns "exactly m occupied" into "each occupied with probability p".
* Generating functions for configuration-model networks: giant-component size and the Molloy-Reed
  threshold for any degree distribution; closed forms for Erdos-Renyi graphs.
* Gai-Kapadia (2010) contagion as percolation on vulnerable banks: analytic cascade condition, the
  probability of a global cascade, and a Monte Carlo counterpart on random directed networks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

from .graph.algorithms import UnionFind
from .markov import binomial_weights


# ----------------------------------------------------------------------------- random graphs
def erdos_renyi_edges(n: int, z: float, rng: np.random.Generator, directed: bool = False) -> np.ndarray:
    """G(n, p) with mean degree z (p = z/(n-1)); returns an (m, 2) edge array."""
    p = z / (n - 1)
    if directed:
        M = rng.random((n, n)) < p
        np.fill_diagonal(M, False)
        return np.argwhere(M)
    iu = np.triu_indices(n, 1)
    keep = rng.random(len(iu[0])) < p
    return np.column_stack([iu[0][keep], iu[1][keep]])


def configuration_model_edges(degrees: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Erased configuration model: pair edge stubs at random, drop self-loops and multi-edges."""
    deg = np.asarray(degrees, int).copy()
    if deg.sum() % 2:
        deg[rng.integers(len(deg))] += 1
    stubs = np.repeat(np.arange(len(deg)), deg)
    rng.shuffle(stubs)
    pairs = stubs.reshape(-1, 2)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = np.sort(pairs, axis=1)
    return np.unique(pairs, axis=0)


# ----------------------------------------------------------------------------- Newman-Ziff
@dataclass
class PercolationCurve:
    p: np.ndarray            # occupation probabilities
    giant: np.ndarray        # mean largest-cluster fraction at p
    giant_canonical: np.ndarray  # mean largest-cluster fraction with exactly m occupied (m = 0..M)


def newman_ziff(n: int, edges: np.ndarray, *, mode: str = "bond", runs: int = 50,
                p_grid: np.ndarray | None = None, seed: int = 0) -> PercolationCurve:
    """Largest-cluster size as a function of the occupation probability.

    One run: occupy bonds (or sites) one by one in random order; union-find merges clusters in nearly
    O(1) each, so the whole curve S_m, m = 0..M, costs O(M) instead of O(M) per value of p.
    Grand canonical transform: S(p) = sum_m Binom(M, m, p) S_m.
    """
    rng = np.random.default_rng(seed)
    edges = np.asarray(edges, int)
    if mode == "bond":
        M = len(edges)
    elif mode == "site":
        M = n
        nbrs: list[list[int]] = [[] for _ in range(n)]
        for a, b in edges:
            nbrs[a].append(b)
            nbrs[b].append(a)
    else:
        raise ValueError(mode)
    S = np.zeros(M + 1)
    for _ in range(runs):
        uf = UnionFind(n)
        largest = 1 if mode == "bond" else 0
        curve = np.zeros(M + 1)
        curve[0] = largest / n if mode == "bond" else 0.0
        order = rng.permutation(M)
        occupied = np.zeros(n, dtype=bool)
        for m, k in enumerate(order, start=1):
            if mode == "bond":
                a, b = edges[k]
                r = uf.union(int(a), int(b))
                largest = max(largest, int(uf.size[r]))
            else:
                occupied[k] = True
                r = uf.find(int(k))
                for w in nbrs[k]:
                    if occupied[w]:
                        r = uf.union(int(k), int(w))
                largest = max(largest, int(uf.size[uf.find(int(k))]))
            curve[m] = largest / n
        S += curve
    S /= runs
    if p_grid is None:
        p_grid = np.linspace(0, 1, 101)
    giant = np.array([binomial_weights(M, float(p)) @ S for p in p_grid])
    return PercolationCurve(p=np.asarray(p_grid), giant=giant, giant_canonical=S)


# ----------------------------------------------------------------------------- generating functions
def _pgf(pk: np.ndarray, x: float) -> float:
    k = np.arange(len(pk))
    return float(np.sum(pk * x ** k))


def _pgf1(pk: np.ndarray, x: float) -> float:
    """G1(x) = G0'(x) / G0'(1): pgf of excess degree (degree of a node reached along an edge, minus 1)."""
    k = np.arange(len(pk))
    mean = float(np.sum(k * pk))
    return float(np.sum(k[1:] * pk[1:] * x ** (k[1:] - 1)) / mean)


def molloy_reed_threshold(pk: np.ndarray) -> float:
    """Bond-percolation threshold phi_c = <k> / (<k^2> - <k>) = 1 / G1'(1)."""
    k = np.arange(len(pk))
    m1 = float(np.sum(k * pk))
    m2 = float(np.sum(k * k * pk))
    return m1 / (m2 - m1) if m2 > m1 else np.inf


def giant_component_gf(pk: np.ndarray, phi: float, mode: str = "bond", tol: float = 1e-13) -> float:
    """Giant-component fraction from u = 1 - phi + phi G1(u):  bond S = 1 - G0(u), site S = phi (1 - G0(u)).

    u is the probability that the node at the end of a randomly chosen edge is NOT connected to the giant
    component through that edge. u = 1 is always a solution; the giant component exists when a second
    solution u < 1 appears, i.e. when phi G1'(1) > 1. Iterating from u = 0 converges to the smallest root.
    """
    u = 0.0
    for _ in range(100_000):
        u_new = 1 - phi + phi * _pgf1(pk, u)
        if abs(u_new - u) < tol:
            u = u_new
            break
        u = u_new
    g0 = _pgf(pk, u)
    return (1 - g0) if mode == "bond" else phi * (1 - g0)


def poisson_pk(z: float, kmax: int | None = None) -> np.ndarray:
    kmax = kmax or int(z + 12 * np.sqrt(z + 1) + 20)
    pk = poisson.pmf(np.arange(kmax + 1), z)
    return pk / pk.sum()


def er_giant_component(z: float) -> float:
    """Erdos-Renyi giant component: S = 1 - exp(-z S) (the bond case of the general formula with G0=G1)."""
    if z <= 1:
        return 0.0
    S = 0.5
    for _ in range(10_000):
        S_new = 1 - np.exp(-z * S)
        if abs(S_new - S) < 1e-15:
            break
        S = S_new
    return float(S)


# ----------------------------------------------------------------------------- Gai-Kapadia contagion
def gk_vulnerability(j: np.ndarray, interbank_assets: float, capital: float) -> np.ndarray:
    """A bank with j equal exposures of size A/j fails after ONE counterparty default (zero recovery)
    iff A/j >= K, i.e. j <= A/K (a loss that exactly uses up capital counts as default, the same rule as
    fcsim.models.threshold). Banks with no exposures (j = 0) cannot be hit."""
    j = np.asarray(j)
    with np.errstate(divide="ignore"):
        return ((j >= 1) & (interbank_assets / np.maximum(j, 1) >= capital * (1 - 1e-12))).astype(float)


def gk_analytic(z: float, interbank_share: float = 0.20, capital_ratio: float = 0.04) -> dict[str, float]:
    """Cascade condition and global-cascade probability for a directed Erdos-Renyi interbank network.

    Contagion travels from a defaulting borrower to its creditors. Following an edge reaches a creditor
    with j debtors with probability j p_j / z. With independent Poisson(z) in- and out-degrees:
      * branching factor  G'(1) = sum_j j v_j p_j            (global cascades possible iff > 1)
      * u = 1 - w + w exp(-z (1 - u)),  w = sum_j j v_j p_j / z  (prob. an edge does NOT lead to a cascade)
      * Pr(global cascade from one random initial default) = 1 - exp(-z (1 - u)).
    Balance-sheet ratios are per unit of total assets (A = interbank_share, K = capital_ratio).
    """
    pk = poisson_pk(z)
    j = np.arange(len(pk))
    v = gk_vulnerability(j, interbank_share, capital_ratio)
    branching = float(np.sum(j * v * pk))
    w = branching / z if z > 0 else 0.0
    u = 0.0
    for _ in range(100_000):
        u_new = 1 - w + w * np.exp(-z * (1 - u))
        if abs(u_new - u) < 1e-14:
            break
        u = u_new
    p_global = float(1 - np.exp(-z * (1 - u))) if branching > 1 else 0.0
    return {"z": z, "branching": branching, "p_global_cascade": p_global,
            "vulnerable_share": float(np.sum(v * pk))}


def gk_simulate(n: int, z: float, *, interbank_share: float = 0.20, capital_ratio: float = 0.04,
                trials: int = 200, seed: int = 0, global_threshold: float = 0.05) -> dict[str, float]:
    """Monte Carlo of the Gai-Kapadia model: new random network per trial, one random bank defaults.

    Each bank has total assets 1, interbank assets A split equally over its debtors (zero if it has none),
    capital K, zero recovery. Iterate: a bank fails when its losses on failed debtors reach its capital.
    """
    from .models.threshold import threshold_cascade
    rng = np.random.default_rng(seed)
    sizes = np.zeros(trials)
    for t in range(trials):
        E = erdos_renyi_edges(n, z, rng, directed=True)  # row = creditor, col = debtor
        Adj = np.zeros((n, n))
        Adj[E[:, 0], E[:, 1]] = 1.0
        j = Adj.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.where(j[:, None] > 0, Adj * (interbank_share / np.maximum(j, 1))[:, None], 0.0)
        init = np.zeros(n, dtype=bool)
        init[rng.integers(n)] = True
        res = threshold_cascade(X, np.full(n, capital_ratio), init, lgd=1.0)
        sizes[t] = res.defaulted.sum() / n
    glob = sizes >= global_threshold
    return {"z": z, "p_global_cascade": float(glob.mean()),
            "extent_given_global": float(sizes[glob].mean()) if glob.any() else 0.0,
            "mean_size": float(sizes.mean()), "trials": trials}
