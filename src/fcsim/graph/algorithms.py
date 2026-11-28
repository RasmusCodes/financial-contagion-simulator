"""Graph algorithms on weighted adjacency matrices, written from scratch.

Convention: ``W[i, j] > 0`` means a directed edge i -> j with weight ``W[i, j]``. Diagonal entries are ignored
unless stated. The derivations are in docs/math/01-graphs.md; tests compare every function with networkx.

Contents
--------
* degrees and strengths, density, reciprocity
* strongly connected components (Tarjan, iterative) and weak components (union-find)
* bow-tie decomposition (core = largest SCC, IN, OUT, other)
* local clustering coefficient and degree assortativity (undirected view)
* Dijkstra shortest paths, strongest (max-product) paths and enumeration of exposure paths
* walk decomposition of the Leontief-type inverse (I - Lambda)^-1 into direct and indirect exposure
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------- basic statistics
def _offdiag(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=float).copy()
    np.fill_diagonal(W, 0.0)
    return W


def degrees(W: np.ndarray) -> dict[str, np.ndarray]:
    """In/out degree (number of links) and in/out strength (sum of weights)."""
    W = _offdiag(W)
    B = W != 0
    return {"out_degree": B.sum(1).astype(int), "in_degree": B.sum(0).astype(int),
            "out_strength": W.sum(1), "in_strength": W.sum(0)}


def density(W: np.ndarray) -> float:
    """Share of the n(n-1) possible directed links that exist."""
    n = W.shape[0]
    return float((_offdiag(W) != 0).sum() / (n * (n - 1))) if n > 1 else 0.0


def reciprocity(W: np.ndarray) -> float:
    """Share of directed links whose reverse link also exists (networkx.reciprocity convention)."""
    B = _offdiag(W) != 0
    m = B.sum()
    return float((B & B.T).sum() / m) if m else 0.0


# ----------------------------------------------------------------------------- components
def adjacency_lists(W: np.ndarray) -> list[list[int]]:
    B = _offdiag(W) != 0
    return [list(np.flatnonzero(B[i])) for i in range(B.shape[0])]


def strongly_connected_components(W: np.ndarray) -> list[list[int]]:
    """Tarjan's algorithm, iterative so that long chains do not hit Python's recursion limit.

    Each node gets a DFS index and a low-link = smallest index reachable through its DFS subtree plus one
    back edge to a node still on the stack. A node whose low-link equals its own index is the root of an
    SCC; popping the stack down to it yields the component. O(n + m).
    """
    adj = adjacency_lists(W)
    n = len(adj)
    counter = 0
    idx = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    comps: list[list[int]] = []
    for s in range(n):
        if idx[s] != -1:
            continue
        work = [(s, 0)]
        while work:
            v, pi = work[-1]
            if pi == 0 and idx[v] == -1:
                idx[v] = low[v] = counter
                counter += 1
                stack.append(v)
                on_stack[v] = True
            children = adj[v]
            descended = False
            while pi < len(children):
                w = children[pi]
                pi += 1
                if idx[w] == -1:
                    work[-1] = (v, pi)
                    work.append((w, 0))
                    descended = True
                    break
                if on_stack[w]:
                    low[v] = min(low[v], idx[w])
            if descended:
                continue
            work.pop()
            if work:
                u = work[-1][0]
                low[u] = min(low[u], low[v])
            if low[v] == idx[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    comp.append(w)
                    if w == v:
                        break
                comps.append(sorted(comp))
    return comps


class UnionFind:
    """Disjoint sets with path halving and union by size (used by weak components and Newman-Ziff)."""

    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=np.int64)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return int(x)

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return ra


def weakly_connected_components(W: np.ndarray) -> list[list[int]]:
    n = W.shape[0]
    uf = UnionFind(n)
    for i, j in zip(*np.nonzero(_offdiag(W))):
        uf.union(int(i), int(j))
    groups: dict[int, list[int]] = {}
    for v in range(n):
        groups.setdefault(uf.find(v), []).append(v)
    return sorted(groups.values(), key=lambda c: (-len(c), c[0]))


def _reach(adj: list[list[int]], starts: list[int]) -> set[int]:
    seen = set(starts)
    frontier = list(starts)
    while frontier:
        v = frontier.pop()
        for w in adj[v]:
            if w not in seen:
                seen.add(w)
                frontier.append(w)
    return seen


def bowtie(W: np.ndarray) -> dict[str, list[int]]:
    """Bow-tie decomposition around the largest strongly connected component.

    core: largest SCC; in: can reach the core but is not in it; out: reachable from the core;
    other: tendrils, tubes and disconnected nodes. In a credit network, losses travel against the lending
    direction, so a default in OUT can still hit the core's creditors.
    """
    comps = strongly_connected_components(W)
    core = max(comps, key=len)
    adj = adjacency_lists(W)
    radj = adjacency_lists(np.asarray(W).T)
    down = _reach(adj, core)
    up = _reach(radj, core)
    core_s = set(core)
    out = sorted(down - core_s)
    inn = sorted(up - core_s)
    other = sorted(set(range(W.shape[0])) - core_s - set(out) - set(inn))
    return {"core": sorted(core), "in": inn, "out": out, "other": other}


# ----------------------------------------------------------------------------- clustering, assortativity
def clustering(W: np.ndarray) -> np.ndarray:
    """Local clustering of the undirected, unweighted view: C_i = (A^3)_ii / (k_i (k_i - 1)).

    (A^3)_ii counts closed walks of length 3 from i, i.e. twice the number of triangles through i.
    """
    B = (_offdiag(W) != 0)
    A = (B | B.T).astype(float)
    k = A.sum(1)
    tri2 = np.einsum("ij,jk,ki->i", A, A, A)  # (A^3)_ii without forming A^3
    denom = k * (k - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(denom > 0, tri2 / denom, 0.0)
    return c


def degree_assortativity(W: np.ndarray) -> float:
    """Pearson correlation of degrees at the two ends of each undirected edge (Newman 2002)."""
    B = (_offdiag(W) != 0)
    A = B | B.T
    k = A.sum(1).astype(float)
    i, j = np.nonzero(np.triu(A, 1))
    if len(i) == 0:
        return float("nan")
    x = np.concatenate([k[i], k[j]])  # symmetric: count each edge in both orientations
    y = np.concatenate([k[j], k[i]])
    return float(np.corrcoef(x, y)[0, 1])


# ----------------------------------------------------------------------------- paths
def dijkstra(cost: np.ndarray, source: int) -> tuple[np.ndarray, np.ndarray]:
    """Single-source shortest paths for non-negative edge costs (np.inf = no edge).

    Returns (dist, predecessor). O((n + m) log n) with a binary heap.
    """
    n = cost.shape[0]
    dist = np.full(n, np.inf)
    pred = np.full(n, -1, dtype=int)
    dist[source] = 0.0
    heap = [(0.0, source)]
    done = np.zeros(n, dtype=bool)
    while heap:
        d, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = True
        row = cost[v]
        for w in np.flatnonzero(np.isfinite(row)):
            if w == v:
                continue
            nd = d + row[w]
            if nd < dist[w]:
                dist[w] = nd
                pred[w] = v
                heapq.heappush(heap, (nd, int(w)))
    return dist, pred


def path_from_pred(pred: np.ndarray, source: int, target: int) -> list[int]:
    if source == target:
        return [source]
    if pred[target] < 0:
        return []
    path = [target]
    while path[-1] != source:
        path.append(int(pred[path[-1]]))
    return path[::-1]


def strongest_path(Lam: np.ndarray, source: int, target: int) -> tuple[list[int], float]:
    """Path maximising the product of weights in (0, 1].

    max prod w  <=>  min sum -log w, so Dijkstra on costs -log w (non-negative when w <= 1) finds it.
    Used for "how is source exposed to target": ``Lam[i, j]`` is the fraction of i's equity lost if j
    loses everything, and a path i -> k -> j multiplies those fractions.
    """
    L = np.clip(np.asarray(Lam, float), 0.0, 1.0)
    with np.errstate(divide="ignore"):
        cost = np.where(L > 0, -np.log(L), np.inf)
    np.fill_diagonal(cost, np.inf)
    dist, pred = dijkstra(cost, source)
    p = path_from_pred(pred, source, target)
    return p, float(np.exp(-dist[target])) if p else 0.0


@dataclass
class ExposurePath:
    nodes: list[int]
    strength: float       # product of Lam weights along the path


def exposure_paths(Lam: np.ndarray, source: int, target: int, *, max_len: int = 4, min_strength: float = 1e-4,
                   top: int = 10, max_paths: int = 200_000) -> list[ExposurePath]:
    """Enumerate simple paths source -> ... -> target with product weight >= min_strength (DFS with pruning).

    Weights below 1 shrink along a path, so the pruning bound is exact: once a partial product is below
    ``min_strength`` no extension can rise above it.
    """
    L = np.asarray(Lam, float)
    found: list[ExposurePath] = []
    stack = [(source, [source], 1.0)]
    visited_count = 0
    while stack and visited_count < max_paths:
        v, path, s = stack.pop()
        visited_count += 1
        if len(path) - 1 >= max_len:
            continue
        for w in np.flatnonzero(L[v] > 0):
            if w in path:
                continue
            s2 = s * min(1.0, L[v, w])
            if s2 < min_strength:
                continue
            if w == target:
                found.append(ExposurePath(path + [int(w)], s2))
            else:
                stack.append((int(w), path + [int(w)], s2))
    found.sort(key=lambda p: -p.strength)
    return found[:top]


def walk_decomposition(Lam: np.ndarray, max_len: int = 6) -> dict[str, np.ndarray]:
    """Split the total linear exposure sum_k Lam^k into direct (k=1) and indirect (k>=2) parts.

    When the spectral radius rho(Lam) < 1 the Neumann series sum_{k>=0} Lam^k converges to (I - Lam)^-1,
    so the total exposure of i to j (all walks) is ((I - Lam)^-1 - I)[i, j]. Returning the partial sums
    shows how fast the series converges (a visual check of the stability condition rho < 1).
    """
    L = np.asarray(Lam, float)
    n = L.shape[0]
    rho = float(np.max(np.abs(np.linalg.eigvals(L)))) if n else 0.0
    term = L.copy()
    partial = [term.copy()]
    total = term.copy()
    for _ in range(2, max_len + 1):
        term = term @ L
        total = total + term
        partial.append(total.copy())
    out = {"spectral_radius": np.array(rho), "direct": L, "series_partial_sums": np.array(partial)}
    if rho < 1:
        out["total"] = np.linalg.solve(np.eye(n) - L, np.eye(n)) - np.eye(n)
        out["indirect"] = out["total"] - L
    return out
