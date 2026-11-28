"""Network centrality from scratch (derivations: docs/math/02-centrality.md).

Convention ``W[i, j]`` = weight of edge i -> j. Each function states which direction it rewards so that
results can be compared with networkx, whose conventions these follow:

* eigenvector / Katz: importance flows along edges into a node (left eigenvector, "in-edges").
* PageRank: random surfer follows out-edges in proportion to weight; dangling nodes teleport uniformly.
* HITS: authorities = top right singular vector of W, hubs = W @ authorities.
* betweenness: Brandes' algorithm; weights, if given, are path *costs*.
* closeness: inward distances (how easily others reach the node), Wasserman-Faust scaling.

In a credit network with ``A[i, j]`` = exposure of i to j, a large *in*-eigenvector score marks a node
many large lenders are exposed to (a big borrower whose default hurts many). The contagion-specific
measures (DebtRank, default impact) live in fcsim.models.
"""
from __future__ import annotations

from collections import deque

import heapq
import numpy as np


def spectral_radius(W: np.ndarray) -> float:
    W = np.asarray(W, float)
    return float(np.max(np.abs(np.linalg.eigvals(W)))) if W.size else 0.0


def eigenvector_centrality(W: np.ndarray, *, tol: float = 1e-12, max_iter: int = 10_000,
                           return_history: bool = False):
    """Perron vector of W^T by shifted power iteration x <- (W^T + I) x / ||.||_2.

    Why the shift: power iteration converges at rate |lambda_2 / lambda_1|. A periodic graph (e.g. a
    directed cycle) has several eigenvalues of modulus lambda_1, so plain iteration oscillates forever.
    Adding I moves every eigenvalue by +1, which separates the Perron root lambda_1 + 1 from the others
    without changing eigenvectors (networkx does the same).
    """
    W = np.asarray(W, float)
    n = W.shape[0]
    x = np.full(n, 1.0 / n)
    hist = []
    for _ in range(max_iter):
        x_new = W.T @ x + x
        nrm = np.linalg.norm(x_new)
        if nrm == 0:
            raise ValueError("graph has no edges")
        x_new /= nrm
        err = np.abs(x_new - x).sum()
        if return_history:
            hist.append(err)
        x = x_new
        if err < n * tol:
            break
    else:
        raise RuntimeError("power iteration did not converge")
    return (x, np.array(hist)) if return_history else x


def katz_centrality(W: np.ndarray, alpha: float, beta: float | np.ndarray = 1.0, *,
                    normalized: bool = True) -> np.ndarray:
    """Katz-Bonacich centrality x = alpha W^T x + beta  =>  x = (I - alpha W^T)^-1 beta.

    Expanding the inverse as a Neumann series, x = beta + alpha W^T beta + alpha^2 (W^T)^2 beta + ...
    counts walks of every length ending at each node, discounted by alpha per step. The series converges
    only if alpha < 1 / rho(W); beyond that the 'centrality' is meaningless (negative or exploding).
    """
    W = np.asarray(W, float)
    n = W.shape[0]
    rho = spectral_radius(W)
    if rho > 0 and alpha >= 1.0 / rho:
        raise ValueError(f"alpha={alpha} must be < 1/rho(W) = {1.0 / rho:.6g}")
    b = np.full(n, float(beta)) if np.isscalar(beta) else np.asarray(beta, float)
    x = np.linalg.solve(np.eye(n) - alpha * W.T, b)
    if normalized:
        x = x / (np.sign(x.sum()) * np.linalg.norm(x))
    return x


def pagerank(W: np.ndarray, d: float = 0.85, personalization: np.ndarray | None = None) -> np.ndarray:
    """PageRank solved exactly as a linear system instead of by power iteration.

    Row-normalise W into a transition matrix P (dangling rows teleport with distribution v).
    Stationary condition: x^T = x^T (d P + (1 - d) 1 v^T) with sum(x) = 1, i.e.
    (I - d P^T) x = (1 - d) v. The matrix is strictly diagonally dominant for d < 1, hence invertible.
    """
    W = np.asarray(W, float)
    n = W.shape[0]
    v = np.full(n, 1.0 / n) if personalization is None else np.asarray(personalization, float) / np.sum(personalization)
    out = W.sum(1)
    P = np.zeros_like(W)
    nz = out > 0
    P[nz] = W[nz] / out[nz, None]
    P[~nz] = v  # dangling nodes jump according to v (networkx default)
    x = np.linalg.solve(np.eye(n) - d * P.T, (1 - d) * v)
    return x / x.sum()


def hits(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HITS hubs and authorities from the top singular pair of W.

    Authorities a solve W^T W a = s^2 a (good authorities are pointed to by good hubs); hubs h = W a.
    The top right singular vector of W is exactly the top eigenvector of W^T W. Both are scaled to sum 1.
    """
    W = np.asarray(W, float)
    _, _, vt = np.linalg.svd(W)
    a = np.abs(vt[0])
    h = W @ a
    return h / h.sum(), a / a.sum()


def _sssp_unweighted(adj: list[list[int]], s: int):
    """BFS: stack of nodes in order of non-decreasing distance, predecessors, path counts sigma."""
    n = len(adj)
    S: list[int] = []
    P: list[list[int]] = [[] for _ in range(n)]
    sigma = np.zeros(n)
    sigma[s] = 1.0
    dist = np.full(n, -1)
    dist[s] = 0
    Q = deque([s])
    while Q:
        v = Q.popleft()
        S.append(v)
        for w in adj[v]:
            if dist[w] < 0:
                dist[w] = dist[v] + 1
                Q.append(w)
            if dist[w] == dist[v] + 1:
                sigma[w] += sigma[v]
                P[w].append(v)
    return S, P, sigma


def _sssp_weighted(cost: np.ndarray, s: int, eps: float = 1e-12):
    """Dijkstra variant of Brandes' single-source step (ties within eps count as equal-length paths)."""
    n = cost.shape[0]
    S: list[int] = []
    P: list[list[int]] = [[] for _ in range(n)]
    sigma = np.zeros(n)
    sigma[s] = 1.0
    dist = np.full(n, np.inf)
    dist[s] = 0.0
    seen = {s: 0.0}
    heap = [(0.0, s, s)]
    done = np.zeros(n, dtype=bool)
    while heap:
        d, pred, v = heapq.heappop(heap)
        if done[v]:
            continue
        if v != s:
            sigma[v] += sigma[pred]
        S.append(v)
        done[v] = True
        dist[v] = d
        for w in np.flatnonzero(np.isfinite(cost[v])):
            if w == v:
                continue
            nd = d + cost[v, w]
            if not done[w] and (w not in seen or nd < seen[w] - eps):
                seen[w] = nd
                heapq.heappush(heap, (nd, v, int(w)))
                sigma[w] = 0.0
                P[w] = [v]
            elif w in seen and abs(nd - seen[w]) <= eps and not done[w]:
                sigma[w] += sigma[v]
                P[w].append(v)
    return S, P, sigma


def betweenness(W: np.ndarray, *, weighted: bool = False, normalized: bool = True) -> np.ndarray:
    """Brandes (2001) betweenness: share of shortest paths between other pairs that pass through a node.

    For each source s: count shortest paths sigma_st by BFS/Dijkstra, then accumulate dependencies
    delta_s(v) = sum_{w: v in P(w)} sigma_sv / sigma_sw (1 + delta_s(w)) in reverse distance order.
    O(nm) unweighted, O(nm + n^2 log n) weighted. With ``weighted=True`` W entries are path costs.
    """
    W = np.asarray(W, float)
    n = W.shape[0]
    B = W.copy()
    np.fill_diagonal(B, 0)
    adj = [list(np.flatnonzero(B[i] != 0)) for i in range(n)]
    cost = np.where(B != 0, B, np.inf) if weighted else None
    bc = np.zeros(n)
    for s in range(n):
        S, P, sigma = _sssp_weighted(cost, s) if weighted else _sssp_unweighted(adj, s)
        delta = np.zeros(n)
        while S:
            w = S.pop()
            for v in P[w]:
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w])
            if w != s:
                bc[w] += delta[w]
    if normalized and n > 2:
        bc /= (n - 1) * (n - 2)
    return bc


def closeness(W: np.ndarray, *, weighted: bool = False, wf_improved: bool = True) -> np.ndarray:
    """Closeness from inward distances: C(u) = (r - 1) / sum_{v reaches u} d(v, u), times (r-1)/(n-1)."""
    from .algorithms import dijkstra
    W = np.asarray(W, float)
    n = W.shape[0]
    B = W.copy()
    np.fill_diagonal(B, 0)
    R = B.T  # reversed graph: distances from u in R = distances to u in W
    cost = np.where(R != 0, R if weighted else 1.0, np.inf)
    out = np.zeros(n)
    for u in range(n):
        dist, _ = dijkstra(cost, u)
        reach = np.isfinite(dist)
        tot = dist[reach].sum()
        r = reach.sum()
        if tot > 0 and n > 1:
            c = (r - 1) / tot
            if wf_improved:
                c *= (r - 1) / (n - 1)
            out[u] = c
    return out


def all_centralities(W: np.ndarray, *, katz_alpha_frac: float = 0.5) -> dict[str, np.ndarray]:
    """Convenience bundle used by the research scripts (weights are strengths, not costs)."""
    from .algorithms import degrees
    deg = degrees(W)
    rho = spectral_radius(W)
    out = {
        "in_strength": deg["in_strength"], "out_strength": deg["out_strength"],
        "in_degree": deg["in_degree"].astype(float), "out_degree": deg["out_degree"].astype(float),
        "pagerank": pagerank(W), "betweenness": betweenness((W != 0).astype(float)),
    }
    if rho > 0:
        out["katz"] = katz_centrality(W, alpha=katz_alpha_frac / rho)
        try:
            out["eigenvector"] = eigenvector_centrality(W)
        except RuntimeError:
            pass
    h, a = hits(W) if np.any(W) else (np.zeros(len(W)), np.zeros(len(W)))
    out["hub"], out["authority"] = h, a
    return out
