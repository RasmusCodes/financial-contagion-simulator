"""Reconstructing bilateral exposures from marginals (derivations: docs/math/10-reconstruction.md).

Supervisors usually see each institution's total interbank assets (row sums) and liabilities (column
sums) but not who lends to whom. Three standard reconstructions:

* ``max_entropy``: the matrix closest (in Kullback-Leibler divergence) to the uniform prior a_i l_j / W
  that matches the marginals with a zero diagonal, found by RAS / iterative proportional fitting.
  Spreads exposures as evenly as possible - the literature's main finding is that this understates
  contagion (Mistrulli 2011; Anand et al. 2018).
* ``min_density``: a sparse matrix with few links (greedy largest-to-largest allocation, at most 2n - 1
  links), in the spirit of Anand, Craig & von Peter (2015). Concentrated exposures, usually overstates
  contagion.
* ``fitness_ensemble`` (degree-corrected gravity / fitness model, Cimini et al. 2015): link probability
  p_ij = z x_i y_j / (1 + z x_i y_j) with fitness = marginal shares and z set to match a target number
  of links; weights w_ij = W x_i y_j / p_ij keep expected weights equal to the gravity value.
"""
from __future__ import annotations

import numpy as np


def max_entropy(row_sums: np.ndarray, col_sums: np.ndarray, *, tol: float = 1e-10, max_iter: int = 10_000,
                mask: np.ndarray | None = None) -> np.ndarray:
    """RAS: alternately rescale rows and columns of the prior until both marginals match."""
    a = np.asarray(row_sums, float)
    l = np.asarray(col_sums, float)
    n = len(a)
    if not np.isclose(a.sum(), l.sum(), rtol=1e-9):
        l = l * a.sum() / l.sum()  # marginals must agree; scale liabilities to assets
    W = a.sum()
    X = np.outer(a, l) / W if W > 0 else np.zeros((n, n))
    M = np.ones((n, n), dtype=bool) if mask is None else np.asarray(mask, bool).copy()
    np.fill_diagonal(M, False)
    X = np.where(M, X, 0.0)
    for _ in range(max_iter):
        rs = X.sum(1)
        X = X * np.where(rs > 0, a / np.where(rs > 0, rs, 1), 0.0)[:, None]
        cs = X.sum(0)
        X = X * np.where(cs > 0, l / np.where(cs > 0, cs, 1), 0.0)[None, :]
        if np.abs(X.sum(1) - a).max() < tol * max(1.0, a.max()):
            break
    return X


def min_density(row_sums: np.ndarray, col_sums: np.ndarray) -> np.ndarray:
    """Greedy sparse allocation: repeatedly match the largest remaining lender with the largest remaining
    borrower other than itself and book the smaller of the two amounts."""
    a = np.asarray(row_sums, float).copy()
    l = np.asarray(col_sums, float).copy()
    if not np.isclose(a.sum(), l.sum(), rtol=1e-9):
        l = l * a.sum() / l.sum()
    n = len(a)
    X = np.zeros((n, n))
    eps = 1e-12 * max(1.0, a.sum())
    for _ in range(4 * n * n):
        if a.max() <= eps or l.max() <= eps:
            break
        i = int(np.argmax(a))
        order = np.argsort(-l)
        j = next((int(k) for k in order if k != i and l[k] > eps), None)
        if j is None:  # only self-lending left: give it to the next largest lender
            i2 = next((int(k) for k in np.argsort(-a) if k != int(order[0]) and a[k] > eps), None)
            if i2 is None:
                break
            i, j = i2, int(order[0])
        x = min(a[i], l[j])
        X[i, j] += x
        a[i] -= x
        l[j] -= x
    # Deadlock: the only unallocated mass is node i lending to itself. Re-route through an existing link
    # k -> m (k, m != i): k -> m loses x, i -> m and k -> i gain x. Rows k and column m are unchanged, row i
    # and column i absorb the leftover, so all marginals hold with at most two extra links per step.
    for _ in range(n * n):
        i = int(np.argmax(np.minimum(a, l)))
        r = min(a[i], l[i])
        if r <= eps:
            break
        cand = X.copy()
        cand[i, :] = 0
        cand[:, i] = 0
        k, m = np.unravel_index(int(np.argmax(cand)), cand.shape)
        if cand[k, m] <= eps:
            break
        x = min(r, cand[k, m])
        X[k, m] -= x
        X[i, m] += x
        X[k, i] += x
        a[i] -= x
        l[i] -= x
    return X


def _fitness_z(x: np.ndarray, y: np.ndarray, n_links: float) -> float:
    n = len(x)
    off = ~np.eye(n, dtype=bool)
    xy = np.outer(x, y)[off]
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        z = np.exp(mid)
        L = np.sum(z * xy / (1 + z * xy))
        if L < n_links:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


def fitness_probabilities(row_sums: np.ndarray, col_sums: np.ndarray, n_links: float) -> np.ndarray:
    a = np.asarray(row_sums, float)
    l = np.asarray(col_sums, float)
    x, y = a / a.sum(), l / l.sum()
    z = _fitness_z(x, y, n_links)
    P = z * np.outer(x, y) / (1 + z * np.outer(x, y))
    np.fill_diagonal(P, 0.0)
    return P


def fitness_ensemble(row_sums: np.ndarray, col_sums: np.ndarray, n_links: float, n_samples: int = 100,
                     seed: int = 0) -> np.ndarray:
    """Samples (n_samples, n, n) from the degree-corrected gravity model."""
    rng = np.random.default_rng(seed)
    a = np.asarray(row_sums, float)
    l = np.asarray(col_sums, float)
    W = a.sum()
    x, y = a / W, l / l.sum()
    P = fitness_probabilities(a, l, n_links)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(P > 0, W * np.outer(x, y) / P, 0.0)
    links = rng.random((n_samples,) + P.shape) < P[None]
    return links * w[None]


def reconstruction_scores(true: np.ndarray, est: np.ndarray) -> dict[str, float]:
    """Link precision/recall (binary), weighted cosine similarity and relative L1 error."""
    T = np.asarray(true, float) > 0
    E = np.asarray(est, float) > 0
    tp = (T & E).sum()
    prec = tp / E.sum() if E.sum() else np.nan
    rec = tp / T.sum() if T.sum() else np.nan
    t, e = np.asarray(true, float).ravel(), np.asarray(est, float).ravel()
    cos = float(t @ e / (np.linalg.norm(t) * np.linalg.norm(e))) if np.linalg.norm(e) > 0 else np.nan
    l1 = float(np.abs(t - e).sum() / np.abs(t).sum()) if np.abs(t).sum() > 0 else np.nan
    return {"precision": float(prec), "recall": float(rec), "density_true": float(T.mean()),
            "density_est": float(E.mean()), "cosine": cos, "rel_l1": l1}
