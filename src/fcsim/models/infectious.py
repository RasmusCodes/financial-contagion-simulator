"""Infectious defaults: a continuous-time Markov chain on default sets, solved exactly and by simulation.

Each node i defaults at intensity lambda_i(S) = lambda0_i + sum_{j in S} beta[j, i] while the set S of
defaulted nodes holds (Davis & Lo 2001; Jarrow & Yu 2001 style contagion intensities). Defaults are
permanent, so the chain lives on the 2^n subsets of nodes and the full set is absorbing.

* ``exact``: build the 2^n x 2^n generator and compute the distribution at T with exp(G T)
  (fcsim.markov.expm). Feasible for n <= ~10; gives the exact answer the simulations are checked against.
* ``gillespie``: stochastic simulation - wait an exponential time with the total rate, pick the next
  defaulter in proportion to its intensity; vectorised over paths.
* ``mean_field``: treat defaults as independent, dp_i/dt = (1 - p_i)(lambda0_i + sum_j beta[j, i] p_j).
  Fast but biased: it ignores that defaults cluster, so it misprices joint events.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..markov import expm


def _rates(state_bits: int, lam0: np.ndarray, beta: np.ndarray) -> np.ndarray:
    n = len(lam0)
    S = np.array([(state_bits >> j) & 1 for j in range(n)], dtype=float)
    return lam0 + S @ beta


def generator(lam0: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Generator over subsets encoded as bit masks (bit j set = node j defaulted)."""
    lam0 = np.asarray(lam0, float)
    beta = np.asarray(beta, float).copy()
    np.fill_diagonal(beta, 0.0)
    n = len(lam0)
    if n > 12:
        raise ValueError("exact solution limited to n <= 12 (2^n states)")
    m = 1 << n
    G = np.zeros((m, m))
    for s in range(m):
        r = _rates(s, lam0, beta)
        for i in range(n):
            if not (s >> i) & 1:
                G[s, s | (1 << i)] += r[i]
        G[s, s] = -G[s].sum()
    return G


@dataclass
class InfectiousResult:
    count_pmf: np.ndarray      # Pr(number of defaults = k at T), k = 0..n
    marginal: np.ndarray       # Pr(node i defaulted by T)
    method: str
    n_paths: int = 0


def exact(lam0, beta, T: float) -> InfectiousResult:
    lam0 = np.asarray(lam0, float)
    n = len(lam0)
    G = generator(lam0, beta)
    p = expm(G * T)[0]  # start from the empty set (state 0)
    m = 1 << n
    sizes = np.array([bin(s).count("1") for s in range(m)])
    pmf = np.bincount(sizes, weights=p, minlength=n + 1)
    marg = np.array([p[[s for s in range(m) if (s >> i) & 1]].sum() for i in range(n)])
    return InfectiousResult(pmf, marg, "exact")


def gillespie(lam0, beta, T: float, n_paths: int = 20_000, seed: int = 0) -> InfectiousResult:
    rng = np.random.default_rng(seed)
    lam0 = np.asarray(lam0, float)
    beta = np.asarray(beta, float).copy()
    np.fill_diagonal(beta, 0.0)
    n = len(lam0)
    S = np.zeros((n_paths, n), dtype=bool)
    t = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    for _ in range(n):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        rates = (lam0[None, :] + S[idx].astype(float) @ beta) * (~S[idx])
        total = rates.sum(1)
        stop = total <= 0
        tau = rng.exponential(1.0, len(idx)) / np.where(stop, 1.0, total)
        t_new = t[idx] + tau
        ok = (~stop) & (t_new <= T)
        # choose the defaulter for paths that continue
        u = rng.random(len(idx)) * total
        cum = np.cumsum(rates, axis=1)
        choice = (cum < u[:, None]).sum(1)
        rows = idx[ok]
        S[rows, choice[ok]] = True
        t[rows] = t_new[ok]
        alive[idx[~ok]] = False
    k = S.sum(1)
    pmf = np.bincount(k, minlength=n + 1) / n_paths
    return InfectiousResult(pmf, S.mean(0), "gillespie", n_paths)


def mean_field(lam0, beta, T: float, steps: int = 4000) -> InfectiousResult:
    """RK4 integration of the independence (mean-field) approximation."""
    lam0 = np.asarray(lam0, float)
    beta = np.asarray(beta, float).copy()
    np.fill_diagonal(beta, 0.0)
    n = len(lam0)

    def f(p):
        return (1 - p) * (lam0 + p @ beta)

    p = np.zeros(n)
    h = T / steps
    for _ in range(steps):
        k1 = f(p)
        k2 = f(p + 0.5 * h * k1)
        k3 = f(p + 0.5 * h * k2)
        k4 = f(p + h * k3)
        p = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    # count distribution under independence (Poisson-binomial via convolution)
    pmf = np.array([1.0])
    for q in p:
        pmf = np.convolve(pmf, [1 - q, q])
    return InfectiousResult(pmf, p, "mean_field")
