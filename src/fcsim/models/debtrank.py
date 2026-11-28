"""DebtRank: distress propagation through balance sheets (derivation: docs/math/06-debtrank.md).

State h_i in [0, 1] = relative equity loss of node i (0 healthy, 1 equity wiped out).
Leverage matrix Lambda[i, j] = A[i, j] / E_i: the fraction of i's equity lost if j loses everything.

* Original DebtRank (Battiston et al. 2012): a distressed node propagates distress exactly once
  (states Undistressed -> Distressed -> Inactive), which rules out reverberation along cycles.
      h_i(t) = min(1, h_i(t-1) + sum_{j distressed at t-1} min(1, Lambda[i, j]) h_j(t-1))
* Differential DebtRank (Bardoscia et al. 2015): every increment of distress propagates,
      h_i(t+1) = min(1, h_i(t) + sum_j Lambda[i, j] (h_j(t) - h_j(t-1))).
  Without the cap this is linear, h(inf) = (I - Lambda)^-1 h(0), which converges iff rho(Lambda) < 1:
  the spectral radius of the leverage matrix is the stability threshold of the network.

DebtRank of a scenario: R = sum_i v_i (h_i(T) - h_i(1)), the economic value lost beyond the initial shock,
with v_i = relative economic value (e.g. share of total equity).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DebtRankResult:
    h: np.ndarray              # final relative equity loss
    h0: np.ndarray             # initial shock
    history: np.ndarray        # h after each step (T+1, n)
    debtrank: float            # value-weighted loss excluding the initial shock
    total_loss: float          # value-weighted loss including the initial shock
    steps: int


def leverage_matrix(A: np.ndarray, equity: np.ndarray, recovery: float = 0.0) -> np.ndarray:
    """Lambda[i, j] = (1 - recovery) A[i, j] / E_i  (rows of nodes without equity are left at zero)."""
    E = np.asarray(equity, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        Lam = np.where(E[:, None] > 0, (1 - recovery) * np.asarray(A, float) / E[:, None], 0.0)
    np.fill_diagonal(Lam, 0.0)
    return Lam


def debtrank(Lam: np.ndarray, h0: np.ndarray, *, value: np.ndarray | None = None, variant: str = "original",
             max_steps: int = 1000, tol: float = 1e-14) -> DebtRankResult:
    Lam = np.asarray(Lam, float)
    n = Lam.shape[0]
    h0 = np.clip(np.asarray(h0, float), 0.0, 1.0)
    v = np.full(n, 1.0 / n) if value is None else np.asarray(value, float) / np.sum(value)
    hist = [h0.copy()]
    if variant == "original":
        W = np.minimum(Lam, 1.0)
        h = h0.copy()
        state = np.where(h0 > 0, 1, 0)  # 0 undistressed, 1 distressed, 2 inactive
        steps = 0
        while (state == 1).any() and steps < max_steps:
            D = state == 1
            h_new = np.minimum(1.0, h + W[:, D] @ h[D])
            state = np.where(D, 2, state)
            state = np.where((state == 0) & (h_new > 0), 1, state)
            h = h_new
            hist.append(h.copy())
            steps += 1
    elif variant in ("differential", "linear"):
        h_prev = np.zeros(n)
        h = h0.copy()
        steps = 0
        while steps < max_steps:
            dh = h - h_prev
            h_new = h + Lam @ dh
            if variant == "differential":
                h_new = np.minimum(1.0, h_new)
            h_prev, h = h, h_new
            hist.append(h.copy())
            steps += 1
            if np.abs(h - h_prev).max() < tol:
                break
    else:
        raise ValueError(variant)
    total = float(v @ h)
    return DebtRankResult(h=h, h0=h0, history=np.array(hist), debtrank=total - float(v @ h0), total_loss=total,
                          steps=steps)


def debtrank_centrality(Lam: np.ndarray, *, psi: float = 1.0, value: np.ndarray | None = None,
                        variant: str = "original") -> np.ndarray:
    """DebtRank of each node when it alone receives the shock h_i(0) = psi."""
    n = Lam.shape[0]
    out = np.zeros(n)
    for i in range(n):
        h0 = np.zeros(n)
        h0[i] = psi
        out[i] = debtrank(Lam, h0, value=value, variant=variant).debtrank
    return out


def linear_debtrank_closed_form(Lam: np.ndarray, h0: np.ndarray) -> np.ndarray:
    """h(inf) = (I - Lambda)^-1 h0 for the uncapped differential model (requires rho(Lambda) < 1)."""
    Lam = np.asarray(Lam, float)
    rho = float(np.max(np.abs(np.linalg.eigvals(Lam))))
    if rho >= 1:
        raise ValueError(f"spectral radius {rho:.4f} >= 1: the linear model diverges")
    return np.linalg.solve(np.eye(Lam.shape[0]) - Lam, np.asarray(h0, float))
