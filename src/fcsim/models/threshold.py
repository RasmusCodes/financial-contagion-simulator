"""Threshold cascades: Furfine (2003) sequential defaults and the Gai-Kapadia (2010) model.

Exposure matrix ``A[i, j]`` = what creditor i loses (before recovery) if obligor j defaults. With loss given
default ``lgd``, a node fails in round r when its cumulative loss on obligors that failed in rounds < r
reaches its capital: loss_i = sum_j lgd * A[i, j] * 1{j failed} >= K_i.

The batch variant runs many initial-default scenarios at once (rows = scenarios) with matrix products, which
is what the Monte Carlo engine uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CascadeResult:
    defaulted: np.ndarray          # bool (n,)
    default_round: np.ndarray      # int (n,), -1 = survived, 0 = initial
    losses: np.ndarray             # cumulative credit losses per node
    rounds: int
    history: list[np.ndarray] = field(default_factory=list)  # defaulted set after each round

    @property
    def n_defaults(self) -> int:
        return int(self.defaulted.sum())


def threshold_cascade(A: np.ndarray, capital: np.ndarray, initial: np.ndarray, *, lgd: float | np.ndarray = 1.0,
                      max_rounds: int | None = None) -> CascadeResult:
    """Furfine / Gai-Kapadia sequential default algorithm.

    Monotone: losses only grow, so at most n rounds. ``lgd`` can be a scalar or an (n, n) matrix.
    """
    A = np.asarray(A, float)
    n = A.shape[0]
    K = np.asarray(capital, float)
    X = A * lgd
    defaulted = np.asarray(initial, bool).copy()
    rnd = np.where(defaulted, 0, -1)
    hist = [defaulted.copy()]
    losses = X @ defaulted
    r = 0
    max_rounds = n if max_rounds is None else max_rounds
    while r < max_rounds:
        new = (~defaulted) & (losses >= K)
        if not new.any():
            break
        r += 1
        defaulted |= new
        rnd[new] = r
        losses = X @ defaulted
        hist.append(defaulted.copy())
    return CascadeResult(defaulted, rnd, losses, r, hist)


def threshold_cascade_batch(A: np.ndarray, capital: np.ndarray, initial: np.ndarray, *,
                            lgd: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Many scenarios at once. ``initial`` is (S, n) bool; returns (defaulted (S, n), rounds (S,)).

    ``capital`` may be (n,) or (S, n) (e.g. after random asset shocks).
    """
    X = np.asarray(A, float) * lgd
    D = np.asarray(initial, bool).copy()
    K = np.broadcast_to(np.asarray(capital, float), D.shape)
    rounds = np.zeros(D.shape[0], dtype=int)
    active = np.ones(D.shape[0], dtype=bool)
    for _ in range(X.shape[0]):
        L = D[active].astype(float) @ X.T
        new = (~D[active]) & (L >= K[active])
        any_new = new.any(1)
        if not any_new.any():
            break
        idx = np.flatnonzero(active)
        D[idx] |= new
        rounds[idx[any_new]] += 1
        active[idx[~any_new]] = False
    return D, rounds


def default_impact(A: np.ndarray, capital: np.ndarray, *, lgd: float = 1.0,
                   weights: np.ndarray | None = None) -> np.ndarray:
    """Systemic impact of each node: weighted size of the cascade it triggers alone, excluding itself.

    With ``weights`` = total assets this is the 'default impact' of Cont, Moussa & Santos (2013) in a
    deterministic, single-trigger form.
    """
    n = A.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    D, _ = threshold_cascade_batch(A, capital, np.eye(n, dtype=bool), lgd=lgd)
    D = D & ~np.eye(n, dtype=bool)
    return D.astype(float) @ w
