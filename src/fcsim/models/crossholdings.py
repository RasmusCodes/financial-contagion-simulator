"""Cross-holdings with discontinuous failure costs: Elliott, Golub & Jackson (2014).

Organisations own primitive assets (values q_i = (D p)_i) and shares of each other: C[i, j] = fraction of j
held by i (C_ii = 0), so the outside investors of j hold Chat_jj = 1 - sum_i C[i, j].
Book values satisfy V = q + C V - b, so V = (I - C)^-1 (q - b); market values v = Chat V.
The dependency matrix A = Chat (I - C)^-1 has columns summing to one: every unit of primitive value ends up
with some organisation's outside investors (a useful identity, checked in the tests).

Failure: i fails when v_i < theta_i * v_i(0) and then loses beta_i (a discrete cost such as bankruptcy or fire
sales). Because costs only add up, the set of failures grows monotonically; EGJ's algorithm iterates
Z_t = {i : v_i(Z_{t-1}) < theta_i v_i(0)} from Z_0 = {} until it stops growing. The round in which a node
fails gives the 'hierarchy of failures'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EGJResult:
    v: np.ndarray               # final market values
    v0: np.ndarray              # values before the shock
    failed: np.ndarray
    failure_round: np.ndarray   # -1 = survived
    rounds: int
    dependency: np.ndarray      # A = Chat (I - C)^-1


def dependency_matrix(C: np.ndarray) -> np.ndarray:
    C = np.asarray(C, float).copy()
    np.fill_diagonal(C, 0.0)
    outside = 1.0 - C.sum(0)
    if (outside <= 0).any():
        raise ValueError("each organisation must keep some outside shareholders (column sums of C < 1)")
    n = C.shape[0]
    return np.diag(outside) @ np.linalg.solve(np.eye(n) - C, np.eye(n))


def egj_cascade(C: np.ndarray, q0: np.ndarray, q_shocked: np.ndarray, theta: np.ndarray | float,
                beta: np.ndarray | float, max_rounds: int | None = None) -> EGJResult:
    A = dependency_matrix(C)
    q0 = np.asarray(q0, float)
    q = np.asarray(q_shocked, float)
    n = len(q0)
    theta = np.broadcast_to(np.asarray(theta, float), (n,))
    beta = np.broadcast_to(np.asarray(beta, float), (n,))
    v0 = A @ q0
    failed = np.zeros(n, dtype=bool)
    rnd = np.full(n, -1)
    max_rounds = n if max_rounds is None else max_rounds
    r = 0
    v = A @ q
    for r in range(1, max_rounds + 1):
        v = A @ (q - beta * failed)
        new = (~failed) & (v < theta * v0)
        if not new.any():
            break
        failed |= new
        rnd[new] = r
    v = A @ (q - beta * failed)
    return EGJResult(v=v, v0=v0, failed=failed, failure_round=rnd, rounds=r, dependency=A)
