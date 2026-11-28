"""Eisenberg-Noe (2001) clearing payments and the Rogers-Veraart (2013) extension with default costs.

Setup (derivation: docs/math/05-clearing.md). ``L[i, j]`` = nominal liability of i to j; total obligations
pbar_i = sum_j L[i, j] (+ external liabilities); relative liabilities Pi[i, j] = L[i, j] / pbar_i;
external assets e_i >= 0. A clearing vector p satisfies limited liability and absolute priority:

    p_i = min(pbar_i, e_i + sum_j Pi[j, i] p_j)            (Eisenberg-Noe)
    p_i = pbar_i                     if e_i + (Pi^T p)_i >= pbar_i
          alpha e_i + beta (Pi^T p)_i  otherwise             (Rogers-Veraart, default costs)

Three independent solvers are provided so that each checks the others:
  * ``picard``: monotone fixed-point iteration from p = pbar (converges to the greatest clearing vector)
  * ``fictitious_default``: Eisenberg-Noe's algorithm; each step fixes a default set, solves a linear system
    for the defaulters' payments, and adds newly revealed defaulters. Exact after at most n steps, and the
    step at which a bank is added tells whether its default is fundamental (step 1) or contagious (later).
  * ``linear_program``: EN Lemma 4 - maximising sum(p) subject to p <= pbar, p <= e + Pi^T p yields the
    greatest clearing vector (scipy.optimize.linprog / HiGHS is the production cross-check).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClearingResult:
    p: np.ndarray                 # clearing payments
    pbar: np.ndarray              # obligations
    defaulted: np.ndarray         # bool
    default_wave: np.ndarray      # 0 = no default, 1 = fundamental, k>1 = revealed in step k (contagion)
    equity: np.ndarray            # e + Pi^T p - p (net worth after clearing; may be negative only in RV)
    recovery: np.ndarray          # p / pbar
    iterations: int
    method: str

    def shortfall(self) -> np.ndarray:
        return self.pbar - self.p


def _setup(L: np.ndarray, e: np.ndarray, external_liabilities: np.ndarray | None):
    L = np.asarray(L, float).copy()
    np.fill_diagonal(L, 0.0)
    n = L.shape[0]
    ext = np.zeros(n) if external_liabilities is None else np.asarray(external_liabilities, float)
    pbar = L.sum(1) + ext
    with np.errstate(divide="ignore", invalid="ignore"):
        Pi = np.where(pbar[:, None] > 0, L / pbar[:, None], 0.0)
    e = np.asarray(e, float)
    if (e < 0).any():
        raise ValueError("external assets e must be non-negative")
    return L, Pi, pbar, e


def _result(p, pbar, Pi, e, wave, iters, method) -> ClearingResult:
    inflow = Pi.T @ p
    defaulted = p < pbar - 1e-9 * np.maximum(1.0, pbar)
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = np.where(pbar > 0, p / pbar, 1.0)
    return ClearingResult(p=p, pbar=pbar, defaulted=defaulted, default_wave=wave, equity=e + inflow - p,
                          recovery=rec, iterations=iters, method=method)


def picard(L, e, external_liabilities=None, *, alpha: float = 1.0, beta: float = 1.0, tol: float = 1e-12,
           max_iter: int = 100_000) -> ClearingResult:
    """p_{k+1} = Phi(p_k) starting at pbar. Phi is monotone, so the sequence decreases to the greatest
    fixed point (Tarski). Converges geometrically when the network has enough external assets."""
    L, Pi, pbar, e = _setup(L, e, external_liabilities)
    p = pbar.copy()
    for k in range(1, max_iter + 1):
        inflow = Pi.T @ p
        solvent = e + inflow >= pbar
        p_new = np.where(solvent, pbar, np.minimum(pbar, np.maximum(0.0, alpha * e + beta * inflow)))
        if np.abs(p_new - p).max() < tol:
            p = p_new
            break
        p = p_new
    wave = np.where(p < pbar - 1e-9 * np.maximum(1, pbar), -1, 0)  # waves unknown for Picard
    return _result(p, pbar, Pi, e, wave, k, "picard")


def fictitious_default(L, e, external_liabilities=None, *, alpha: float = 1.0, beta: float = 1.0) -> ClearingResult:
    """Eisenberg-Noe fictitious default algorithm (Rogers-Veraart greatest clearing vector when alpha,beta<1).

    Given a default set D (others pay pbar), defaulters pay p_D = alpha e_D + beta (Pi^T p)_D:
        (I - beta Pi_DD^T) p_D = alpha e_D + beta Pi_{N,D}^T pbar_N
    Recompute who cannot pay in full; repeat until D stops growing (at most n steps).
    """
    L, Pi, pbar, e = _setup(L, e, external_liabilities)
    n = len(e)
    D = np.zeros(n, dtype=bool)
    wave = np.zeros(n, dtype=int)
    p = pbar.copy()
    for step in range(1, n + 2):
        newD = (e + Pi.T @ p) < pbar - 1e-12 * np.maximum(1.0, pbar)
        newD |= D  # defaults never reverse in this algorithm
        if step > 1 and np.array_equal(newD, D):
            break
        wave[newD & ~D] = step
        D = newD
        if not D.any():
            break
        Nn = ~D
        A = np.eye(D.sum()) - beta * Pi[np.ix_(D, D)].T
        b = alpha * e[D] + beta * Pi[np.ix_(Nn, D)].T @ pbar[Nn]
        try:
            pD = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:  # a closed cycle of defaulters without outside assets
            pD = np.linalg.lstsq(A, b, rcond=None)[0]
        p = pbar.copy()
        p[D] = np.clip(pD, 0.0, pbar[D])
    return _result(p, pbar, Pi, e, wave, step, "fictitious_default")


def linear_program(L, e, external_liabilities=None) -> ClearingResult:
    """Greatest EN clearing vector as the solution of max 1'p s.t. (I - Pi^T) p <= e, 0 <= p <= pbar."""
    from scipy.optimize import linprog
    L, Pi, pbar, e = _setup(L, e, external_liabilities)
    n = len(e)
    res = linprog(c=-np.ones(n), A_ub=np.eye(n) - Pi.T, b_ub=e, bounds=list(zip(np.zeros(n), pbar)),
                  method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    wave = np.where(res.x < pbar - 1e-7 * np.maximum(1, pbar), -1, 0)
    return _result(res.x, pbar, Pi, e, wave, int(res.nit), "linear_program")


def clearing(L, e, external_liabilities=None, *, alpha: float = 1.0, beta: float = 1.0,
             method: str = "fictitious_default") -> ClearingResult:
    if method == "fictitious_default":
        return fictitious_default(L, e, external_liabilities, alpha=alpha, beta=beta)
    if method == "picard":
        return picard(L, e, external_liabilities, alpha=alpha, beta=beta)
    if method == "linear_program":
        if alpha != 1.0 or beta != 1.0:
            raise ValueError("the LP characterisation holds only without default costs")
        return linear_program(L, e, external_liabilities)
    raise ValueError(method)


def picard_path(L, e, *, alpha: float = 1.0, beta: float = 1.0, max_iter: int = 60) -> np.ndarray:
    """Every iterate of the Picard map (used to visualise convergence in the terminal and docs)."""
    L, Pi, pbar, e = _setup(L, e, None)
    p = pbar.copy()
    path = [p.copy()]
    for _ in range(max_iter):
        inflow = Pi.T @ p
        p = np.where(e + inflow >= pbar, pbar, np.minimum(pbar, np.maximum(0.0, alpha * e + beta * inflow)))
        path.append(p.copy())
        if np.abs(path[-1] - path[-2]).max() < 1e-13:
            break
    return np.array(path)
