"""Production networks: input-output propagation and firm-level supply-chain disruptions.

Industry level (derivations: docs/math/08-production.md). Z[i, j] = dollars of industry i's output bought
by industry j as intermediate input; x = gross output; f = final demand.
    Leontief (demand-driven):  A = Z diag(1/x),  x = A x + f  =>  x = (I - A)^-1 f.
        A shock to final demand df changes output by (I - A)^-1 df ("total requirements").
    Ghosh (supply-driven):     B = diag(1/x) Z,  x' = x' B + v'  =>  x' = v' (I - B)^-1.
        Used only as an accounting multiplier for how a supply shock in i is distributed downstream.
    Influence vector (Acemoglu et al. 2012): in an efficient economy the first-order effect of a
        productivity shock in i on aggregate output is i's Domar weight x_i / GDP (Hulten's theorem).

Firm level: ``supply_cascade`` propagates capacity losses downstream (suppliers -> customers) and demand
losses upstream (customers -> suppliers) with inventory buffers and two technologies:
    linear:   cap_i = own_i * (1 - sum_j S[i, j] c[i, j] (1 - cap_j))         (partially substitutable)
    leontief: cap_i = own_i * min_j (1 - c[i, j] (1 - cap_j)) over j with S[i, j] > 0  (bottleneck)
where S[i, j] = share of i's inputs bought from j, c[i, j] in [0, 1] = criticality (share that cannot be
replaced within the disruption window). Input shortages depend on the supplier's *capacity*, not on its
sales: a supplier that lost customers still has output to sell. Output is act_i = min(cap_i, dem_i)
(produce what can be sold, up to capacity), and a customer that produces less buys less from every
supplier: dem_i = 1 - (1 - replacement) sum_j D[i, j] (1 - act_j). Inventories: a customer holding tau_i
weeks of inputs feels a disruption of d weeks only for max(0, d - tau_i) weeks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def technical_coefficients(Z: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x[None, :] > 0, np.asarray(Z, float) / x[None, :], 0.0)


def allocation_coefficients(Z: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x[:, None] > 0, np.asarray(Z, float) / x[:, None], 0.0)


def leontief_inverse(A: np.ndarray) -> np.ndarray:
    """(I - A)^-1 = sum_k A^k. Productive economy (Hawkins-Simon) <=> spectral radius of A < 1."""
    A = np.asarray(A, float)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if rho >= 1:
        raise ValueError(f"spectral radius {rho:.4f} >= 1: the input-output system is not productive")
    return np.linalg.solve(np.eye(A.shape[0]) - A, np.eye(A.shape[0]))


def neumann_partial_sums(A: np.ndarray, kmax: int = 12) -> np.ndarray:
    """I, I + A, I + A + A^2, ...: the rounds of indirect input requirements (for visualisation)."""
    A = np.asarray(A, float)
    n = A.shape[0]
    out = [np.eye(n)]
    term = np.eye(n)
    for _ in range(kmax):
        term = term @ A
        out.append(out[-1] + term)
    return np.array(out)


def ghosh_inverse(B: np.ndarray) -> np.ndarray:
    return np.linalg.solve(np.eye(B.shape[0]) - np.asarray(B, float), np.eye(B.shape[0]))


def output_multipliers(A: np.ndarray) -> np.ndarray:
    """Column sums of the Leontief inverse: total output across all industries per $1 of final demand for j."""
    return leontief_inverse(A).sum(0)


def downstream_exposure(Z: np.ndarray, x: np.ndarray, source: int) -> dict[str, np.ndarray]:
    """How dependent each industry is on ``source``: direct input share vs total (network) requirement.

    direct[j] = A[source, j] (dollars of source per dollar of j's output);
    total[j]  = L[source, j] (dollars of source embodied, directly and indirectly, per dollar of j's
                final output). The gap total - direct is the purely network (indirect) exposure.
    """
    A = technical_coefficients(Z, x)
    L = leontief_inverse(A)
    direct = A[source].copy()
    total = L[source].copy()
    total[source] -= 1.0  # remove the identity term (the unit of final demand itself)
    return {"direct": direct, "total": total, "indirect": total - direct}


def domar_weights(x: np.ndarray, value_added: np.ndarray) -> np.ndarray:
    return np.asarray(x, float) / np.sum(value_added)


@dataclass
class SupplyCascadeResult:
    capacity: np.ndarray        # final production capacity in [0, 1]
    demand: np.ndarray          # final demand factor in [0, 1] (share of normal sales still bought)
    activity: np.ndarray        # min(capacity, demand) = share of normal output and revenue realised
    rounds: int
    history: np.ndarray         # activity after each round


def supply_cascade(S: np.ndarray, D: np.ndarray, own_capacity: np.ndarray, *, criticality: np.ndarray | float = 1.0,
                   technology: str = "linear", inventory_weeks: np.ndarray | float = 0.0,
                   disruption_weeks: float = 13.0, replacement: float = 0.0, max_rounds: int = 500,
                   tol: float = 1e-12) -> SupplyCascadeResult:
    """Fixed point of capacity (downstream) and demand (upstream) propagation.

    S[i, j]: share of i's inputs from supplier j. D[i, j]: share of i's revenue from customer j.
    The map (cap, dem) -> (cap', dem') is monotone (less capacity or output anywhere never raises them
    elsewhere), so iterating from full activity converges to the largest fixed point.
    """
    S = np.asarray(S, float)
    D = np.asarray(D, float)
    n = S.shape[0]
    own = np.asarray(own_capacity, float)
    c = np.broadcast_to(np.asarray(criticality, float), (n, n))
    tau = np.broadcast_to(np.asarray(inventory_weeks, float), (n,))
    # share of the disruption window in which a shortfall bites, after inventories run down
    bite = np.clip(1.0 - tau / max(disruption_weeks, 1e-9), 0.0, 1.0)
    cap = own.copy()
    dem = np.ones(n)
    act = np.minimum(cap, dem)
    hist = [act.copy()]
    r = 0
    for r in range(1, max_rounds + 1):
        cap_short = 1.0 - cap
        if technology == "linear":
            hit = (S * c) @ cap_short
        elif technology == "leontief":
            M = np.where(S > 0, c * cap_short[None, :], 0.0)
            hit = M.max(1) if n else np.zeros(0)
        else:
            raise ValueError(technology)
        cap_new = own * (1.0 - np.clip(hit * bite, 0.0, 1.0))
        dem_new = 1.0 - (1.0 - replacement) * np.clip(D @ (1.0 - act), 0.0, 1.0)
        act_new = np.minimum(cap_new, dem_new)
        done = max(np.abs(cap_new - cap).max(), np.abs(dem_new - dem).max()) < tol
        cap, dem, act = cap_new, dem_new, act_new
        hist.append(act.copy())
        if done:
            break
    return SupplyCascadeResult(cap, dem, act, r, np.array(hist))
