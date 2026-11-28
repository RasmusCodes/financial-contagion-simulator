"""Default-probability models (derivations: docs/math/09-default-models.md).

* Merton (1974) structural model: equity is a call on firm assets. Solve the two-equation system
      E = V N(d1) - D e^{-rT} N(d2),     sigma_E E = N(d1) sigma_V V
  for the unobserved (V, sigma_V) by Newton's method with the analytic Jacobian, then
      DD = (ln(V/D) + (mu - sigma_V^2 / 2) T) / (sigma_V sqrt(T)),  PD = N(-DD).
  Cross-checked against scipy.optimize.root and the KMV fixed-point iteration.
* Reduced form: constant hazard lambda = s / (1 - R) from a credit spread s, PD(T) = 1 - exp(-lambda T).
* Ratings: cumulative PDs from powers of a one-year transition matrix with default absorbing (fcsim.markov).
* Vasicek one-factor model: conditional PD p(z) = N((N^-1(PD) - sqrt(rho) z) / sqrt(1 - rho)) and the
  large-homogeneous-portfolio loss distribution F(x) = N((sqrt(1-rho) N^-1(x) - N^-1(PD)) / sqrt(rho)).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class MertonFit:
    V: float
    sigma_V: float
    d1: float
    d2: float
    distance_to_default: float
    pd: float
    iterations: int


def merton_equity(V: float, sigma_V: float, D: float, r: float, T: float) -> tuple[float, float, float]:
    """Equity value and d1, d2 of the Merton model."""
    sq = sigma_V * np.sqrt(T)
    d1 = (np.log(V / D) + (r + 0.5 * sigma_V ** 2) * T) / sq
    d2 = d1 - sq
    E = V * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2)
    return float(E), float(d1), float(d2)


def solve_merton(E: float, sigma_E: float, D: float, r: float = 0.04, T: float = 1.0, mu: float | None = None,
                 tol: float = 1e-12, max_iter: int = 100) -> MertonFit:
    """Newton's method on F(V, s) = [V N(d1) - D e^{-rT} N(d2) - E,  N(d1) s V - sigma_E E] = 0.

    Partial derivatives (with phi the normal density and the identity V phi(d1) = D e^{-rT} phi(d2)):
      dE/dV = N(d1),  dE/ds = V phi(d1) sqrt(T)  (vega)
      d(N(d1) s V)/dV = s N(d1) + s V phi(d1) dd1/dV,     dd1/dV = 1 / (V s sqrt(T))
      d(N(d1) s V)/ds = V N(d1) + s V phi(d1) dd1/ds,     dd1/ds = -d2 / s
    Started from V = E + D e^{-rT}, s = sigma_E E / V (the leverage-adjusted equity volatility).
    """
    V = E + D * np.exp(-r * T)
    s = sigma_E * E / V
    sqT = np.sqrt(T)
    for k in range(1, max_iter + 1):
        Ev, d1, d2 = merton_equity(V, s, D, r, T)
        Nd1, pd1 = norm.cdf(d1), norm.pdf(d1)
        F1 = Ev - E
        F2 = Nd1 * s * V - sigma_E * E
        J = np.array([[Nd1, V * pd1 * sqT],
                      [s * Nd1 + s * V * pd1 / (V * s * sqT), V * Nd1 + s * V * pd1 * (-d2 / s)]])
        step = np.linalg.solve(J, [F1, F2])
        V_new, s_new = V - step[0], s - step[1]
        if V_new <= 0 or s_new <= 0:  # damped step keeps the iterate in the domain
            V_new, s_new = max(V - 0.5 * step[0], 1e-9), max(s - 0.5 * step[1], 1e-9)
        if abs(V_new - V) < tol * max(1.0, V) and abs(s_new - s) < tol:
            V, s = V_new, s_new
            break
        V, s = V_new, s_new
    _, d1, d2 = merton_equity(V, s, D, r, T)
    drift = r if mu is None else mu
    dd = (np.log(V / D) + (drift - 0.5 * s ** 2) * T) / (s * sqT)
    return MertonFit(float(V), float(s), d1, d2, float(dd), float(norm.cdf(-dd)), k)


def solve_merton_scipy(E, sigma_E, D, r=0.04, T=1.0):
    """Production cross-check: scipy.optimize.root (hybr) on the same two equations."""
    from scipy.optimize import root

    def F(x):
        V, s = x
        Ev, d1, _ = merton_equity(V, s, D, r, T)
        return [Ev - E, norm.cdf(d1) * s * V - sigma_E * E]

    V0 = E + D * np.exp(-r * T)
    sol = root(F, [V0, sigma_E * E / V0], method="hybr", tol=1e-14)
    return sol.x, sol.success


def hazard_from_spread(spread: float, recovery: float = 0.4) -> float:
    """Credit triangle: s = lambda (1 - R)  =>  lambda = s / (1 - R)."""
    return spread / (1.0 - recovery)


def pd_from_hazard(lam: float, T: float) -> float:
    return float(1.0 - np.exp(-lam * T))


def vasicek_conditional_pd(pd: float | np.ndarray, rho: float, z: float | np.ndarray) -> np.ndarray:
    return norm.cdf((norm.ppf(pd) - np.sqrt(rho) * np.asarray(z)) / np.sqrt(1.0 - rho))


def vasicek_lhp_cdf(x: np.ndarray, pd: float, rho: float) -> np.ndarray:
    """Pr(portfolio default rate <= x) for an infinitely granular homogeneous portfolio."""
    x = np.clip(np.asarray(x, float), 1e-15, 1 - 1e-15)
    return norm.cdf((np.sqrt(1 - rho) * norm.ppf(x) - norm.ppf(pd)) / np.sqrt(rho))


def vasicek_lhp_quantile(q: float, pd: float, rho: float) -> float:
    """Default-rate quantile: the Basel IRB formula's core, N((N^-1(pd) + sqrt(rho) N^-1(q)) / sqrt(1-rho))."""
    return float(norm.cdf((norm.ppf(pd) + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1 - rho)))


def sp_matrix_from_reference(tables: dict, horizon: str = "1y", drop_paid_off: bool = True,
                             collapse: bool = True) -> tuple[list[str], np.ndarray]:
    """Build a row-stochastic matrix (default absorbing) from the parsed S&P NRSRO Exhibit 1 table.

    Withdrawn ('Paid Off') ratings are removed and rows renormalised (the standard 'NR-adjusted'
    convention). With ``collapse`` the 21 notches become 8 grades (AAA, AA, A, BBB, BB, B, CCC/C, D)
    by averaging notch rows weighted by issuer counts, which steadies small cohorts.
    """
    t = tables[horizon]
    cols = [c for c in t["columns"] if not (drop_paid_off and c == "Paid Off")]
    notches = [c for c in cols if c != "Default"]
    states = notches + ["Default"]
    n = len(states)
    P = np.zeros((n, n))
    counts = np.zeros(n)
    for i, s in enumerate(notches):
        row = t["rows"].get(s)
        if row is None:
            continue
        nobs = row.get("n")
        for j, c in enumerate(states):
            P[i, j] = row.get("pct", {}).get(c, 0.0) or 0.0
        tot = P[i].sum()
        if tot > 0 and isinstance(nobs, (int, float)) and np.isfinite(nobs) and nobs > 0:
            P[i] /= tot
            counts[i] = nobs
        else:
            P[i] = 0.0
    P[-1, -1] = 1.0
    if not collapse:
        # notches without issuers at the start of the period are dropped (no information on their moves)
        keep = [i for i in range(n - 1) if counts[i] > 0] + [n - 1]
        Pk = P[np.ix_(keep, keep)]
        Pk[:-1] /= Pk[:-1].sum(1, keepdims=True)  # moves into dropped notches are reassigned pro rata
        return [states[i] for i in keep], Pk
    grade = {"AAA": "AAA", "AA+": "AA", "AA": "AA", "AA-": "AA", "A+": "A", "A": "A", "A-": "A",
             "BBB+": "BBB", "BBB": "BBB", "BBB-": "BBB", "BB+": "BB", "BB": "BB", "BB-": "BB",
             "B+": "B", "B": "B", "B-": "B", "CCC+": "CCC/C", "CCC": "CCC/C", "CCC-": "CCC/C",
             "CC": "CCC/C", "C": "CCC/C", "Default": "D"}
    G = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C", "D"]
    gi = {g: k for k, g in enumerate(G)}
    Pg = np.zeros((len(G), len(G)))
    w = np.zeros(len(G))
    for i, s in enumerate(states[:-1]):
        if counts[i] <= 0:
            continue
        rowg = np.zeros(len(G))
        for j, c in enumerate(states):
            rowg[gi[grade[c]]] += P[i, j]
        Pg[gi[grade[s]]] += counts[i] * rowg
        w[gi[grade[s]]] += counts[i]
    for k in range(len(G) - 1):
        if w[k] > 0:
            Pg[k] /= w[k]
    Pg[-1, -1] = 1.0
    return G, Pg
