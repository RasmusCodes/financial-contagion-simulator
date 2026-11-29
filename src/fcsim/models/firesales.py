"""Fire sales through overlapping portfolios (derivations: docs/math/07-fire-sales.md).

Greenwood, Landier & Thesmar (2015), "Vulnerable banks". N banks, K asset classes.
    a_i   total assets of bank i, A = diag(a)          e_i equity, E = sum_i e_i
    M     (N x K) portfolio weights, rows sum to one
    b_i   leverage debt/equity, B = diag(b)
    F     (K,) return shock on each asset class
    L     (K x K) diag price impact: return per dollar of net sales of the asset (ell_k)

1. Direct loss of bank i: a_i (M F)_i.
2. Leverage targeting: to keep debt/equity at b_i after losing a_i R_i, bank i sells x_i = -b_i a_i R_i dollars
   of assets and repays debt (derivation in the docs), proportionally to its holdings: sales vector
   M^T B A M F (dollars of each asset sold; negative F gives positive sales after the sign flip).
3. Price impact: asset returns L M^T B A M F (one round).
4. Spillover losses: A M L M^T B A M F (dollars) for every holder.

Closed forms (one round, signs chosen so that losses are positive for a negative shock F):
    aggregate vulnerability  AV  = 1' A M L M' B A M F / E
    systemicness             S_i = 1' A M L M' m_i b_i a_i (m_i' F) / E    (sum_i S_i = AV)
    indirect vulnerability   IV_i = (A M L M' B A M F)_i / e_i
The multi-round function iterates steps 2-4 with defaults (equity <= 0 sells everything).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GLTResult:
    aggregate_vulnerability: float
    systemicness: np.ndarray
    indirect_vulnerability: np.ndarray
    direct_loss: np.ndarray        # dollars, positive = loss
    spillover_loss: np.ndarray     # dollars, positive = loss
    sales: np.ndarray              # dollars sold per asset class
    price_impact: np.ndarray       # return of each asset class caused by the sales (negative = price falls)


def glt(assets: np.ndarray, equity: np.ndarray, M: np.ndarray, F: np.ndarray, ell: np.ndarray,
        debt: np.ndarray | None = None) -> GLTResult:
    with np.errstate(divide="ignore", invalid="ignore"):
        return _glt(assets, equity, M, F, ell, debt)


def _glt(assets, equity, M, F, ell, debt) -> GLTResult:
    a = np.asarray(assets, float)
    e = np.asarray(equity, float)
    M = np.asarray(M, float)
    F = np.asarray(F, float)
    ell = np.asarray(ell, float)
    d = a - e if debt is None else np.asarray(debt, float)
    b = np.where(e > 0, d / e, 0.0)
    E = e.sum()
    R = M @ F                             # return on assets of each bank (negative = loss)
    direct = -a * R                       # dollar loss
    x = -b * a * R                        # dollars each bank sells (positive when R < 0)
    sales = M.T @ x                       # dollars sold of each asset class
    impact = -ell * sales                 # return caused by the sales
    spill = -(a * (M @ impact))           # dollar loss of each holder from the impact
    AV = spill.sum() / E
    common = (a @ M) * ell                # 1' A M L  (K,)
    S = (M @ common) * x / E              # contribution of each seller: (1'AML M' m_i) b_i a_i (-m_i'F) / E
    IV = np.where(e > 0, spill / e, np.inf)
    return GLTResult(float(AV), S, IV, direct, spill, sales, impact)


@dataclass
class FireSaleCascade:
    equity: np.ndarray
    defaulted: np.ndarray
    default_round: np.ndarray
    prices: np.ndarray            # final prices relative to 1
    total_sales: np.ndarray       # dollars sold per asset over all rounds
    rounds: int
    path_prices: np.ndarray       # (rounds+1, K)
    path_equity: np.ndarray       # (rounds+1, N)


def leverage_targeting_cascade(holdings: np.ndarray, equity: np.ndarray, shock: np.ndarray, ell: np.ndarray, *,
                               impact: str = "linear", max_rounds: int = 100, tol: float = 1e-10) -> FireSaleCascade:
    """Iterated GLT dynamics in dollars.

    holdings[i, k] = market value of bank i's position in asset k (so a_i = row sum, M = rows / a_i).
    Each round: banks absorb the price change on their positions, then sell to restore their initial
    leverage b_i (defaulted banks liquidate everything); aggregate sales move prices by
    linear:      p_k <- p_k (1 - ell_k * sales_k)
    exponential: p_k <- p_k exp(-ell_k * sales_k)   (keeps prices positive; Cifuentes-Ferrucci-Shin form)
    Sales are capped by remaining holdings.
    """
    H = np.asarray(holdings, float).copy()
    e = np.asarray(equity, float).copy()
    ell = np.asarray(ell, float)
    N, K = H.shape
    a0 = H.sum(1)
    debt = a0 - e
    b0 = np.where(e > 0, debt / e, 0.0)
    p = np.ones(K)
    # initial exogenous shock (returns)
    dp = np.asarray(shock, float)
    loss = H @ dp
    H = H * (1 + dp)
    p = p * (1 + dp)
    e = e + loss
    defaulted = e <= 0
    rnd = np.where(defaulted, 0, -1)
    total_sales = np.zeros(K)
    path_p, path_e = [p.copy()], [e.copy()]
    r = 0
    for r in range(1, max_rounds + 1):
        a = H.sum(1)
        debt_now = a - e
        # target assets so that debt/equity = b0 after repaying x of debt with x of sales
        target_assets = np.where(defaulted, 0.0, (b0 + 1) * np.maximum(e, 0.0))
        x = np.clip(a - target_assets, 0.0, a)        # dollars to sell
        frac = np.where(a > 0, x / np.where(a > 0, a, 1.0), 0.0)
        sold = H * frac[:, None]                     # pro-rata sales
        sales = sold.sum(0)
        total_sales += sales
        H = H - sold
        if impact == "linear":
            ret = -np.minimum(ell * sales, 0.999)
        else:
            ret = np.exp(-ell * sales) - 1
        # sellers realise the impact on what they sell (sold at the post-impact price) and all holders
        # mark remaining holdings: equity change = (H + sold) * ret
        loss = (H + sold) @ ret
        H = H * (1 + ret)
        p = p * (1 + ret)
        e = e + loss
        debt_now = debt_now - x  # repaid with sale proceeds (approximation: proceeds at pre-impact value)
        new = (~defaulted) & (e <= 0)
        defaulted |= new
        rnd[new] = r
        path_p.append(p.copy())
        path_e.append(e.copy())
        if sales.sum() < tol and not new.any():
            break
    return FireSaleCascade(e, defaulted, rnd, p, total_sales, r, np.array(path_p), np.array(path_e))
