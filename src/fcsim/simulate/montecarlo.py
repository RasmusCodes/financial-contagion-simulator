"""Monte Carlo on top of the engine (derivations: docs/math/11-monte-carlo.md).

Random scenarios: correlated fundamental defaults from a factor copula with each node's annual PD (mode
"pd"), or correlated asset-value shocks with each node's asset volatility (mode "asset"), optionally on top
of a deterministic shock. Each path runs the full contagion engine.

Statistics: means with normal-approximation confidence intervals, probabilities with Wilson score
intervals (they stay inside [0, 1] and behave for rare events), quantiles with bootstrap intervals.
Comparisons between scenarios or interventions use common random numbers: the same seed gives the same
fundamental draws, so the paired difference has far lower variance than independent runs (the variance of
a difference is Var X + Var Y - 2 Cov(X, Y), and CRN makes the covariance large).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.stats import norm

from ..credit.copula import FactorCopula
from .engine import EngineInputs, EngineParams, ShockState, run_engine


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)   # exact endpoints (centre - half cancels to ~1e-18)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (float(lo), float(hi))


def mean_ci(x: np.ndarray, conf: float = 0.95) -> dict[str, float]:
    x = np.asarray(x, float)
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    z = norm.ppf(0.5 + conf / 2)
    return {"mean": m, "se": se, "lo": m - z * se, "hi": m + z * se}


def bootstrap_quantile(x: np.ndarray, q: float, n_boot: int = 500, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    est = float(np.quantile(x, q))
    bs = np.quantile(rng.choice(x, (n_boot, len(x)), replace=True), q, axis=1)
    return {"q": q, "value": est, "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975))}


@dataclass
class MCConfig:
    n_paths: int = 2000
    seed: int = 20261127
    mode: str = "pd"               # "pd" or "asset"
    rho_global: float = 0.15
    rho_sector: float = 0.10
    nu: float | None = None        # Student-t copula degrees of freedom (None = Gaussian)
    pd_default: float = 0.01       # PD for nodes without one
    asset_vol_default: float = 0.10
    systemic_threshold: float = 0.10   # a 'systemic event' = equity loss above this share of system equity


@dataclass
class MCResult:
    n_defaults: np.ndarray
    contagion_defaults: np.ndarray
    fundamental_defaults: np.ndarray
    equity_loss_pct: np.ndarray
    node_default_freq: np.ndarray
    node_fundamental_freq: np.ndarray
    config: MCConfig

    def summary(self) -> dict[str, Any]:
        N = len(self.n_defaults)
        cont = self.contagion_defaults
        out = {
            "n_paths": N,
            "mean_defaults": mean_ci(self.n_defaults),
            "mean_contagion_defaults": mean_ci(cont),
            "mean_equity_loss_pct": mean_ci(self.equity_loss_pct),
            "p_any_contagion": {"p": float((cont > 0).mean()), "ci": wilson_interval(int((cont > 0).sum()), N)},
            "p_systemic_event": {"p": float((self.equity_loss_pct >= self.config.systemic_threshold).mean()),
                                 "threshold": self.config.systemic_threshold,
                                 "ci": wilson_interval(int((self.equity_loss_pct >= self.config.systemic_threshold).sum()), N)},
            "loss_q95": bootstrap_quantile(self.equity_loss_pct, 0.95),
            "loss_q99": bootstrap_quantile(self.equity_loss_pct, 0.99),
            "expected_shortfall_95": float(np.mean(np.sort(self.equity_loss_pct)[int(0.95 * N):])) if N >= 20 else float("nan"),
            "contagion_multiplier": float(self.n_defaults.sum() / max(self.fundamental_defaults.sum(), 1)),
        }
        ks = [1, 2, 5, 10]
        out["p_cascade_at_least"] = {str(k): {"p": float((cont >= k).mean()),
                                              "ci": wilson_interval(int((cont >= k).sum()), N)} for k in ks}
        return out

    def running_mean(self, field: str = "equity_loss_pct") -> dict[str, np.ndarray]:
        x = getattr(self, field)
        k = np.arange(1, len(x) + 1)
        m = np.cumsum(x) / k
        s2 = np.maximum(np.cumsum(x * x) / k - m * m, 0.0)
        se = np.sqrt(s2 / np.maximum(k - 1, 1))
        return {"n": k, "mean": m, "se": se}


def draw_scenarios(inp: EngineInputs, cfg: MCConfig, pd: np.ndarray | None = None,
                   asset_vol: np.ndarray | None = None, sector: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """All random draws of a run, generated up front so that scenarios and interventions can share them."""
    rng = np.random.default_rng(cfg.seed)
    n = inp.n
    pdv = np.where(np.isfinite(pd), pd, cfg.pd_default) if pd is not None else np.full(n, cfg.pd_default)
    cop = FactorCopula(pd=np.clip(pdv, 1e-8, 0.999), rho_global=cfg.rho_global, rho_sector=cfg.rho_sector,
                       sector=sector, nu=cfg.nu)
    X = cop.latent(cfg.n_paths, rng)
    out = {"latent": X, "threshold": cop.thresholds()}
    if cfg.mode == "asset":
        vol = np.where(np.isfinite(asset_vol), asset_vol, cfg.asset_vol_default) if asset_vol is not None \
            else np.full(n, cfg.asset_vol_default)
        # standardise the latent factor draw to unit variance (t-copula draws have var nu/(nu-2))
        scale = np.sqrt(cfg.nu / (cfg.nu - 2)) if cfg.nu and cfg.nu > 2 else 1.0
        out["asset_return"] = vol[None, :] * X / scale
    return out


def run_monte_carlo(inp: EngineInputs, prm: EngineParams, cfg: MCConfig, *, base_shock: ShockState | None = None,
                    draws: dict[str, np.ndarray] | None = None, pd: np.ndarray | None = None,
                    asset_vol: np.ndarray | None = None, sector: np.ndarray | None = None,
                    progress: Callable[[int], None] | None = None) -> MCResult:
    n, K = inp.n, inp.holdings.shape[1]
    draws = draws or draw_scenarios(inp, cfg, pd, asset_vol, sector)
    X, thr = draws["latent"], draws["threshold"]
    N = X.shape[0]
    finite = np.isfinite(inp.equity) & ~inp.no_default
    E0 = np.where(finite, inp.equity, 0.0)
    E0sum = E0.sum()
    n_def = np.zeros(N, int)
    n_cont = np.zeros(N, int)
    n_fund = np.zeros(N, int)
    loss = np.zeros(N)
    freq = np.zeros(n)
    ffreq = np.zeros(n)
    for p in range(N):
        sh = ShockState.empty(n, K) if base_shock is None else _copy_shock(base_shock)
        if cfg.mode == "pd":
            fund = (X[p] <= thr) & finite
            sh.initial_default = sh.initial_default | fund
        else:
            hit = -draws["asset_return"][p] * inp.total_assets
            sh.equity_hit = sh.equity_hit + np.where(finite, hit, 0.0)
            fund = sh.initial_default | (finite & (E0 - sh.equity_hit <= 0))
        res = run_engine(inp, sh, prm, record_history=False)
        d = res.defaulted & finite
        n_def[p] = d.sum()
        n_fund[p] = (fund & finite).sum()
        n_cont[p] = (d & ~fund).sum()
        lc = np.minimum(np.maximum(res.loss, 0), E0)
        loss[p] = lc[finite].sum() / E0sum if E0sum > 0 else 0.0
        freq += d
        ffreq += fund & finite
        if progress and (p + 1) % 200 == 0:
            progress(p + 1)
    return MCResult(n_def, n_cont, n_fund, loss, freq / N, ffreq / N, cfg)


def _copy_shock(s: ShockState) -> ShockState:
    return ShockState(s.initial_default.copy(), s.equity_hit.copy(), s.capacity_cut.copy(),
                      s.liquidity_outflow.copy(), s.asset_return.copy(), s.label)


def paired_difference(a: MCResult, b: MCResult, field: str = "equity_loss_pct") -> dict[str, float]:
    """Common-random-numbers comparison: mean of b - a with a CI, and the variance saving vs independence."""
    x, y = getattr(a, field).astype(float), getattr(b, field).astype(float)
    d = y - x
    ci = mean_ci(d)
    var_ind = x.var(ddof=1) + y.var(ddof=1)
    ci["variance_reduction_vs_independent"] = float(1 - d.var(ddof=1) / var_ind) if var_ind > 0 else float("nan")
    return ci
