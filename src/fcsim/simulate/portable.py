"""Portable Monte Carlo: the exact algorithm of web/js/montecarlo.js, in Python.

Uses fcsim.rng.Xoshiro128 (bit-identical to the browser generator), the AS241 inverse normal (ppnd16, also
implemented identically in web/js/rng.js) and the same draw order, so a Monte Carlo run in the terminal can be
replayed number for number here. The research Monte Carlo (fcsim.simulate.montecarlo) uses numpy instead.
"""
from __future__ import annotations

import math

import numpy as np

from ..rng import Xoshiro128
from .engine import EngineInputs, EngineParams, ShockState, run_engine

_A = [3.3871328727963666080e0, 1.3314166789178437745e+2, 1.9715909503065514427e+3, 1.3731693765509461125e+4,
      4.5921953931549871457e+4, 6.7265770927008700853e+4, 3.3430575583588128105e+4, 2.5090809287301226727e+3]
_B = [1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2, 5.3941960214247511077e+3, 2.1213794301586595867e+4,
      3.9307895800092710610e+4, 2.8729085735721942674e+4, 5.2264952788528545610e+3]
_C = [1.42343711074968357734e0, 4.63033784615654529590e0, 5.76949722146069140550e0, 3.64784832476320460504e0,
      1.27045825245236838258e0, 2.41780725177450611770e-1, 2.27238449892691845833e-2, 7.74545014278341407640e-4]
_D = [1.0, 2.05319162663775882187e0, 1.67638483018380384940e0, 6.89767334985100004550e-1,
      1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4, 1.05075007164441684324e-9]
_E = [6.65790464350110377720e0, 5.46378491116411436990e0, 1.78482653991729133580e0, 2.96560571828504891230e-1,
      2.65321895265761230930e-2, 1.24266094738807843860e-3, 2.71155556874348757815e-5, 2.01033439929228813265e-7]
_F = [1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
      7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7, 2.04426310338993978564e-15]


def _poly(c, x):
    return ((((((c[7] * x + c[6]) * x + c[5]) * x + c[4]) * x + c[3]) * x + c[2]) * x + c[1]) * x + c[0]


def ppnd16(p: float) -> float:
    """Inverse standard normal CDF, Wichura (1988) algorithm AS241."""
    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return q * _poly(_A, r) / _poly(_B, r)
    r = p if q < 0 else 1 - p
    r = math.sqrt(-math.log(r))
    if r <= 5:
        r -= 1.6
        v = _poly(_C, r) / _poly(_D, r)
    else:
        r -= 5
        v = _poly(_E, r) / _poly(_F, r)
    return -v if q < 0 else v


def run_monte_carlo_portable(inp: EngineInputs, prm: EngineParams, cfg: dict, meta: dict,
                             base_shock: ShockState | None = None) -> dict:
    n, K, N = inp.n, inp.holdings.shape[1], int(cfg["n_paths"])
    rng = Xoshiro128(int(cfg["seed"]))
    sector = list(meta.get("sector") or [0] * n)
    S = max([1] + [s + 1 for s in sector])
    rg, rs = float(cfg["rho_global"]), float(cfg["rho_sector"])
    sg, ss, ri = math.sqrt(rg), math.sqrt(rs), math.sqrt(1 - rg - rs)
    finite = np.isfinite(inp.equity) & ~inp.no_default
    E0sum = float(inp.equity[finite].sum())
    pdv = meta.get("pd") or [None] * n
    volv = meta.get("asset_vol") or [None] * n
    thr = [ppnd16(min(max(pdv[i] if pdv[i] is not None and np.isfinite(pdv[i]) else cfg["pd_default"], 1e-8), 0.999))
           for i in range(n)]
    vol = [volv[i] if volv[i] is not None and np.isfinite(volv[i]) else cfg["asset_vol_default"] for i in range(n)]
    out = {"n_defaults": [], "contagion_defaults": [], "fundamental_defaults": [], "equity_loss_pct": []}
    freq = np.zeros(n)
    ffreq = np.zeros(n)
    for _ in range(N):
        zg = rng.normal()
        zs = [rng.normal() for _ in range(S)]
        X = [sg * zg + ss * zs[sector[i]] + ri * rng.normal() for i in range(n)]
        if base_shock is None:
            sh = ShockState.empty(n, K)
        else:
            sh = ShockState(base_shock.initial_default.copy(), base_shock.equity_hit.copy(),
                            base_shock.capacity_cut.copy(), base_shock.liquidity_outflow.copy(),
                            base_shock.asset_return.copy(), base_shock.label)
        fund = np.zeros(n, bool)
        if cfg.get("mode", "pd") == "asset":
            for i in range(n):
                if not finite[i]:
                    continue
                sh.equity_hit[i] += -vol[i] * X[i] * inp.total_assets[i]
                if sh.initial_default[i] or inp.equity[i] - sh.equity_hit[i] <= 0:
                    fund[i] = True
        else:
            for i in range(n):
                if finite[i] and X[i] <= thr[i]:
                    fund[i] = True
                    sh.initial_default[i] = True
        res = run_engine(inp, sh, prm, record_history=False)
        d = res.defaulted & finite
        out["n_defaults"].append(int(d.sum()))
        out["fundamental_defaults"].append(int((fund & finite).sum()))
        out["contagion_defaults"].append(int((d & ~fund).sum()))
        lc = np.minimum(np.maximum(res.loss, 0), np.where(finite, inp.equity, 0.0))
        out["equity_loss_pct"].append(float(lc[finite].sum() / E0sum) if E0sum > 0 else 0.0)
        freq += d
        ffreq += fund & finite
    out["node_default_freq"] = (freq / N).tolist()
    out["node_fundamental_freq"] = (ffreq / N).tolist()
    return out


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score interval, written exactly as web/js/montecarlo.js (exact 0 / 1 at the boundaries)."""
    if n == 0:
        return [math.nan, math.nan]
    p, den = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [0.0 if k == 0 else max(0.0, centre - half), 1.0 if k == n else min(1.0, centre + half)]


def summarize_portable(mc: dict, threshold: float = 0.1) -> dict:
    """Summary statistics of a portable run, identical to summarize() in web/js/montecarlo.js."""
    N = len(mc["n_defaults"])

    def ci(a):
        a = np.asarray(a, float)
        m = float(a.mean())
        se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
        return {"mean": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se}

    cont = list(mc["contagion_defaults"])
    loss = list(mc["equity_loss_pct"])
    k_any = sum(1 for x in cont if x > 0)
    k_sys = sum(1 for x in loss if x >= threshold)
    srt = sorted(loss)
    tail = srt[int(math.floor(0.95 * N)):]
    at_least = {}
    for k in (1, 2, 5, 10):
        c = sum(1 for x in cont if x >= k)
        at_least[str(k)] = {"p": c / N, "ci": wilson(c, N)}
    return {
        "n_paths": N, "mean_defaults": ci(mc["n_defaults"]), "mean_contagion_defaults": ci(cont),
        "mean_equity_loss_pct": ci(loss), "p_any_contagion": {"p": k_any / N, "ci": wilson(k_any, N)},
        "p_systemic_event": {"p": k_sys / N, "ci": wilson(k_sys, N), "threshold": threshold},
        "loss_q95": srt[min(N - 1, int(math.floor(0.95 * N)))], "loss_q99": srt[min(N - 1, int(math.floor(0.99 * N)))],
        "expected_shortfall_95": float(np.mean(tail)) if tail else math.nan, "p_cascade_at_least": at_least,
        "contagion_multiplier": sum(mc["n_defaults"]) / max(sum(mc["fundamental_defaults"]), 1),
    }
