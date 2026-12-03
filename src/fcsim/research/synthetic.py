"""Synthetic experiments (not pre-registered: the data-generating process is known and stated).

S1  Gai-Kapadia contagion window: analytic generating-function result vs Monte Carlo.
S2  Network structure and systemic risk: ER, scale-free (Chung-Lu), core-periphery, small-world, ring and
    complete networks with the same balance sheets, under correlated fundamental defaults (CRN Monte Carlo).
S3  Does centrality predict contagion? Train on 200 random networks, test on 200 new ones: how well does each
    measure rank the systemic impact of single-node defaults, in a fragile and a robust regime.
S4  Interventions with equal capital budgets: uniform vs targeted (by DebtRank, size, eigenvector centrality),
    exposure caps and compression, compared on the same random draws.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as st

from ..graph.centrality import betweenness, eigenvector_centrality, katz_centrality, pagerank, spectral_radius
from ..models.debtrank import debtrank_centrality, leverage_matrix
from ..models.threshold import threshold_cascade_batch
from .. import percolation as pc


@dataclass
class SynthNet:
    kind: str
    A: np.ndarray        # exposures: creditor i -> debtor j
    K: np.ndarray        # capital
    size: np.ndarray     # total assets


def _adjacency(kind: str, n: int, z: float, rng: np.random.Generator, size: np.ndarray) -> np.ndarray:
    if kind == "erdos_renyi":
        M = rng.random((n, n)) < z / (n - 1)
    elif kind == "scale_free":
        w = rng.pareto(1.5, n) + 1.0          # power-law weights (tail exponent 2.5)
        P = np.minimum(1.0, z * np.outer(w, w) / (w.mean() * w.sum()))
        M = rng.random((n, n)) < P
    elif kind == "core_periphery":
        k = max(3, n // 10)
        core = np.argsort(-size)[:k]
        isc = np.zeros(n, bool)
        isc[core] = True
        P = np.zeros((n, n))
        P[np.ix_(isc, isc)] = 0.8
        p_pc = max(0.0, (z * n - 0.8 * k * (k - 1)) / (2 * (n - k) * k))
        P[np.ix_(~isc, isc)] = min(1.0, p_pc)
        P[np.ix_(isc, ~isc)] = min(1.0, p_pc)
        M = rng.random((n, n)) < P
    elif kind == "small_world":
        k = max(1, int(round(z / 2)))
        M = np.zeros((n, n), bool)
        for i in range(n):
            for d in range(1, k + 1):
                j = (i + d) % n
                if rng.random() < 0.1:
                    j = int(rng.integers(n))
                M[i, j] = M[j, i] = True
    elif kind == "ring":
        M = np.zeros((n, n), bool)
        M[np.arange(n), (np.arange(n) + 1) % n] = True
    elif kind == "complete":
        M = np.ones((n, n), bool)
    else:
        raise ValueError(kind)
    np.fill_diagonal(M, False)
    return M


def make_network(kind: str, n: int = 100, z: float = 5.0, *, seed: int = 0, size_sigma: float = 1.0,
                 interbank_share: float = 0.2, capital_ratio: float = 0.04) -> SynthNet:
    """Balance sheets: lognormal sizes (mean 1); interbank assets = share x size, spread over the creditor's
    debtors in proportion to the debtors' sizes; capital = ratio x size."""
    rng = np.random.default_rng(seed)
    size = rng.lognormal(0.0, size_sigma, n) if size_sigma > 0 else np.ones(n)
    size = size / size.mean()
    M = _adjacency(kind, n, z, rng, size)
    W = M * size[None, :]
    rs = W.sum(1)
    A = np.where(rs[:, None] > 0, W / np.where(rs > 0, rs, 1)[:, None], 0.0) * (interbank_share * size)[:, None]
    return SynthNet(kind, A, capital_ratio * size, size)


# ----------------------------------------------------------------------------- S1
def s1_gai_kapadia(zs=None, n: int = 1000, trials: int = 300, seed: int = 0) -> list[dict]:
    zs = zs if zs is not None else [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
    out = []
    for k, z in enumerate(zs):
        a = pc.gk_analytic(z)
        s = pc.gk_simulate(n, z, trials=trials, seed=seed + k)
        out.append({"z": z, "branching": a["branching"], "p_global_analytic": a["p_global_cascade"],
                    "vulnerable_share": a["vulnerable_share"], "p_global_mc": s["p_global_cascade"],
                    "p_global_mc_se": float(np.sqrt(s["p_global_cascade"] * (1 - s["p_global_cascade"]) / trials)),
                    "extent_given_global": s["extent_given_global"], "mean_size": s["mean_size"]})
    return out


# ----------------------------------------------------------------------------- S2
def correlated_defaults(n: int, n_paths: int, pd: float, rho: float, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((n_paths, 1))
    eps = rng.standard_normal((n_paths, n))
    x = np.sqrt(rho) * z + np.sqrt(1 - rho) * eps
    return x <= st.norm.ppf(pd)


def cascade_stats(net: SynthNet, init: np.ndarray, lgd: float = 1.0) -> dict:
    D, _ = threshold_cascade_batch(net.A, net.K, init, lgd=lgd)
    fund = init.sum(1)
    tot = D.sum(1)
    cont = tot - fund
    lost_assets = (D * net.size).sum(1) / net.size.sum()
    contagion_assets = ((D & ~init) * net.size).sum(1) / net.size.sum()
    return {"contagion_defaults": cont, "defaults": tot, "fundamental": fund, "lost_assets_share": lost_assets,
            "contagion_assets_share": contagion_assets}


def s2_structures(n: int = 100, z: float = 5.0, n_paths: int = 4000, pd: float = 0.02, rho: float = 0.2,
                  capital_ratios=(0.04, 0.08), seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    init = correlated_defaults(n, n_paths, pd, rho, rng)  # common random numbers across structures
    single = np.eye(n, dtype=bool)
    out = []
    for cr in capital_ratios:
        for kind in ("erdos_renyi", "scale_free", "core_periphery", "small_world", "ring", "complete"):
            net = make_network(kind, n, z, seed=seed, capital_ratio=cr)
            s = cascade_stats(net, init)
            one = cascade_stats(net, single)
            dens = float((net.A > 0).sum() / (n * (n - 1)))
            cont = s["contagion_defaults"]
            out.append({"capital_ratio": cr, "structure": kind, "density": dens,
                        "spectral_radius_leverage": spectral_radius(leverage_matrix(net.A, net.K)),
                        "p_any_contagion": float((cont > 0).mean()),
                        "mean_contagion_defaults": float(cont.mean()),
                        "p_systemic_10pct_assets": float((s["lost_assets_share"] >= 0.10).mean()),
                        "p_contagion_10pct_assets": float((s["contagion_assets_share"] >= 0.10).mean()),
                        "es95_lost_assets": float(np.mean(np.sort(s["lost_assets_share"])[int(0.95 * n_paths):])),
                        "single_trigger_mean_contagion": float(one["contagion_defaults"].mean()),
                        "single_trigger_max_contagion": int(one["contagion_defaults"].max())})
    return out


# ----------------------------------------------------------------------------- S3
MEASURES = ("size", "in_strength", "out_strength", "eigenvector", "katz", "pagerank", "betweenness", "debtrank")


def node_measures(net: SynthNet) -> dict[str, np.ndarray]:
    A = net.A
    out = {"size": net.size, "in_strength": A.sum(0), "out_strength": A.sum(1)}
    try:
        out["eigenvector"] = eigenvector_centrality(A)
    except RuntimeError:
        out["eigenvector"] = np.full(len(A), np.nan)
    rho = spectral_radius(A)
    out["katz"] = katz_centrality(A, 0.5 / rho) if rho > 0 else np.zeros(len(A))
    out["pagerank"] = pagerank(A.T)   # importance flows from creditors to debtors: rank debtors many lend to
    out["betweenness"] = betweenness((A > 0).astype(float))
    out["debtrank"] = debtrank_centrality(leverage_matrix(A, net.K), value=net.size)
    return out


def systemic_impact(net: SynthNet) -> np.ndarray:
    n = len(net.K)
    D, _ = threshold_cascade_batch(net.A, net.K, np.eye(n, dtype=bool), lgd=1.0)
    D = D & ~np.eye(n, dtype=bool)
    return (D * net.size).sum(1) / net.size.sum()


def s3_centrality_prediction(n_train: int = 200, n_test: int = 200, n: int = 60,
                             regimes=(("fragile", 0.03), ("robust", 0.08)), seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    kinds = ("erdos_renyi", "scale_free", "core_periphery")
    res = {}
    for name, cr in regimes:
        rows = {"train": [], "test": []}
        for split, cnt, off in (("train", n_train, 0), ("test", n_test, 10_000)):
            for k in range(cnt):
                kind = kinds[k % 3]
                z = float(rng.uniform(2, 8))
                net = make_network(kind, n, z, seed=seed + off + k, capital_ratio=cr)
                imp = systemic_impact(net)
                ms = node_measures(net)
                rows[split].append((imp, ms, kind))
        # out-of-sample: per test network, Spearman between each measure and impact (networks with any impact)
        perf = {}
        for m in MEASURES:
            rhos = []
            for imp, ms, _ in rows["test"]:
                if np.ptp(imp) == 0 or np.ptp(ms[m]) == 0 or np.isnan(ms[m]).any():
                    continue
                rhos.append(st.spearmanr(ms[m], imp).statistic)
            perf[m] = {"mean_spearman": float(np.mean(rhos)) if rhos else float("nan"), "n_networks": len(rhos),
                       "se": float(np.std(rhos, ddof=1) / np.sqrt(len(rhos))) if len(rhos) > 1 else float("nan")}
        # learned combination: OLS on train (log measures), applied to test
        def design(ms):
            cols = [np.log1p(np.nan_to_num(ms[m]) / (np.nanmean(ms[m]) + 1e-12)) for m in MEASURES]
            return np.column_stack(cols)
        Xtr = np.vstack([design(ms) for _, ms, _ in rows["train"]])
        ytr = np.concatenate([imp for imp, _, _ in rows["train"]])
        Xd = np.column_stack([np.ones(len(Xtr)), Xtr])
        beta = np.linalg.lstsq(Xd, ytr, rcond=None)[0]
        rhos = []
        for imp, ms, _ in rows["test"]:
            if np.ptp(imp) == 0:
                continue
            pred = np.column_stack([np.ones(len(imp)), design(ms)]) @ beta
            rhos.append(st.spearmanr(pred, imp).statistic)
        perf["learned_combination"] = {"mean_spearman": float(np.mean(rhos)), "n_networks": len(rhos),
                                       "se": float(np.std(rhos, ddof=1) / np.sqrt(len(rhos)))}
        share_any = float(np.mean([np.ptp(imp) > 0 for imp, _, _ in rows["test"]]))
        res[name] = {"capital_ratio": cr, "share_test_networks_with_contagion": share_any, "performance": perf}
    return res


# ----------------------------------------------------------------------------- S4
def s4_interventions(kinds=("erdos_renyi", "scale_free", "core_periphery"), **kw) -> list[dict]:
    out = []
    for kind in kinds:
        for row in s4_interventions_one(kind, **kw):
            out.append({"structure": kind, **row})
    return out


def s4_interventions_one(kind: str = "core_periphery", n: int = 100, z: float = 5.0, n_paths: int = 4000,
                         pd: float = 0.02, rho: float = 0.2, budget: float = 0.25, k: int = 10, seed: int = 21,
                         capital_ratio: float = 0.04) -> list[dict]:
    """Equal-budget capital rules and structural interventions on the same random fundamental defaults."""
    rng = np.random.default_rng(seed)
    net = make_network(kind, n, z, seed=seed, capital_ratio=capital_ratio)
    init = correlated_defaults(n, n_paths, pd, rho, rng)
    base = cascade_stats(net, init)
    extra = budget * net.K.sum()
    ms = node_measures(net)
    variants = {"baseline": net.K}
    variants["capital_uniform"] = net.K * (1 + budget)
    for m in ("debtrank", "size", "eigenvector"):
        top = np.argsort(-np.nan_to_num(ms[m], nan=-np.inf))[:k]
        K2 = net.K.copy()
        K2[top] += extra * net.K[top] / net.K[top].sum()
        variants[f"capital_targeted_{m}"] = K2
    # need-based: the same budget spread over nodes in proportion to their exposure to others' defaults
    expo = net.A.sum(1)
    variants["capital_by_exposure"] = net.K + extra * expo / expo.sum()
    out = []
    for name, K2 in variants.items():
        s = cascade_stats(SynthNet(kind, net.A, K2, net.size), init)
        d = s["contagion_defaults"] - base["contagion_defaults"]
        out.append(_summ(name, s, d, float(K2.sum() - net.K.sum())))
    cap = np.minimum(net.A, 0.25 * net.K[:, None])
    s = cascade_stats(SynthNet(kind, cap, net.K, net.size), init)
    out.append(_summ("exposure_cap_25pct_capital", s, s["contagion_defaults"] - base["contagion_defaults"], 0.0))
    comp = np.maximum(net.A - net.A.T, 0.0)
    s = cascade_stats(SynthNet(kind, comp, net.K, net.size), init)
    out.append(_summ("compression_bilateral_netting", s, s["contagion_defaults"] - base["contagion_defaults"], 0.0))
    return out


def _summ(name, s, d, cost) -> dict:
    n = len(d)
    se = float(d.std(ddof=1) / np.sqrt(n))
    return {"intervention": name, "extra_capital": cost,
            "mean_contagion_defaults": float(s["contagion_defaults"].mean()),
            "p_any_contagion": float((s["contagion_defaults"] > 0).mean()),
            "p_contagion_10pct_assets": float((s["contagion_assets_share"] >= 0.10).mean()),
            "mean_contagion_assets_share": float(s["contagion_assets_share"].mean()),
            "diff_vs_baseline": float(d.mean()), "diff_lo": float(d.mean() - 1.96 * se),
            "diff_hi": float(d.mean() + 1.96 * se)}
