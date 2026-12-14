"""Example inputs for the terminal's Math lab and this package's reference results for them.

The browser computes the Math lab cards itself (web/js/mathcore.js). ``examples()`` is written to
web/data/math.json so the cards and this module start from the same numbers; ``reference()`` is written to
web/test/vectors.json, and web/test/parity.mjs requires the browser to reproduce it. ``logm_steps()`` records
the intermediate steps of annualising a ten-year rating matrix, which the card shows as computed here (the
browser has no eigensolver).
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import markov, reconstruct
from .credit import models as credit
from .data.provenance import ROOT
from .graph import algorithms as G
from .graph import centrality as C
from .models import crossholdings, eisenberg_noe, firesales, infectious, threshold
from .rng import Xoshiro128
from .simulate.portable import ppnd16

# ----------------------------------------------------------------------------- inputs
CENTRALITY = {
    "names": ["A", "B", "C", "D", "E", "F", "G"],
    # W[i, j] = exposure of i to j ($bn): losses travel from j back to i
    "W": [[0, 3, 1, 0, 0, 0, 0],
          [0, 0, 2, 4, 0, 0, 0],
          [2, 0, 0, 0, 1, 0, 0],
          [0, 1, 0, 0, 3, 1, 0],
          [1, 0, 0, 0, 0, 2, 0],
          [0, 0, 0, 1, 0, 0, 2],
          [1, 0, 0, 0, 2, 0, 0]],
    "katz_fracs": [0.3, 0.6, 0.9], "dampings": [0.5, 0.85, 0.95],
}
COMPONENTS = {
    "names": ["I1", "I2", "C1", "C2", "C3", "C4", "O1", "O2", "T"],
    "edges": [[1, 0], [0, 2], [1, 8], [2, 3], [3, 4], [4, 2], [4, 5], [5, 3], [5, 6], [6, 7]],
}
CLEARING = {"names": ["Bank A", "Bank B", "Bank C", "Bank D"],
            "L": [[0, 6, 4, 0], [2, 0, 5, 3], [3, 3, 0, 4], [5, 2, 3, 0]], "e": [0.4, 1.0, 1.5, 1.5],
            "grid": [[1.5, 1.0, 1.0], [1.5, 0.9, 0.9], [1.5, 0.5, 0.9], [1.5, 0.9, 0.5], [1.5, 0.5, 0.5],
                     [2.8, 1.0, 1.0], [2.8, 0.8, 0.8], [0.5, 0.7, 0.7]]}   # [outside assets of D, alpha, beta]
FIRESALE = {"banks": ["Bank 1", "Bank 2", "Bank 3", "Bank 4"], "assets": ["Treasuries", "MBS", "Loans"],
            "holdings": [[40, 30, 30], [10, 50, 40], [20, 10, 70], [60, 5, 35]],   # $bn
            "equity": [8, 6, 10, 12], "ell": [0.00005, 0.0003, 0.0006],              # return per $bn sold
            "max_rounds": 40,
            "grid": [[-0.10, 1.0], [-0.05, 1.0], [-0.20, 1.0], [-0.10, 2.0], [-0.10, 3.0], [-0.25, 3.0]]}  # [MBS shock, impact x]
CROSSHOLD = {"names": ["A", "B", "C", "D", "E"],
             "C": [[0, .2, .1, 0, 0], [.1, 0, .2, .1, 0], [0, .1, 0, .2, .1], [.1, 0, .1, 0, .2], [.2, .1, 0, .1, 0]],
             "q0": [10, 10, 10, 10, 10],
             "grid": [[0.3, 0.9, 3.0], [0.5, 0.9, 3.0], [0.5, 0.9, 0.0], [0.8, 0.95, 4.0], [0.2, 0.97, 2.0]]}  # [shock to A, theta, beta]
INFECTIOUS = {"names": ["Firm 1", "Firm 2", "Firm 3", "Firm 4"], "lam0": [0.02, 0.03, 0.05, 0.04],
              # contagion pattern: who raises whose default intensity (scaled by the slider)
              "pattern": [[0, 1, 1, 0], [1, 0, 1, 1], [0, 1, 0, 1], [1, 0, 1, 0]],
              "grid": [[0.0, 5.0], [0.2, 5.0], [0.5, 5.0], [0.5, 1.0], [1.0, 10.0]]}    # [contagion strength, T years]
MERTON = {"cases": [[40.0, 0.6, 60.0, 0.04, 1.0], [10.0, 0.9, 90.0, 0.04, 1.0], [80.0, 0.3, 30.0, 0.02, 2.0],
                    [25.0, 0.5, 100.0, 0.04, 1.0]]}       # [equity, equity vol, debt, rate, horizon]
VASICEK = {"grid": [[0.01, 0.05], [0.02, 0.12], [0.05, 0.12], [0.02, 0.3]],    # [PD, rho]
           "x": [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], "z": [-3, -2, -1, 0, 1, 2, 3], "q": [0.99, 0.999],
           "pool": {"n": 100, "draws": 400, "seed": 7, "pd": 0.02, "rho": 0.12}}
RECON = {"kappas": [0.25, 0.5, 1.0]}


def _bis_top6() -> dict[str, Any]:
    """Claims among the six largest reporting banking systems of the shipped BIS network ($bn)."""
    p = json.loads((ROOT / "web" / "data" / "networks" / "bis-banks.json").read_text(encoding="utf-8"))
    ids = p["engine"]["ids"]
    ta = {n["id"]: float((n.get("attrs") or {}).get("total_assets") or 0.0) for n in p["nodes"]}
    top = sorted(ids, key=lambda i: -ta[i])[:6]
    idx = [ids.index(i) for i in top]
    A = np.zeros((len(ids), len(ids)))
    for i, j, v in p["engine"]["A"]:
        A[i, j] = v
    X = A[np.ix_(idx, idx)] / 1000.0
    np.fill_diagonal(X, 0.0)
    names = {n["id"]: n["name"].replace(" banks", "") for n in p["nodes"]}
    return {"ids": top, "names": [names[i] for i in top], "X": np.round(X, 3).tolist(), "as_of": p.get("as_of")}


def examples() -> dict[str, Any]:
    return {"centrality": CENTRALITY, "components": COMPONENTS, "clearing": CLEARING, "firesale": FIRESALE,
            "crosshold": CROSSHOLD, "infectious": INFECTIOUS, "merton": MERTON, "vasicek": VASICEK,
            "recon": {**RECON, **_bis_top6()}}


# ----------------------------------------------------------------------------- reference results
def _brandes_sources(adj: list[list[int]]) -> list[dict]:
    n = len(adj)
    out = []
    for s in range(n):
        S, P, sigma = C._sssp_unweighted(adj, s)
        order = list(S)
        delta = np.zeros(n)
        while S:
            w = S.pop()
            for v in P[w]:
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w])
        out.append({"order": [int(v) for v in order], "sigma": sigma.tolist(), "delta": delta.tolist()})
    return out


def _vasicek_pool(n: int, draws: int, seed: int, pd: float, rho: float) -> list[int]:
    rng = Xoshiro128(seed)
    thr = ppnd16(pd)
    a, b = np.sqrt(rho), np.sqrt(1 - rho)
    counts = []
    for _ in range(draws):
        z = rng.normal()
        counts.append(sum(1 for _ in range(n) if a * z + b * rng.normal() <= thr))
    return counts


def reference() -> dict[str, Any]:
    ex = examples()
    out: dict[str, Any] = {}

    W = np.array(CENTRALITY["W"], float)
    rho = C.spectral_radius(W)
    x_eig, err = C.eigenvector_centrality(W, return_history=True)
    hub, auth = C.hits(W)
    out["centrality"] = {
        "rho": rho, "eigenvector": x_eig.tolist(), "eigenvector_iterations": int(len(err)),
        "katz": {str(f): C.katz_centrality(W, alpha=f / rho).tolist() for f in CENTRALITY["katz_fracs"]},
        "pagerank": {str(d): C.pagerank(W, d=d).tolist() for d in CENTRALITY["dampings"]},
        "hub": hub.tolist(), "authority": auth.tolist(),
        "betweenness": C.betweenness((W != 0).astype(float)).tolist(), "closeness": C.closeness(W).tolist(),
        "in_strength": W.sum(0).tolist()}

    n = len(COMPONENTS["names"])
    B = np.zeros((n, n))
    for i, j in COMPONENTS["edges"]:
        B[i, j] = 1.0
    out["components"] = {"scc": [[int(v) for v in c] for c in G.strongly_connected_components(B)],
                         "bowtie": {k: [int(v) for v in vs] for k, vs in G.bowtie(B).items()},
                         "betweenness": C.betweenness(B).tolist(), "sources": _brandes_sources(G.adjacency_lists(B))}

    L = np.array(CLEARING["L"], float)
    rows = []
    for eD, alpha, beta in CLEARING["grid"]:
        e = np.array(CLEARING["e"], float)
        e[3] = eD
        r = eisenberg_noe.fictitious_default(L, e, alpha=alpha, beta=beta)
        path = eisenberg_noe.picard_path(L, e, alpha=alpha, beta=beta)
        rows.append({"eD": eD, "alpha": alpha, "beta": beta, "p": r.p.tolist(), "wave": r.default_wave.tolist(),
                     "equity": r.equity.tolist(), "picard_last": path[-1].tolist(), "picard_steps": int(len(path))})
    out["clearing"] = rows

    H = np.array(FIRESALE["holdings"], float)
    a = H.sum(1)
    Mw = H / a[:, None]
    eq = np.array(FIRESALE["equity"], float)
    rows = []
    for shock, scale in FIRESALE["grid"]:
        F = np.array([0.0, shock, 0.0])
        ell = np.array(FIRESALE["ell"]) * scale
        g = firesales.glt(a, eq, Mw, F, ell)
        c = firesales.leverage_targeting_cascade(H, eq, F, ell, max_rounds=FIRESALE["max_rounds"])
        rows.append({"shock": shock, "scale": scale, "AV": g.aggregate_vulnerability, "S": g.systemicness.tolist(),
                     "IV": g.indirect_vulnerability.tolist(), "direct": g.direct_loss.tolist(),
                     "spill": g.spillover_loss.tolist(), "sales": g.sales.tolist(), "impact": g.price_impact.tolist(),
                     "cascade": {"prices": c.path_prices.tolist(), "equity": c.path_equity.tolist(),
                                 "default_round": c.default_round.tolist(), "rounds": int(c.rounds)}})
    out["firesale"] = rows

    Cm = np.array(CROSSHOLD["C"], float)
    q0 = np.array(CROSSHOLD["q0"], float)
    rows = []
    for shock, theta, beta in CROSSHOLD["grid"]:
        q = q0.copy()
        q[0] *= 1 - shock
        r = crossholdings.egj_cascade(Cm, q0, q, theta, beta)
        rows.append({"shock": shock, "theta": theta, "beta": beta, "v": r.v.tolist(), "v0": r.v0.tolist(),
                     "failure_round": r.failure_round.tolist(), "rounds": int(r.rounds)})
    out["crosshold"] = {"dependency": crossholdings.dependency_matrix(Cm).tolist(), "rows": rows}

    lam0 = np.array(INFECTIOUS["lam0"], float)
    pat = np.array(INFECTIOUS["pattern"], float)
    rows = []
    for b, T in INFECTIOUS["grid"]:
        ex_ = infectious.exact(lam0, b * pat, T)
        mf = infectious.mean_field(lam0, b * pat, T)
        rows.append({"b": b, "T": T, "exact_pmf": ex_.count_pmf.tolist(), "exact_marginal": ex_.marginal.tolist(),
                     "mf_pmf": mf.count_pmf.tolist(), "mf_marginal": mf.marginal.tolist()})
    out["infectious"] = rows

    rows = []
    for E, sE, D, r, T in MERTON["cases"]:
        f = credit.solve_merton(E, sE, D, r, T)
        rows.append({"in": [E, sE, D, r, T], "V": f.V, "sigma_V": f.sigma_V, "d1": f.d1, "d2": f.d2,
                     "dd": f.distance_to_default, "pd": f.pd, "iterations": f.iterations})
    out["merton"] = rows

    rows = []
    for pd, rho in VASICEK["grid"]:
        rows.append({"pd": pd, "rho": rho,
                     "cond": credit.vasicek_conditional_pd(pd, rho, np.array(VASICEK["z"], float)).tolist(),
                     "cdf": credit.vasicek_lhp_cdf(np.array(VASICEK["x"], float), pd, rho).tolist(),
                     "quantiles": [credit.vasicek_lhp_quantile(q, pd, rho) for q in VASICEK["q"]]})
    pool = VASICEK["pool"]
    out["vasicek"] = {"rows": rows, "pool_counts": _vasicek_pool(pool["n"], pool["draws"], pool["seed"], pool["pd"], pool["rho"])}

    X = np.array(ex["recon"]["X"], float)
    a_, l_ = X.sum(1), X.sum(0)
    me = reconstruct.max_entropy(a_, l_)
    md = reconstruct.min_density(a_, l_)
    fp = reconstruct.fitness_probabilities(a_, l_, float((X > 0).sum()))
    casc = {}
    m = len(a_)
    for kappa in RECON["kappas"]:
        K = kappa * a_
        res = {}
        for name, M_ in (("true", X), ("max_entropy", me), ("min_density", md)):
            res[name] = [int(threshold.threshold_cascade(M_, K, np.eye(m, dtype=bool)[i]).defaulted.sum()) - 1
                         for i in range(m)]
        casc[str(kappa)] = res
    out["recon"] = {"max_entropy": me.tolist(), "min_density": md.tolist(), "fitness_p": fp.tolist(), "cascades": casc}
    return out


# ----------------------------------------------------------------------------- matrix logarithm steps
def _rownorm(M: np.ndarray) -> float:
    return float(np.abs(M).sum(1).max())


def logm_steps() -> dict[str, Any]:
    """Every intermediate step of annualising the S&P ten-year cohort matrix (markov.annualise_transition)."""
    tables = json.loads((ROOT / "data" / "reference" / "sp_corporate_transitions_2025.json").read_text())["tables"]
    states, P10 = credit.sp_matrix_from_reference(tables, "10y")
    _, P1y = credit.sp_matrix_from_reference(tables, "1y")
    eig = np.linalg.eigvals(P10)
    A, n_reflected = markov.reflect_negative_eigenvalues(P10)
    X = A.copy()
    I = np.eye(len(states))
    sqrt_norms = [_rownorm(X - I)]
    s = 0
    while _rownorm(X - I) > 0.25 and s < 60:
        X = markov.sqrtm_denman_beavers(X)
        s += 1
        sqrt_norms.append(_rownorm(X - I))
    Y = X - I
    term, terms, k = Y.copy(), [], 1
    while k <= 400:
        terms.append(_rownorm(term) / k)
        if terms[-1] < 1e-17:
            break
        term = term @ Y
        k += 1
    Lg = (2.0 ** s) * markov.logm_series(X) / 10.0
    off = ~np.eye(len(states), dtype=bool)
    neg_before = [float(-np.minimum(Lg[i][off[i]], 0).sum()) for i in range(len(states))]
    P1 = markov.annualise_transition(P10, 10.0)
    from scipy.linalg import logm
    d = len(states) - 1
    return {
        "states": states, "eigenvalues": sorted(np.real(eig).tolist()),
        "eigenvalues_reflected": sorted(np.real(np.linalg.eigvals(A)).tolist()), "n_reflected": n_reflected,
        "sqrt_norms": sqrt_norms, "square_roots": s, "series_terms": terms,
        "generator_raw": np.round(Lg, 8).tolist(), "negative_mass": neg_before,
        "P1": np.round(P1, 8).tolist(), "P1_cohort": np.round(P1y, 8).tolist(),
        "pd10_cohort": P10[:-1, d].tolist(), "pd10_annualised": np.linalg.matrix_power(P1, 10)[:-1, d].tolist(),
        "pd1_annualised": P1[:-1, d].tolist(), "pd1_cohort": P1y[:-1, d].tolist(),
        "scipy_gap": float(np.abs(np.real(logm(P10)) / 10.0 - (2.0 ** s) * markov.logm_series(X) / 10.0).max()),
    }
