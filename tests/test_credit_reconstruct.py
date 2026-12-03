import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from fcsim import credit, markov, reconstruct

REF = Path(__file__).resolve().parents[1] / "data" / "reference" / "sp_corporate_transitions_2025.json"


def test_merton_roundtrip_and_scipy_agree():
    V, sV, D, r, T = 120.0, 0.25, 100.0, 0.03, 1.0
    E, d1, _ = credit.merton_equity(V, sV, D, r, T)
    sE = norm.cdf(d1) * sV * V / E
    fit = credit.solve_merton(E, sE, D, r, T)
    assert fit.V == pytest.approx(V, rel=1e-9) and fit.sigma_V == pytest.approx(sV, rel=1e-9)
    x, ok = credit.solve_merton_scipy(E, sE, D, r, T)
    assert ok and np.allclose(x, [V, sV], rtol=1e-8)
    assert 0 < fit.pd < 0.5


def test_credit_triangle():
    lam = credit.hazard_from_spread(0.03, 0.4)
    assert lam == pytest.approx(0.05)
    assert credit.pd_from_hazard(lam, 1.0) == pytest.approx(1 - np.exp(-0.05))


def test_vasicek_lhp_against_simulation():
    pd, rho = 0.02, 0.2
    rng = np.random.default_rng(0)
    n, paths = 2000, 4000
    Z = rng.standard_normal(paths)
    cond = credit.vasicek_conditional_pd(pd, rho, Z)
    rates = rng.binomial(n, cond) / n
    for x in (0.01, 0.02, 0.05, 0.1):
        assert (rates <= x).mean() == pytest.approx(float(credit.vasicek_lhp_cdf(x, pd, rho)), abs=0.03)
    q = credit.vasicek_lhp_quantile(0.99, pd, rho)
    assert float(credit.vasicek_lhp_cdf(q, pd, rho)) == pytest.approx(0.99, abs=1e-9)


def test_factor_copula_keeps_marginal_pds():
    pd = np.array([0.01, 0.05, 0.2, 0.5])
    rng = np.random.default_rng(1)
    for nu in (None, 4.0):
        cop = credit.FactorCopula(pd, rho_global=0.3, rho_sector=0.1, nu=nu)
        D = cop.sample_defaults(100_000, rng)
        assert np.allclose(D.mean(0), pd, atol=4 * np.sqrt(pd * (1 - pd) / 100_000) + 1e-4)


def test_sp_one_year_cohort_makes_aaa_look_absorbing():
    # Real-data quirk: all 4 AAA issuers of the 2025 one-year cohort kept AAA, so the empirical
    # one-year matrix has a second closed class and is not a proper absorbing chain.
    tables = json.loads(REF.read_text())["tables"]
    states, P = credit.sp_matrix_from_reference(tables, "1y")
    markov.validate_stochastic(P)
    assert states[-1] == "D" and P[-1, -1] == 1.0
    closed = [c["states"] for c in markov.communicating_classes(P) if c["closed"]]
    assert [0] in closed and [len(states) - 1] in closed


def test_sp_annualised_ten_year_cohort_is_an_absorbing_chain():
    tables = json.loads(REF.read_text())["tables"]
    states, P10 = credit.sp_matrix_from_reference(tables, "10y")
    P1 = markov.annualise_transition(P10, 10.0)
    markov.validate_stochastic(P1, tol=1e-8)
    d = len(states) - 1
    ch = markov.absorbing_chain(P1, absorbing=[d])
    assert np.allclose(ch.B[:, 0], 1.0)  # default is eventually certain from every grade
    cum = markov.cumulative_default_probabilities(P1, d, [1, 3, 10])
    assert np.all(np.diff(cum, axis=1) >= -1e-12)
    # The 10-year default probabilities implied by the annualised chain stay close to the cohort's own
    # column; the gap (largest for BB, 2.6 points) is the price of the fixes that make the generator valid.
    assert np.allclose(markov.matrix_power(P1, 10)[:-1, d], P10[:-1, d], atol=0.05)
    # Same answer as SciPy's principal logarithm with its imaginary part dropped, then the same IRW fix.
    import scipy.linalg as sla
    G = np.real(sla.logm(P10)) / 10.0
    for i in range(G.shape[0]):
        off = [j for j in range(G.shape[0]) if j != i]
        row = G[i, off]
        row[row < 0] = 0.0
        G[i, off] = row
        G[i, i] = -row.sum()
    assert np.allclose(P1, sla.expm(G), atol=1e-8)
    # Why a fix is needed at all: no CCC/C issuer stays CCC/C for ten years, which gives the cohort matrix a
    # negative eigenvalue. A matrix with a negative real eigenvalue has no real logarithm, so no valid
    # one-year generator reproduces it exactly (the embedding problem, here in its plainest form).
    assert np.linalg.eigvals(P10).real.min() < 0


def test_logm_iss_and_sqrtm_match_scipy(rng):
    import scipy.linalg as sla
    P = rng.random((5, 5)) + np.eye(5) * 2
    P /= P.sum(1, keepdims=True)
    P10 = markov.matrix_power(P, 10)
    assert np.allclose(markov.sqrtm_denman_beavers(P10), np.real(sla.sqrtm(P10)), atol=1e-10)
    assert np.allclose(markov.logm_iss(P10), np.real(sla.logm(P10)), atol=1e-9)


def test_max_entropy_matches_marginals(rng):
    a = rng.uniform(1, 10, 8)
    l = rng.uniform(1, 10, 8)
    l *= a.sum() / l.sum()
    X = reconstruct.max_entropy(a, l)
    assert np.allclose(X.sum(1), a, atol=1e-6) and np.allclose(X.sum(0), l, atol=1e-6)
    assert np.allclose(np.diag(X), 0)


def test_min_density_is_sparse_and_matches_marginals(rng):
    a = rng.uniform(1, 10, 12)
    l = rng.uniform(1, 10, 12)
    l *= a.sum() / l.sum()
    for seed in range(20):
        r = np.random.default_rng(seed)
        a = r.uniform(1, 10, 12)
        l = r.uniform(1, 10, 12)
        l *= a.sum() / l.sum()
        X = reconstruct.min_density(a, l)
        assert np.allclose(X.sum(1), a, atol=1e-8) and np.allclose(X.sum(0), l, atol=1e-8)
        assert (X > 1e-12).sum() <= 2 * 12 + 3
        assert np.allclose(np.diag(X), 0) and (X >= -1e-12).all()


def test_fitness_ensemble_hits_link_target_and_gravity_mean(rng):
    n = 20
    a = rng.uniform(1, 10, n)
    l = rng.uniform(1, 10, n)
    l *= a.sum() / l.sum()
    P = reconstruct.fitness_probabilities(a, l, n_links=60)
    assert P.sum() == pytest.approx(60, rel=1e-6)
    ens = reconstruct.fitness_ensemble(a, l, 60, n_samples=4000, seed=3)
    grav = a.sum() * np.outer(a / a.sum(), l / l.sum())
    np.fill_diagonal(grav, 0)
    assert np.allclose(ens.mean(0), grav, rtol=0.25, atol=0.05)


def test_reconstruction_scores_identity():
    X = np.array([[0, 2.0], [1.0, 0]])
    s = reconstruct.reconstruction_scores(X, X)
    assert s["precision"] == 1 and s["recall"] == 1 and s["cosine"] == pytest.approx(1) and s["rel_l1"] == 0
