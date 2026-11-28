import numpy as np
import pytest

from fcsim.models import crossholdings as egj
from fcsim.models import debtrank as dr
from fcsim.models import eisenberg_noe as en
from fcsim.models import firesales as fs
from fcsim.models import infectious as inf
from fcsim.models import production as pr
from fcsim.models import threshold as th


# ----------------------------------------------------------------------------- Eisenberg-Noe
def chain_example():
    # A owes B 10, B owes C 10; A has 4 outside, B has 3, C has 0
    L = np.array([[0, 10, 0], [0, 0, 10], [0, 0, 0.0]])
    e = np.array([4.0, 3.0, 0.0])
    return L, e


def test_en_chain_known_answer():
    L, e = chain_example()
    r = en.fictitious_default(L, e)
    assert np.allclose(r.p, [4, 7, 0])
    assert list(r.default_wave) == [1, 2, 0]  # A fundamental, B contagious
    assert np.allclose(en.picard(L, e).p, r.p)
    assert np.allclose(en.linear_program(L, e).p, r.p, atol=1e-8)


def test_rogers_veraart_known_answer_and_reduction():
    L, e = chain_example()
    r = en.fictitious_default(L, e, alpha=0.5, beta=0.5)
    assert np.allclose(r.p, [2.0, 2.5, 0.0])
    assert np.allclose(en.picard(L, e, alpha=0.5, beta=0.5).p, r.p)
    r1 = en.fictitious_default(L, e, alpha=1.0, beta=1.0)
    assert np.allclose(r1.p, en.fictitious_default(L, e).p)


def test_en_cycle_clears_with_outside_asset():
    L = np.array([[0, 10, 0], [0, 0, 10], [10, 0, 0.0]])
    e = np.array([5.0, 0, 0])
    r = en.fictitious_default(L, e)
    assert np.allclose(r.p, 10) and not r.defaulted.any()
    assert r.equity.sum() == pytest.approx(e.sum())


@pytest.mark.parametrize("seed", range(12))
def test_en_three_solvers_agree_on_random_networks(seed):
    rng = np.random.default_rng(seed)
    n = 15
    L = (rng.random((n, n)) < 0.3) * rng.uniform(1, 10, (n, n))
    np.fill_diagonal(L, 0)
    e = rng.uniform(0, 6, n)
    a = en.fictitious_default(L, e)
    b = en.picard(L, e)
    c = en.linear_program(L, e)
    assert np.allclose(a.p, b.p, atol=1e-8)
    assert np.allclose(a.p, c.p, atol=1e-6)
    # fixed-point property and EN's conservation identity (no deadweight losses)
    Pi = np.where(a.pbar[:, None] > 0, L / np.maximum(a.pbar[:, None], 1e-300), 0)
    assert np.allclose(a.p, np.minimum(a.pbar, e + Pi.T @ a.p), atol=1e-9)
    assert a.equity.sum() == pytest.approx(e.sum())
    # monotone in external assets
    a2 = en.fictitious_default(L, e + 1.0)
    assert np.all(a2.p >= a.p - 1e-9)


def test_rv_default_costs_never_help():
    rng = np.random.default_rng(3)
    n = 12
    L = (rng.random((n, n)) < 0.35) * rng.uniform(1, 10, (n, n))
    np.fill_diagonal(L, 0)
    e = rng.uniform(0, 4, n)
    base = en.fictitious_default(L, e)
    costly = en.fictitious_default(L, e, alpha=0.7, beta=0.7)
    assert np.all(costly.p <= base.p + 1e-9)
    assert costly.defaulted.sum() >= base.defaulted.sum()


# ----------------------------------------------------------------------------- threshold / GK
def test_threshold_cascade_chain():
    A = np.zeros((4, 4))
    A[1, 0] = 5; A[2, 1] = 5; A[3, 2] = 1  # i exposed to i-1
    K = np.array([10, 4, 4, 4.0])
    init = np.array([True, False, False, False])
    r = th.threshold_cascade(A, K, init, lgd=1.0)
    assert list(r.default_round) == [0, 1, 2, -1]
    D, rounds = th.threshold_cascade_batch(A, K, init[None, :])
    assert np.array_equal(D[0], r.defaulted) and rounds[0] == 2


def test_default_impact_counts_others():
    A = np.zeros((3, 3))
    A[1, 0] = 5; A[2, 0] = 5
    imp = th.default_impact(A, np.array([1, 1, 1.0]))
    assert list(imp) == [2, 0, 0]


# ----------------------------------------------------------------------------- DebtRank
def test_debtrank_chain_known_value():
    Lam = np.zeros((3, 3))
    Lam[1, 0] = 0.5
    Lam[2, 1] = 0.5
    r = dr.debtrank(Lam, np.array([1.0, 0, 0]))
    assert np.allclose(r.h, [1.0, 0.5, 0.25])
    assert r.debtrank == pytest.approx(0.25)


def test_linear_debtrank_converges_to_closed_form(rng):
    n = 10
    Lam = rng.random((n, n)) * (rng.random((n, n)) < 0.4)
    np.fill_diagonal(Lam, 0)
    Lam *= 0.6 / np.max(np.abs(np.linalg.eigvals(Lam)))
    h0 = rng.uniform(0, 0.1, n)
    r = dr.debtrank(Lam, h0, variant="linear", max_steps=5000)
    assert np.allclose(r.h, dr.linear_debtrank_closed_form(Lam, h0), atol=1e-10)


def test_original_debtrank_prevents_reverberation():
    Lam = np.array([[0, 0.8], [0.8, 0.0]])
    orig = dr.debtrank(Lam, np.array([0.5, 0]))
    diff = dr.debtrank(Lam, np.array([0.5, 0]), variant="differential")
    # original: 0 hits 1 (0.8 * 0.5 = 0.4), 1 hits 0 once (0.8 * 0.4), then both are inactive
    assert np.allclose(orig.h, [0.82, 0.4])
    assert orig.steps == 2
    # differential: every increment echoes around the cycle; node 0 saturates at 1 and node 1 ends at
    # 0.8 x (total increase of node 0) = 0.8
    assert np.allclose(diff.h, [1.0, 0.8])
    assert diff.h[0] > orig.h[0]
    with pytest.raises(ValueError):
        dr.linear_debtrank_closed_form(np.array([[0, 1.5], [1.0, 0]]), np.array([0.1, 0]))


# ----------------------------------------------------------------------------- fire sales
def test_glt_single_bank_closed_form():
    res = fs.glt(np.array([100.0]), np.array([10.0]), np.array([[1.0]]), np.array([-0.01]), np.array([1e-4]))
    # sells b a |R| = 9 * 100 * 0.01 = 9; impact 9e-4; spillover 0.09 = 0.9% of equity
    assert res.sales[0] == pytest.approx(9.0)
    assert res.aggregate_vulnerability == pytest.approx(0.009)
    assert res.systemicness.sum() == pytest.approx(res.aggregate_vulnerability)


def test_glt_systemicness_sums_to_av(rng):
    N, K = 8, 4
    a = rng.uniform(50, 200, N)
    e = a * rng.uniform(0.05, 0.12, N)
    M = rng.random((N, K))
    M /= M.sum(1, keepdims=True)
    F = -rng.uniform(0, 0.05, K)
    ell = rng.uniform(1e-5, 1e-4, K)
    res = fs.glt(a, e, M, F, ell)
    assert res.systemicness.sum() == pytest.approx(res.aggregate_vulnerability)
    assert np.allclose(res.indirect_vulnerability * e, res.spillover_loss)


def test_leverage_targeting_cascade_monotone_in_illiquidity():
    H = np.array([[60.0, 40.0], [30.0, 70.0], [50.0, 50.0]])
    e = np.array([8.0, 6.0, 9.0])
    shock = np.array([-0.04, 0.0])
    lo = fs.leverage_targeting_cascade(H, e, shock, np.array([1e-4, 1e-4]))
    hi = fs.leverage_targeting_cascade(H, e, shock, np.array([5e-3, 5e-3]))
    assert hi.prices[0] <= lo.prices[0] and hi.equity.sum() <= lo.equity.sum()
    none = fs.leverage_targeting_cascade(H, e, np.zeros(2), np.array([5e-3, 5e-3]))
    assert np.allclose(none.equity, e) and not none.defaulted.any()


# ----------------------------------------------------------------------------- cross-holdings
def test_dependency_matrix_columns_sum_to_one(rng):
    C = rng.uniform(0, 0.2, (6, 6))
    np.fill_diagonal(C, 0)
    A = egj.dependency_matrix(C)
    assert np.allclose(A.sum(0), 1.0)


def test_egj_failure_costs_create_contagion():
    C = np.array([[0, 0.4], [0.4, 0.0]])
    q0 = np.array([10.0, 10.0])
    q1 = np.array([6.0, 10.0])
    no_cost = egj.egj_cascade(C, q0, q1, theta=0.8, beta=0.0)
    cost = egj.egj_cascade(C, q0, q1, theta=0.8, beta=4.0)
    assert no_cost.failed.tolist() == [True, False]
    assert cost.failed.tolist() == [True, True]
    assert list(cost.failure_round) == [1, 2]


# ----------------------------------------------------------------------------- production
def test_leontief_textbook_example():
    A = np.array([[0.2, 0.3], [0.4, 0.1]])
    Linv = pr.leontief_inverse(A)
    assert np.allclose(Linv, [[1.5, 0.5], [2 / 3, 4 / 3]])
    ps = pr.neumann_partial_sums(A, kmax=200)
    assert np.allclose(ps[-1], Linv)
    with pytest.raises(ValueError):
        pr.leontief_inverse(np.array([[0.6, 0.6], [0.6, 0.6]]))


def test_downstream_exposure_split():
    Z = np.array([[0, 30.0, 10], [0, 0, 40], [0, 0, 0]])
    x = np.array([100.0, 100, 100])
    out = pr.downstream_exposure(Z, x, 0)
    assert out["direct"][2] == pytest.approx(0.10)
    assert out["total"][2] == pytest.approx(0.10 + 0.30 * 0.40)
    assert out["indirect"][2] == pytest.approx(0.12)


@pytest.mark.parametrize("tech", ["linear", "leontief"])
def test_supply_chain_propagates_downstream(tech):
    S = np.zeros((3, 3))
    S[1, 0] = 1.0; S[2, 1] = 1.0  # 0 supplies 1 supplies 2
    D = np.zeros((3, 3))
    own = np.array([0.6, 1.0, 1.0])
    r = pr.supply_cascade(S, D, own, technology=tech)
    assert np.allclose(r.capacity, [0.6, 0.6, 0.6])
    buffered = pr.supply_cascade(S, D, own, technology=tech, inventory_weeks=13.0, disruption_weeks=13.0)
    assert np.allclose(buffered.capacity, [0.6, 1.0, 1.0])


def test_demand_propagates_upstream():
    D = np.zeros((2, 2))
    D[0, 1] = 0.5  # half of supplier 0's revenue comes from customer 1
    r = pr.supply_cascade(np.zeros((2, 2)), D, np.array([1.0, 0.2]))
    assert r.activity[1] == pytest.approx(0.2)
    assert r.demand[0] == pytest.approx(1 - 0.5 * 0.8)


# ----------------------------------------------------------------------------- infectious defaults
def test_infectious_without_contagion_is_independent():
    lam0 = np.array([0.1, 0.2, 0.05, 0.3])
    res = inf.exact(lam0, np.zeros((4, 4)), T=1.0)
    assert np.allclose(res.marginal, 1 - np.exp(-lam0))
    mf = inf.mean_field(lam0, np.zeros((4, 4)), T=1.0)
    assert np.allclose(res.count_pmf, mf.count_pmf, atol=1e-8)


def test_infectious_exact_vs_gillespie():
    rng = np.random.default_rng(1)
    n = 5
    lam0 = rng.uniform(0.02, 0.1, n)
    beta = rng.uniform(0, 0.8, (n, n)) * (rng.random((n, n)) < 0.6)
    ex = inf.exact(lam0, beta, T=2.0)
    mc = inf.gillespie(lam0, beta, T=2.0, n_paths=60_000, seed=2)
    se = np.sqrt(ex.count_pmf * (1 - ex.count_pmf) / mc.n_paths)
    assert np.all(np.abs(mc.count_pmf - ex.count_pmf) < 5 * se + 1e-3)
    assert ex.count_pmf.sum() == pytest.approx(1.0)
    # mean field treats defaults as independent: its count distribution is visibly biased
    mf = inf.mean_field(lam0, beta, T=2.0)
    assert np.abs(mf.count_pmf - ex.count_pmf).max() > 5 * se.max()
