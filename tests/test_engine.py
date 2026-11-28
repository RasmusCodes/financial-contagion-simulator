import numpy as np
import pytest

from fcsim.graph.network import Edge, Network, Node
from fcsim.models import production as pr
from fcsim.models import threshold as th
from fcsim.rng import Xoshiro128
from fcsim.simulate import (EngineInputs, EngineParams, MCConfig, Shock, ShockState, apply_intervention, apply_shocks,
                            inputs_from_network, paired_difference, run_engine, run_monte_carlo, systemic_importance,
                            wilson_interval)


def bare_inputs(n: int, K: int = 0) -> EngineInputs:
    z = np.zeros((n, n))
    return EngineInputs(ids=[f"n{i}" for i in range(n)], names=[f"n{i}" for i in range(n)], kind=["bank"] * n,
                        equity=np.ones(n), total_assets=np.ones(n) * 10, liquid=np.zeros(n), revenue=np.zeros(n),
                        margin=np.zeros(n), runnable=np.zeros(n), no_default=np.zeros(n, bool),
                        default_capacity=np.zeros(n), inventory_weeks=np.zeros(n), A=z.copy(), F=z.copy(),
                        S=z.copy(), C=z.copy(), Dm=z.copy(), H=z.copy(), holdings=np.zeros((n, K)),
                        depth=np.full(K, np.inf))


@pytest.mark.parametrize("seed", range(8))
def test_credit_only_engine_equals_threshold_cascade(seed):
    rng = np.random.default_rng(seed)
    n = 30
    A = (rng.random((n, n)) < 0.12) * rng.uniform(0.5, 2.0, (n, n))
    np.fill_diagonal(A, 0)
    K = rng.uniform(0.5, 3.0, n)
    init = np.zeros(n, bool)
    init[rng.integers(n)] = True
    inp = bare_inputs(n)
    inp.A, inp.equity = A, K
    sh = ShockState.empty(n)
    sh.initial_default = init
    res = run_engine(inp, sh, EngineParams(lgd=1.0, channels=("credit",)))
    ref = th.threshold_cascade(A, K, init, lgd=1.0)
    assert np.array_equal(res.defaulted, ref.defaulted)
    assert np.array_equal(res.default_round, ref.default_round)


def test_production_only_engine_equals_supply_cascade():
    rng = np.random.default_rng(4)
    n = 12
    S = (rng.random((n, n)) < 0.2) * rng.uniform(0.1, 0.5, (n, n))
    np.fill_diagonal(S, 0)
    S = S / np.maximum(S.sum(1, keepdims=True), 1)
    D = (rng.random((n, n)) < 0.2) * rng.uniform(0.1, 0.4, (n, n))
    np.fill_diagonal(D, 0)
    D = D / np.maximum(D.sum(1, keepdims=True), 1)
    own = np.ones(n)
    own[0] = 0.3
    inp = bare_inputs(n)
    inp.kind = ["company"] * n
    inp.equity = np.full(n, 1e12)  # nobody defaults: isolate the production channels
    inp.revenue = np.full(n, 100.0)
    inp.margin = np.full(n, 0.3)
    inp.S, inp.C, inp.Dm = S, np.ones((n, n)), D
    inp.default_capacity = np.ones(n)
    sh = ShockState.empty(n)
    sh.capacity_cut = 1 - own
    res = run_engine(inp, sh, EngineParams(channels=("supply", "demand"), max_rounds=500, tol=1e-13))
    ref = pr.supply_cascade(S, D, own, criticality=1.0, tol=1e-13)
    assert np.allclose(res.capacity, ref.capacity, atol=1e-9)
    assert np.allclose(res.activity, ref.activity, atol=1e-9)
    # operating losses = revenue x margin x horizon x lost activity
    assert np.allclose(res.loss_by_channel["operating"], 100 * 0.3 * 0.25 * (1 - ref.activity), atol=1e-6)


def test_fire_sale_and_liquidity_default():
    inp = bare_inputs(2, K=1)
    inp.equity = np.array([5.0, 5.0])
    inp.holdings = np.array([[50.0], [50.0]])
    inp.depth = np.array([200.0])
    inp.runnable = np.array([40.0, 0.0])
    sh = ShockState.empty(2, 1)
    sh.liquidity_outflow = np.array([40.0, 0.0])
    res = run_engine(inp, sh, EngineParams())
    # node 0 sells 40 of 50 (pre-impact prices), price falls 40/200 = 20%
    assert res.fire_sold[0] == pytest.approx(40.0)
    assert res.prices[0] == pytest.approx(0.8)
    assert res.loss_by_channel["fire_sale"][1] == pytest.approx(10.0)  # 50 * 20% wipes node 1's equity
    assert res.defaulted.tolist() == [False, True] or res.defaulted[1]
    sh2 = ShockState.empty(2, 1)
    sh2.liquidity_outflow = np.array([80.0, 0.0])  # more than the holdings: illiquid default
    res2 = run_engine(inp, sh2, EngineParams())
    assert res2.defaulted[0] and res2.cause[0] == "liquidity"


def toy_network() -> Network:
    nodes = [
        Node("bank", "Bank", "bank", attrs={"equity": 10, "total_assets": 120, "liquid_assets": 5,
                                             "runnable_funding": 30, "rate_sensitivity": 0.03}),
        Node("fab", "Fab", "company", sector="semiconductors",
             attrs={"equity": 50, "total_assets": 100, "revenue": 80, "short_term_debt": 10, "liquid_assets": 4}),
        Node("oem", "OEM", "company", attrs={"equity": 20, "total_assets": 60, "revenue": 100,
                                              "commodity_exposure": {"oil": -0.2}}),
        Node("gov", "Gov", "government"),
    ]
    edges = [
        Edge("bank", "oem", "loan", amount=15, verification="hypothetical"),
        Edge("fab", "oem", "supply", amount=40, share_of_target=0.5, share_of_source=0.5,
             verification="hypothetical", attrs={"criticality": 1.0}),
        Edge("gov", "fab", "government_support", amount=5),
    ]
    return Network("toy", "toy", nodes, edges)


def test_network_to_inputs_mapping():
    net = toy_network()
    inp = inputs_from_network(net)
    i = {k: n for n, k in enumerate(inp.ids)}
    assert inp.A[i["bank"], i["oem"]] == 15
    assert inp.F[i["oem"], i["bank"]] == 15
    assert inp.S[i["oem"], i["fab"]] == 0.5 and inp.C[i["oem"], i["fab"]] == 1.0
    assert inp.Dm[i["fab"], i["oem"]] == 0.5
    assert inp.A[i["fab"], i["oem"]] == pytest.approx(40 * 45 / 365)  # trade receivables
    assert inp.no_default[i["gov"]] and np.isinf(inp.equity[i["gov"]])


def test_all_eight_shock_types_map_to_initial_conditions():
    net = toy_network()
    inp = inputs_from_network(net)
    i = {k: n for n, k in enumerate(inp.ids)}
    st = apply_shocks(net, inp, [Shock("bank_failure", ["bank"])], EngineParams())
    assert st.initial_default[i["bank"]]
    st = apply_shocks(net, inp, [Shock("corporate_bankruptcy", ["oem"])])
    assert st.initial_default[i["oem"]]
    st = apply_shocks(net, inp, [Shock("supplier_disruption", ["fab"], severity=0.4)])
    assert st.capacity_cut[i["fab"]] == pytest.approx(0.4)
    st = apply_shocks(net, inp, [Shock("liquidity_shock", ["bank"], severity=0.5)])
    assert st.liquidity_outflow[i["bank"]] == pytest.approx(15)
    st = apply_shocks(net, inp, [Shock("interest_rate_shock", bp=200)])
    assert st.equity_hit[i["bank"]] == pytest.approx(0.03 * 120 * 2)
    st = apply_shocks(net, inp, [Shock("commodity_shock", commodity="oil", severity=0.5)], EngineParams())
    assert st.equity_hit[i["oem"]] == pytest.approx(0.2 * 0.5 * 100 * 0.25)
    st = apply_shocks(net, inp, [Shock("semiconductor_shortage", severity=0.3)])
    assert st.capacity_cut[i["fab"]] == pytest.approx(0.3) and st.capacity_cut[i["oem"]] == 0
    st = apply_shocks(net, inp, [Shock("credit_market_freeze", severity=1.0)])
    assert st.liquidity_outflow[i["fab"]] == pytest.approx(10)
    with pytest.raises(ValueError):
        apply_shocks(net, inp, [Shock("meteor")])


def test_supplier_disruption_propagates_and_records_parents():
    net = toy_network()
    inp = inputs_from_network(net)
    i = {k: n for n, k in enumerate(inp.ids)}
    st = apply_shocks(net, inp, [Shock("supplier_disruption", ["fab"], severity=1.0)])
    res = run_engine(inp, st, EngineParams(horizon_years=1.0))
    assert res.capacity[i["oem"]] < 1.0
    assert res.loss_by_channel["operating"][i["oem"]] > 0
    if res.defaulted[i["oem"]]:
        assert any(p[0] == i["fab"] for p in res.parents[i["oem"]])


def gk_inputs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < 0.08).astype(float)
    np.fill_diagonal(A, 0)
    deg = np.maximum(A.sum(1), 1)
    A = A * (20.0 / deg)[:, None]
    inp = bare_inputs(n)
    inp.A = A
    inp.equity = np.full(n, 4.0)
    inp.total_assets = np.full(n, 100.0)
    return inp


def test_capital_injection_never_increases_defaults():
    inp = gk_inputs()
    prm = EngineParams(lgd=1.0, channels=("credit",))
    for k in range(10):
        sh = ShockState.empty(inp.n)
        sh.initial_default[k] = True
        base = run_engine(inp, sh, prm).defaulted.sum()
        more = run_engine(apply_intervention(inp, "capital_uniform", amount=0.5), sh, prm).defaulted.sum()
        assert more <= base


def test_systemic_importance_and_compression():
    inp = gk_inputs(20, 3)
    si = systemic_importance(inp, EngineParams(lgd=1.0, channels=("credit",)))
    assert si["impact_defaults"].shape == (20,) and np.all(si["impact_defaults"] >= 0)
    comp = apply_intervention(inp, "compression")
    assert np.all(comp.A >= 0) and comp.A.sum() <= inp.A.sum()


def test_monte_carlo_crn_and_wilson():
    lo, hi = wilson_interval(0, 100)
    assert lo == 0 and 0 < hi < 0.05
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    inp = gk_inputs(30, 1)
    inp.equity = np.full(30, 4.0)
    prm = EngineParams(lgd=1.0, channels=("credit",))
    cfg = MCConfig(n_paths=300, seed=7, pd_default=0.02)
    a = run_monte_carlo(inp, prm, cfg)
    b = run_monte_carlo(apply_intervention(inp, "capital_uniform", amount=1.0), prm, cfg)
    assert np.array_equal(a.fundamental_defaults, b.fundamental_defaults)  # same draws (CRN)
    assert b.contagion_defaults.sum() <= a.contagion_defaults.sum()
    d = paired_difference(a, b)
    assert d["mean"] <= 1e-12
    s = a.summary()
    assert 0 <= s["p_any_contagion"]["p"] <= 1 and s["n_paths"] == 300


def test_xoshiro_reference_stream():
    r = Xoshiro128(42)
    first = [r.next_u32() for _ in range(4)]
    r2 = Xoshiro128(42)
    assert first == [r2.next_u32() for _ in range(4)]
    assert all(0 <= x < 2 ** 32 for x in first)
    r3 = Xoshiro128(1)
    z = np.array([r3.normal() for _ in range(20000)])
    assert abs(z.mean()) < 0.03 and abs(z.std() - 1) < 0.03
