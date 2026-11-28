import networkx as nx
import numpy as np
import pytest

from fcsim import percolation as pc


def test_er_giant_component_matches_generating_function():
    for z in (0.5, 1.5, 2.0, 4.0):
        assert pc.giant_component_gf(pc.poisson_pk(z), 1.0) == pytest.approx(pc.er_giant_component(z), abs=1e-8)
    assert pc.er_giant_component(2.0) == pytest.approx(0.7968121300200202, abs=1e-10)


def test_molloy_reed_threshold_poisson():
    for z in (2.0, 5.0):
        assert pc.molloy_reed_threshold(pc.poisson_pk(z)) == pytest.approx(1 / z, rel=1e-6)


def test_newman_ziff_bond_matches_theory():
    rng = np.random.default_rng(0)
    n, z0 = 4000, 8.0
    edges = pc.erdos_renyi_edges(n, z0, rng)
    curve = pc.newman_ziff(n, edges, mode="bond", runs=10, p_grid=np.array([0.0625, 0.25, 0.5]), seed=1)
    for phi, S in zip(curve.p, curve.giant):
        expected = pc.er_giant_component(phi * z0)
        if phi * z0 > 1.2:
            assert S == pytest.approx(expected, abs=0.02)
        else:
            assert S < 0.1


def test_newman_ziff_site_matches_theory():
    rng = np.random.default_rng(3)
    n, z0 = 3000, 6.0
    edges = pc.erdos_renyi_edges(n, z0, rng)
    curve = pc.newman_ziff(n, edges, mode="site", runs=10, p_grid=np.array([0.5]), seed=2)
    expected = pc.giant_component_gf(pc.poisson_pk(z0), 0.5, mode="site")
    assert curve.giant[0] == pytest.approx(expected, abs=0.02)


def test_newman_ziff_largest_cluster_agrees_with_networkx_at_full_occupation():
    rng = np.random.default_rng(4)
    n = 500
    edges = pc.erdos_renyi_edges(n, 1.5, rng)
    curve = pc.newman_ziff(n, edges, mode="bond", runs=1, seed=0)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges.tolist())
    assert curve.giant_canonical[-1] == pytest.approx(max(len(c) for c in nx.connected_components(G)) / n)


def test_gai_kapadia_window():
    assert pc.gk_analytic(0.8)["p_global_cascade"] == 0.0
    mid = pc.gk_analytic(4.0)
    assert mid["branching"] > 1 and mid["p_global_cascade"] > 0.3
    assert pc.gk_analytic(15.0)["p_global_cascade"] == 0.0


@pytest.mark.slow
def test_gai_kapadia_simulation_close_to_analytic():
    sim = pc.gk_simulate(1000, 4.0, trials=300, seed=0)
    ana = pc.gk_analytic(4.0)
    assert sim["p_global_cascade"] == pytest.approx(ana["p_global_cascade"], abs=0.1)
    assert sim["extent_given_global"] > 0.5
