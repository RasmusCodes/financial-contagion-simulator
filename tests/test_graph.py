import networkx as nx
import numpy as np
import pytest

from conftest import random_digraph, to_nx
from fcsim.graph import algorithms as ga
from fcsim.graph import centrality as gc
from fcsim.graph.network import Edge, Network, Node


@pytest.mark.parametrize("seed", range(5))
def test_scc_matches_networkx(seed):
    W = random_digraph(40, 0.05, seed)
    ours = sorted(sorted(c) for c in ga.strongly_connected_components(W))
    ref = sorted(sorted(c) for c in nx.strongly_connected_components(to_nx(W)))
    assert ours == ref


def test_scc_deep_chain_no_recursion_limit():
    n = 5000
    W = np.zeros((n, n))
    W[np.arange(n - 1), np.arange(1, n)] = 1
    W[n - 1, 0] = 1  # one giant cycle
    comps = ga.strongly_connected_components(W)
    assert len(comps) == 1 and len(comps[0]) == n


@pytest.mark.parametrize("seed", range(3))
def test_weak_components_and_basic_stats(seed):
    W = random_digraph(50, 0.03, seed)
    G = to_nx(W)
    ours = sorted(sorted(c) for c in ga.weakly_connected_components(W))
    ref = sorted(sorted(c) for c in nx.weakly_connected_components(G))
    assert ours == ref
    assert ga.density(W) == pytest.approx(nx.density(G))
    assert ga.reciprocity(W) == pytest.approx(nx.reciprocity(G))


def test_bowtie_parts_partition_nodes():
    W = random_digraph(60, 0.04, 7)
    bt = ga.bowtie(W)
    allnodes = sorted(bt["core"] + bt["in"] + bt["out"] + bt["other"])
    assert allnodes == list(range(60))
    G = to_nx(W)
    core = bt["core"][0]
    for v in bt["in"]:
        assert nx.has_path(G, v, core) and not nx.has_path(G, core, v)
    for v in bt["out"]:
        assert nx.has_path(G, core, v) and not nx.has_path(G, v, core)


def test_clustering_and_assortativity_match_networkx():
    W = random_digraph(60, 0.08, 3, weighted=False)
    U = ((W + W.T) > 0).astype(float)
    G = to_nx(U, directed=False)
    c = ga.clustering(W)
    ref = nx.clustering(G)
    assert np.allclose(c, [ref[i] for i in range(60)])
    assert ga.degree_assortativity(W) == pytest.approx(nx.degree_assortativity_coefficient(G), abs=1e-10)


def test_dijkstra_matches_networkx():
    W = random_digraph(50, 0.08, 11)
    cost = np.where(W > 0, W, np.inf)
    dist, _ = ga.dijkstra(cost, 0)
    ref = nx.single_source_dijkstra_path_length(to_nx(W), 0, weight="weight")
    for v in range(50):
        if v in ref:
            assert dist[v] == pytest.approx(ref[v])
        else:
            assert np.isinf(dist[v])


def test_strongest_path_is_max_product_on_small_graph():
    rng = np.random.default_rng(1)
    n = 7
    Lam = (rng.random((n, n)) < 0.5) * rng.uniform(0.05, 1.0, (n, n))
    np.fill_diagonal(Lam, 0)
    G = to_nx(Lam)
    best = 0.0
    for p in nx.all_simple_paths(G, 0, n - 1):
        best = max(best, float(np.prod([Lam[a, b] for a, b in zip(p, p[1:])])))
    _, s = ga.strongest_path(Lam, 0, n - 1)
    assert s == pytest.approx(best)


def test_exposure_paths_sum_to_neumann_series_on_dag():
    # On a DAG every walk is a simple path, so sum of path products = ((I - Lam)^-1 - I)[s, t]
    rng = np.random.default_rng(5)
    n = 8
    Lam = np.triu(rng.uniform(0.0, 0.4, (n, n)) * (rng.random((n, n)) < 0.6), 1)
    paths = ga.exposure_paths(Lam, 0, n - 1, max_len=n, min_strength=0.0, top=10_000)
    total = np.linalg.solve(np.eye(n) - Lam, np.eye(n)) - np.eye(n)
    assert sum(p.strength for p in paths) == pytest.approx(total[0, n - 1])
    wd = ga.walk_decomposition(Lam, max_len=n)
    assert np.allclose(wd["series_partial_sums"][-1], wd["total"])


@pytest.mark.parametrize("seed", range(3))
def test_centralities_match_networkx(seed):
    W = random_digraph(30, 0.15, seed, strongly=True)
    G = to_nx(W)
    n = 30
    ev = gc.eigenvector_centrality(W)
    ref = nx.eigenvector_centrality_numpy(G, weight="weight")
    assert np.allclose(ev, [ref[i] for i in range(n)], atol=1e-8)
    rho = gc.spectral_radius(W)
    alpha = 0.5 / rho
    kz = gc.katz_centrality(W, alpha)
    ref = nx.katz_centrality_numpy(G, alpha=alpha, beta=1.0, weight="weight")
    assert np.allclose(kz, [ref[i] for i in range(n)], atol=1e-10)
    pr = gc.pagerank(W)
    ref = nx.pagerank(G, alpha=0.85, weight="weight", tol=1e-13, max_iter=10_000)
    assert np.allclose(pr, [ref[i] for i in range(n)], atol=1e-9)
    h, a = gc.hits(W)
    rh, ra = nx.hits(G, max_iter=10_000, tol=1e-12)
    assert np.allclose(a, [ra[i] for i in range(n)], atol=1e-7)
    assert np.allclose(h, [rh[i] for i in range(n)], atol=1e-7)


@pytest.mark.parametrize("seed", range(3))
def test_betweenness_and_closeness_match_networkx(seed):
    W = random_digraph(25, 0.12, seed)
    G = to_nx(W)
    b = gc.betweenness((W > 0).astype(float))
    ref = nx.betweenness_centrality(G, normalized=True)
    assert np.allclose(b, [ref[i] for i in range(25)], atol=1e-12)
    bw = gc.betweenness(W, weighted=True)
    ref = nx.betweenness_centrality(G, normalized=True, weight="weight")
    assert np.allclose(bw, [ref[i] for i in range(25)], atol=1e-12)
    c = gc.closeness(W)
    ref = nx.closeness_centrality(G)
    assert np.allclose(c, [ref[i] for i in range(25)], atol=1e-12)
    cw = gc.closeness(W, weighted=True)
    ref = nx.closeness_centrality(G, distance="weight")
    assert np.allclose(cw, [ref[i] for i in range(25)], atol=1e-12)


def test_known_answers_star_and_cycle():
    n = 6
    S = np.zeros((n, n))
    S[0, 1:] = 1
    S[1:, 0] = 1  # star, both directions
    b = gc.betweenness(S)
    assert b[0] == pytest.approx(1.0) and np.allclose(b[1:], 0)
    C = np.roll(np.eye(n), 1, axis=1)  # directed cycle: every node equally central
    ev = gc.eigenvector_centrality(C)
    assert np.allclose(ev, 1 / np.sqrt(n))


def test_katz_rejects_divergent_alpha():
    W = random_digraph(10, 0.3, 0, strongly=True)
    with pytest.raises(ValueError):
        gc.katz_centrality(W, alpha=1.1 / gc.spectral_radius(W))


def test_network_matrix_roles_and_roundtrip(tmp_path):
    net = Network("t", "t", [Node("a", "A", "bank", attrs={"equity": 10}), Node("b", "B", "company"),
                             Node("g", "Gov", "government")],
                  [Edge("a", "b", "loan", amount=5, verification="filed_quantified"),
                   Edge("b", "a", "deposit", amount=2), Edge("g", "b", "government_support", amount=1)])
    W = net.matrix(["loan"])
    assert W[0, 1] == 5 and W.sum() == 5
    assert "lender" in net.roles()["a"] and "borrower" in net.roles()["b"]
    p = tmp_path / "n.json"
    net.save(p)
    back = Network.load(p)
    assert back.summary() == net.summary()
    assert np.array_equal(back.matrix(), net.matrix())
    with pytest.raises(ValueError):
        Edge("a", "b", "friendship")
