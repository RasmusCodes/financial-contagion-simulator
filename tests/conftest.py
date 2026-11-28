import numpy as np
import pytest


def random_digraph(n: int, p: float, seed: int, weighted: bool = True, strongly: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = (rng.random((n, n)) < p).astype(float)
    np.fill_diagonal(W, 0)
    if strongly:  # add a Hamiltonian cycle so the graph is strongly connected
        perm = rng.permutation(n)
        for a, b in zip(perm, np.roll(perm, -1)):
            W[a, b] = 1.0
    if weighted:
        W = W * rng.uniform(0.5, 3.0, (n, n))
    return W


def to_nx(W: np.ndarray, directed: bool = True, weight_name: str = "weight"):
    import networkx as nx
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(W.shape[0]))
    for i, j in zip(*np.nonzero(W)):
        if i != j:
            G.add_edge(int(i), int(j), **{weight_name: float(W[i, j])})
    return G


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
