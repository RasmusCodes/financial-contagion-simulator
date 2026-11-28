import numpy as np
import pytest
import scipy.linalg as sla

from fcsim import markov as mk


def test_two_state_stationary_known_answer():
    p, q = 0.3, 0.1
    P = np.array([[1 - p, p], [q, 1 - q]])
    expected = np.array([q / (p + q), p / (p + q)])
    for m in ("solve", "eig", "power"):
        assert np.allclose(mk.stationary_distribution(P, m), expected)


def test_stationary_methods_agree_random_chain(rng):
    P = rng.random((8, 8)) + 0.05
    P /= P.sum(1, keepdims=True)
    a = mk.stationary_distribution(P, "solve")
    assert np.allclose(a, mk.stationary_distribution(P, "eig"))
    assert np.allclose(a, mk.stationary_distribution(P, "power"))
    assert np.allclose(a @ P, a)


def gamblers_ruin(N: int, p: float) -> np.ndarray:
    P = np.zeros((N + 1, N + 1))
    P[0, 0] = P[N, N] = 1.0
    for i in range(1, N):
        P[i, i + 1] = p
        P[i, i - 1] = 1 - p
    return P


@pytest.mark.parametrize("p", [0.5, 0.45, 0.6])
def test_gamblers_ruin_absorption_and_duration(p):
    N = 10
    ch = mk.absorbing_chain(gamblers_ruin(N, p))
    i = np.arange(1, N)
    q = 1 - p
    if p == 0.5:
        win = i / N
        dur = i * (N - i)
    else:
        r = q / p
        win = (1 - r ** i) / (1 - r ** N)
        dur = i / (q - p) - (N / (q - p)) * (1 - r ** i) / (1 - r ** N)
    assert list(ch.absorbing) == [0, N]
    assert np.allclose(ch.B[:, 1], win)
    assert np.allclose(ch.t, dur)
    assert np.allclose(ch.N.sum(1), ch.t)
    assert np.allclose(ch.B.sum(1), 1.0)


def test_absorption_time_variance_by_simulation():
    P = gamblers_ruin(6, 0.5)
    ch = mk.absorbing_chain(P)
    rng = np.random.default_rng(0)
    start = 3
    steps = []
    for _ in range(20_000):
        s, k = start, 0
        while 0 < s < 6:
            s += 1 if rng.random() < 0.5 else -1
            k += 1
        steps.append(k)
    steps = np.array(steps)
    j = list(ch.transient).index(start)
    assert steps.mean() == pytest.approx(ch.t[j], rel=0.02)
    assert steps.var() == pytest.approx(ch.t_var[j], rel=0.05)


def test_expm_matches_scipy(rng):
    for scale in (0.1, 1.0, 10.0, 200.0):
        G = rng.random((6, 6)) * scale
        np.fill_diagonal(G, 0)
        np.fill_diagonal(G, -G.sum(1))
        assert np.allclose(mk.expm(G), sla.expm(G), rtol=1e-10, atol=1e-12)
    A = rng.standard_normal((5, 5))
    assert np.allclose(mk.expm(A), sla.expm(A), rtol=1e-10, atol=1e-12)


def test_matrix_power_and_log(rng):
    P = rng.random((5, 5)) + np.eye(5) * 8
    P /= P.sum(1, keepdims=True)
    assert np.allclose(mk.matrix_power(P, 37), np.linalg.matrix_power(P, 37))
    L = mk.logm_series(P)
    assert np.allclose(L, np.real(sla.logm(P)), atol=1e-10)
    G = mk.generator_from_transition(P)
    mk.validate_generator(G)
    assert np.allclose(mk.expm(G), P, atol=0.02)  # IRW only approximately embeds P


def test_generator_roundtrip_exact_for_embeddable_matrix(rng):
    G = rng.random((4, 4)) * 0.2
    np.fill_diagonal(G, 0)
    np.fill_diagonal(G, -G.sum(1))
    P = mk.expm(G)
    G2 = mk.generator_from_transition(P)
    assert np.allclose(G2, G, atol=1e-10)


def test_cumulative_default_probabilities_monotone():
    P = np.array([[0.9, 0.08, 0.02], [0.1, 0.8, 0.1], [0, 0, 1.0]])
    c = mk.cumulative_default_probabilities(P, 2, [1, 2, 5, 10])
    assert np.all(np.diff(c, axis=1) >= -1e-15)
    assert c[0, 0] == pytest.approx(0.02)


def test_communicating_classes():
    P = gamblers_ruin(4, 0.5)
    classes = mk.communicating_classes(P)
    closed = sorted(c["states"] for c in classes if c["closed"])
    assert closed == [[0], [4]]
