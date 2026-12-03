"""Markov chains, absorbing chains and continuous-time generators (derivations: docs/math/03-markov.md).

Discrete time: a row-stochastic matrix P with P[i, j] = Pr(X_{t+1} = j | X_t = i).
Absorbing chain: reorder states so that P = [[Q, R], [0, I]] (transient first). Then
    N = (I - Q)^-1                expected visits to transient j starting from transient i
    t = N 1                       expected steps before absorption
    Var[T] = (2N - I) t - t*t     variance of the absorption time
    B = N R                       probability of ending in each absorbing state
Continuous time: generator G (rows sum to zero, off-diagonals >= 0), P(t) = exp(G t).

Used for rating migration (default = absorbing state), for the exact solution of small infectious-default
networks (fcsim.models.infectious) and for loss-absorption chains.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, factorial

import numpy as np


def validate_stochastic(P: np.ndarray, tol: float = 1e-9) -> None:
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P must be square")
    if (P < -tol).any():
        raise ValueError("P has negative entries")
    if not np.allclose(P.sum(1), 1.0, atol=tol):
        raise ValueError("rows of P must sum to 1")


def matrix_power(P: np.ndarray, n: int) -> np.ndarray:
    """P^n by binary exponentiation: O(log n) multiplications instead of n."""
    if n < 0:
        raise ValueError("n must be >= 0")
    result = np.eye(P.shape[0])
    base = np.asarray(P, float).copy()
    while n:
        if n & 1:
            result = result @ base
        base = base @ base
        n >>= 1
    return result


def stationary_distribution(P: np.ndarray, method: str = "solve") -> np.ndarray:
    """pi with pi P = pi and sum(pi) = 1 (unique for an irreducible chain).

    solve: (P^T - I) pi = 0 has rank n-1; replace one equation by the normalisation sum(pi) = 1.
    eig:   left eigenvector of eigenvalue 1, i.e. right eigenvector of P^T.
    power: pi_{k+1} = pi_k P (converges for irreducible aperiodic chains at rate |lambda_2|).
    """
    P = np.asarray(P, float)
    validate_stochastic(P)
    n = P.shape[0]
    if method == "solve":
        A = P.T - np.eye(n)
        A[-1, :] = 1.0
        b = np.zeros(n)
        b[-1] = 1.0
        return np.linalg.solve(A, b)
    if method == "eig":
        w, v = np.linalg.eig(P.T)
        k = int(np.argmin(np.abs(w - 1.0)))
        pi = np.real(v[:, k])
        return pi / pi.sum()
    if method == "power":
        pi = np.full(n, 1.0 / n)
        for _ in range(100_000):
            nxt = pi @ P
            if np.abs(nxt - pi).sum() < 1e-14:
                return nxt
            pi = nxt
        raise RuntimeError("power iteration did not converge")
    raise ValueError(method)


def communicating_classes(P: np.ndarray) -> list[dict]:
    """Classes = strongly connected components of the support graph; a class is closed (recurrent for a
    finite chain) if no probability leaves it."""
    from .graph.algorithms import strongly_connected_components
    P = np.asarray(P, float)
    out = []
    for comp in strongly_connected_components(P):
        mask = np.zeros(P.shape[0], dtype=bool)
        mask[comp] = True
        leaving = P[np.ix_(mask, ~mask)].sum()
        out.append({"states": comp, "closed": bool(leaving <= 1e-12)})
    return out


@dataclass
class AbsorbingChain:
    """Canonical form of an absorbing chain and its fundamental-matrix quantities."""
    transient: np.ndarray   # original indices of transient states
    absorbing: np.ndarray   # original indices of absorbing states
    Q: np.ndarray
    R: np.ndarray
    N: np.ndarray           # fundamental matrix (I - Q)^-1
    B: np.ndarray           # absorption probabilities N R
    t: np.ndarray           # expected number of steps before absorption
    t_var: np.ndarray       # variance of the number of steps


def absorbing_chain(P: np.ndarray, absorbing: list[int] | None = None) -> AbsorbingChain:
    """Fundamental-matrix analysis. Absorbing states default to those with P[i, i] == 1.

    Derivation sketch: starting in transient i, the expected number of visits to transient j is
    sum_k (Q^k)_ij = ((I - Q)^-1)_ij because Q^k -> 0 (every transient state eventually leaks into an
    absorbing one). Absorption in a: sum over the last transient state j visited = (N R)_ia.
    We never form the inverse explicitly for B and t; we solve linear systems (better conditioned).
    """
    P = np.asarray(P, float)
    validate_stochastic(P)
    n = P.shape[0]
    if absorbing is None:
        absorbing = [i for i in range(n) if abs(P[i, i] - 1.0) < 1e-12]
    absorbing = np.array(sorted(absorbing), dtype=int)
    if len(absorbing) == 0:
        raise ValueError("chain has no absorbing state")
    transient = np.array([i for i in range(n) if i not in set(absorbing)], dtype=int)
    Q = P[np.ix_(transient, transient)]
    R = P[np.ix_(transient, absorbing)]
    I = np.eye(len(transient))
    N = np.linalg.solve(I - Q, I)
    B = np.linalg.solve(I - Q, R)
    t = np.linalg.solve(I - Q, np.ones(len(transient)))
    t_var = (2 * N - I) @ t - t * t
    return AbsorbingChain(transient, absorbing, Q, R, N, B, t, t_var)


# ----------------------------------------------------------------------------- matrix exponential and log
def _pade_coefficients(q: int) -> np.ndarray:
    return np.array([factorial(2 * q - k) * factorial(q) / (factorial(2 * q) * factorial(k) * factorial(q - k))
                     for k in range(q + 1)])


def expm(A: np.ndarray, q: int = 8, theta: float = 0.5) -> np.ndarray:
    """exp(A) by scaling and squaring with a diagonal [q/q] Pade approximant.

    exp(A) = (exp(A / 2^s))^(2^s). Choose s so that ||A / 2^s||_1 <= theta, where the Pade approximant
    r(X) = D(X)^-1 N(X) with N(X) = sum_k c_k X^k, D(X) = sum_k c_k (-X)^k is accurate to roughly
    machine precision, then square s times. Eigen-decomposition is avoided on purpose: generators of
    rating chains are non-normal, and V diag(e^lambda) V^-1 loses accuracy when V is ill-conditioned.
    """
    A = np.asarray(A, float)
    n = A.shape[0]
    norm = np.abs(A).sum(0).max() if n else 0.0
    s = max(0, int(np.ceil(np.log2(norm / theta)))) if norm > theta else 0
    X = A / (2.0 ** s)
    c = _pade_coefficients(q)
    Xk = np.eye(n)
    Nm = c[0] * Xk
    Dm = c[0] * Xk
    sign = 1.0
    for k in range(1, q + 1):
        Xk = Xk @ X
        sign = -sign
        Nm = Nm + c[k] * Xk
        Dm = Dm + sign * c[k] * Xk
    E = np.linalg.solve(Dm, Nm)
    for _ in range(s):
        E = E @ E
    return E


def logm_series(P: np.ndarray, terms: int = 200, tol: float = 1e-15) -> np.ndarray:
    """log(P) via the Mercator series log(I + X) = X - X^2/2 + X^3/3 - ..., X = P - I.

    Converges when the spectral radius of X is below 1, which holds for rating matrices (large diagonal).
    """
    P = np.asarray(P, float)
    X = P - np.eye(P.shape[0])
    if np.max(np.abs(np.linalg.eigvals(X))) >= 1:
        raise ValueError("series log diverges: spectral radius of P - I >= 1")
    out = np.zeros_like(X)
    term = np.eye(P.shape[0])
    for k in range(1, terms + 1):
        term = term @ X
        add = ((-1) ** (k + 1)) * term / k
        out += add
        if np.abs(add).max() < tol:
            break
    return out


def sqrtm_denman_beavers(A: np.ndarray, tol: float = 1e-14, max_iter: int = 100) -> np.ndarray:
    """Principal square root by the Denman-Beavers iteration.

    Y_0 = A, Z_0 = I;  Y_{k+1} = (Y_k + Z_k^-1) / 2,  Z_{k+1} = (Z_k + Y_k^-1) / 2.
    Y_k -> A^{1/2} and Z_k -> A^{-1/2} quadratically when A has no eigenvalues on the closed negative real
    axis (true for transition matrices with a dominant diagonal).
    """
    Y = np.asarray(A, float).copy()
    Z = np.eye(Y.shape[0])
    for _ in range(max_iter):
        Yi, Zi = np.linalg.inv(Y), np.linalg.inv(Z)
        Y_new, Z = 0.5 * (Y + Zi), 0.5 * (Z + Yi)
        if np.abs(Y_new - Y).max() < tol:
            return Y_new
        Y = Y_new
    # With an eigenvalue on the negative real axis there is no real principal square root and the iteration
    # wanders; returning its last iterate would give machine-dependent noise, so fail loudly instead.
    raise ValueError("Denman-Beavers did not converge: the matrix has no real principal square root "
                     "(eigenvalue on the closed negative real axis?)")


def reflect_negative_eigenvalues(A: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, int]:
    """A' = V diag(lambda') V^-1 with every eigenvalue on the negative real axis replaced by its absolute value.

    For a matrix with real eigenvectors, log A' = Re(log A): the principal logarithm of a negative eigenvalue is
    ln|lambda| + i*pi, and dropping the imaginary part leaves ln|lambda|. This is the usual first step when a
    multi-year rating matrix is not embeddable (a negative eigenvalue means no real generator reproduces it).
    Returns (A', number of eigenvalues reflected); A is returned unchanged when there is nothing to reflect.
    """
    A = np.asarray(A, float)
    w, V = np.linalg.eig(A)
    neg = (np.abs(w.imag) <= tol) & (w.real <= 0)
    if not neg.any():
        return A, 0
    w2 = w.astype(complex)
    w2[neg] = np.abs(w.real[neg])
    A2 = V @ np.diag(w2) @ np.linalg.inv(V)
    if np.abs(A2.imag).max() > 1e-9:
        raise ValueError("complex eigenvectors for a negative eigenvalue: Re(log A) is not log of a real matrix")
    return A2.real, int(neg.sum())


def logm_iss(A: np.ndarray, target: float = 0.25) -> np.ndarray:
    """Matrix logarithm by inverse scaling and squaring: log A = 2^s log(A^{1/2^s}).

    Repeated square roots pull every eigenvalue towards 1 until ||A^{1/2^s} - I|| < target, where the
    Mercator series converges quickly. Needed for multi-year matrices (e.g. a 10-year cohort), whose
    diagonal is far from 1 so the plain series diverges.
    """
    X = np.asarray(A, float).copy()
    s = 0
    I = np.eye(X.shape[0])
    while np.abs(X - I).sum(1).max() > target and s < 60:
        X = sqrtm_denman_beavers(X)
        s += 1
    return (2.0 ** s) * logm_series(X)


def annualise_transition(P_h: np.ndarray, years: float) -> np.ndarray:
    """One-year matrix implied by an h-year matrix: exp(G) with G = IRW-regularised Re(log P_h) / h.

    Negative real eigenvalues (non-embeddable cohort matrices) are reflected first, so the logarithm is the real
    part of the principal logarithm; then negative off-diagonal rates are zeroed (Israel, Rosenthal & Wei)."""
    A, _ = reflect_negative_eigenvalues(P_h)
    G = logm_iss(A) / years
    n = G.shape[0]
    for i in range(n):
        off = [j for j in range(n) if j != i]
        row = G[i, off]
        row[row < 0] = 0.0
        G[i, off] = row
        G[i, i] = -row.sum()
    return expm(G)


def generator_from_transition(P: np.ndarray, method: str = "irw") -> np.ndarray:
    """Continuous-time generator G with exp(G) close to an observed one-period matrix P.

    The embedding problem: log(P) need not be a valid generator (negative off-diagonals appear when
    multi-notch moves are observed but intermediate steps are rare). Israel, Rosenthal & Wei (2001):
    set negative off-diagonal entries to zero and restore zero row sums through the diagonal ("irw").
    """
    L = logm_series(P)
    if method == "raw":
        return L
    G = L.copy()
    n = G.shape[0]
    for i in range(n):
        off = [j for j in range(n) if j != i]
        row = G[i, off]
        row[row < 0] = 0.0
        G[i, off] = row
        G[i, i] = -row.sum()
    return G


def validate_generator(G: np.ndarray, tol: float = 1e-10) -> None:
    G = np.asarray(G, float)
    off = G - np.diag(np.diag(G))
    if (off < -tol).any():
        raise ValueError("generator has negative off-diagonal entries")
    if not np.allclose(G.sum(1), 0.0, atol=tol):
        raise ValueError("generator rows must sum to 0")


def cumulative_default_probabilities(P: np.ndarray, default_state: int, horizons: list[int]) -> np.ndarray:
    """Pr(in default by horizon h | start in i) = (P^h)[i, default] when default is absorbing."""
    return np.array([matrix_power(P, h)[:, default_state] for h in horizons]).T


def binomial_weights(M: int, p: float) -> np.ndarray:
    """Binomial(M, p) pmf computed in log space (stable for M in the hundreds of thousands)."""
    from scipy.special import gammaln
    m = np.arange(M + 1)
    if p <= 0:
        w = np.zeros(M + 1)
        w[0] = 1
        return w
    if p >= 1:
        w = np.zeros(M + 1)
        w[-1] = 1
        return w
    logw = gammaln(M + 1) - gammaln(m + 1) - gammaln(M - m + 1) + m * np.log(p) + (M - m) * np.log1p(-p)
    w = np.exp(logw - logw.max())
    return w / w.sum()


__all__ = ["validate_stochastic", "matrix_power", "stationary_distribution", "communicating_classes",
           "AbsorbingChain", "absorbing_chain", "expm", "logm_series", "sqrtm_denman_beavers", "logm_iss",
           "reflect_negative_eigenvalues",
           "annualise_transition", "generator_from_transition", "validate_generator",
           "cumulative_default_probabilities", "binomial_weights", "comb"]
