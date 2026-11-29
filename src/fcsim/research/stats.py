"""Statistics used by the studies, written out so that every number can be traced (tests compare each
function with statsmodels, scikit-learn or SciPy).

* OLS with HC3 heteroskedasticity-robust errors: Var(b) = (X'X)^-1 X' diag(e_i^2 / (1 - h_ii)^2) X (X'X)^-1,
  where h_ii is the leverage of observation i (MacKinnon & White 1985). HC3 inflates the residuals of
  high-leverage points, which keeps tests honest when a few large banks dominate.
* OLS with errors clustered by group: Var(b) = (X'X)^-1 (sum_g X_g' e_g e_g' X_g) (X'X)^-1 * G/(G-1)*(n-1)/(n-k).
* Logistic regression by Newton-Raphson (IRLS): b <- b + (X' W X)^-1 X'(y - p), W = diag(p(1-p)).
* AUC as the Mann-Whitney probability Pr(score of a positive > score of a negative), ties count one half.
* Holm's step-down correction for a family of p-values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as st


@dataclass
class OLSResult:
    coef: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p_two: np.ndarray
    r2: float
    n: int
    names: list[str]

    def as_dict(self) -> dict:
        return {nm: {"coef": float(c), "se": float(s), "t": float(t), "p_two_sided": float(p)}
                for nm, c, s, t, p in zip(self.names, self.coef, self.se, self.t, self.p_two)} | \
               {"_r2": self.r2, "_n": self.n}


def ols(y: np.ndarray, X: np.ndarray, names: list[str] | None = None, *, cov: str = "HC3",
        groups: np.ndarray | None = None, add_const: bool = True) -> OLSResult:
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(y)), X])
        names = ["const"] + (names or [f"x{i}" for i in range(X.shape[1] - 1)])
    names = names or [f"x{i}" for i in range(X.shape[1])]
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    if cov == "HC3":
        h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
        w = (e / (1 - h)) ** 2
        V = XtX_inv @ (X.T * w) @ X @ XtX_inv
    elif cov == "cluster":
        if groups is None:
            raise ValueError("cluster covariance needs groups")
        meat = np.zeros((k, k))
        G = 0
        for g in np.unique(groups):
            idx = groups == g
            s = X[idx].T @ e[idx]
            meat += np.outer(s, s)
            G += 1
        V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    elif cov == "classic":
        V = XtX_inv * (e @ e) / (n - k)
    else:
        raise ValueError(cov)
    se = np.sqrt(np.diag(V))
    t = b / se
    df = (len(np.unique(groups)) - 1) if cov == "cluster" else n - k
    p = 2 * st.t.sf(np.abs(t), df)
    r2 = 1 - (e @ e) / np.sum((y - y.mean()) ** 2)
    return OLSResult(b, se, t, p, float(r2), n, names)


def zscore(X: np.ndarray, mean: np.ndarray | None = None, sd: np.ndarray | None = None):
    X = np.asarray(X, float)
    m = X.mean(0) if mean is None else mean
    s = X.std(0, ddof=0) if sd is None else sd
    s = np.where(s > 0, s, 1.0)
    return (X - m) / s, m, s


def logit(y: np.ndarray, X: np.ndarray, *, add_const: bool = True, max_iter: int = 100, tol: float = 1e-10,
          ridge: float = 0.0) -> np.ndarray:
    """Maximum-likelihood logistic regression by Newton-Raphson (optional tiny ridge for separation)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if add_const:
        X = np.column_stack([np.ones(len(y)), X])
    b = np.zeros(X.shape[1])
    R = ridge * np.eye(X.shape[1])
    if add_const:
        R[0, 0] = 0.0
    for _ in range(max_iter):
        eta = np.clip(X @ b, -35, 35)
        p = 1 / (1 + np.exp(-eta))
        grad = X.T @ (y - p) - R @ b
        H = (X.T * (p * (1 - p))) @ X + R
        step = np.linalg.solve(H, grad)
        b = b + step
        if np.abs(step).max() < tol:
            break
    return b


def logit_predict(b: np.ndarray, X: np.ndarray, add_const: bool = True) -> np.ndarray:
    X = np.asarray(X, float)
    if add_const:
        X = np.column_stack([np.ones(len(X)), X])
    return 1 / (1 + np.exp(-np.clip(X @ b, -35, 35)))


def auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, bool)
    s = np.asarray(score, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = st.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_permutation_p(y: np.ndarray, score: np.ndarray, n_perm: int = 10_000, seed: int = 0) -> float:
    """One-sided p-value of AUC > 0.5 by shuffling labels."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, bool)
    a0 = auc(y, score)
    cnt = 0
    for _ in range(n_perm):
        if auc(rng.permutation(y), score) >= a0:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    out, running = {}, 0.0
    for j, k in enumerate(keys):
        adj = min(1.0, (m - j) * pvals[k])
        running = max(running, adj)
        out[k] = running
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(st.spearmanr(x, y).statistic)


def bootstrap_spearman_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, n_boot: int = 2000,
                            seed: int = 0) -> dict[str, float]:
    """Spearman(a, y) - Spearman(b, y) with a percentile bootstrap interval (resampling observations)."""
    rng = np.random.default_rng(seed)
    a, b, y = map(lambda v: np.asarray(v, float), (a, b, y))
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = spearman(a[idx], y[idx]) - spearman(b[idx], y[idx])
    est = spearman(a, y) - spearman(b, y)
    return {"diff": est, "lo": float(np.quantile(diffs, 0.025)), "hi": float(np.quantile(diffs, 0.975)),
            "p_one_sided_le0": float((diffs <= 0).mean())}


def bootstrap_auc_diff(y: np.ndarray, s_new: np.ndarray, s_base: np.ndarray, n_boot: int = 2000,
                       seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y, bool)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].all() or not y[idx].any():
            continue
        diffs.append(auc(y[idx], s_new[idx]) - auc(y[idx], s_base[idx]))
    diffs = np.array(diffs)
    return {"auc_new": auc(y, s_new), "auc_base": auc(y, s_base), "diff": auc(y, s_new) - auc(y, s_base),
            "lo": float(np.quantile(diffs, 0.025)), "hi": float(np.quantile(diffs, 0.975)),
            "p_one_sided_le0": float((diffs <= 0).mean()), "n_boot": int(len(diffs))}
