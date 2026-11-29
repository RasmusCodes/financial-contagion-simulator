import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from fcsim.research import stats


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3))
    y = 0.5 + X @ np.array([1.0, -0.5, 0.0]) + rng.standard_normal(n) * (1 + np.abs(X[:, 0]))
    return X, y


def test_ols_hc3_matches_statsmodels():
    X, y = make_data()
    ours = stats.ols(y, X)
    ref = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
    assert np.allclose(ours.coef, ref.params)
    assert np.allclose(ours.se, ref.bse)
    assert ours.r2 == pytest.approx(ref.rsquared)


def test_ols_cluster_matches_statsmodels():
    X, y = make_data(seed=1)
    g = np.repeat(np.arange(40), 10)
    ours = stats.ols(y, X, cov="cluster", groups=g)
    ref = sm.OLS(y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert np.allclose(ours.se, ref.bse)


def test_logit_matches_unpenalised_sklearn():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((800, 3))
    p = 1 / (1 + np.exp(-(-1 + X @ np.array([1.5, -1.0, 0.3]))))
    y = rng.random(800) < p
    b = stats.logit(y, X)
    ref = LogisticRegression(C=np.inf, tol=1e-10, max_iter=10_000).fit(X, y)
    assert np.allclose(b[1:], ref.coef_[0], atol=1e-5)
    assert b[0] == pytest.approx(ref.intercept_[0], abs=1e-5)


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(3)
    y = rng.random(300) < 0.2
    s = np.round(rng.random(300) + y * 0.3, 1)
    assert stats.auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_holm_known_values():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # monotone: never below the previous adjusted value


def test_spearman_and_bootstrap():
    rng = np.random.default_rng(4)
    y = rng.standard_normal(300)
    a = y + rng.standard_normal(300) * 0.5
    b = rng.standard_normal(300)
    assert stats.spearman(a, y) == pytest.approx(st.spearmanr(a, y).statistic)
    d = stats.bootstrap_spearman_diff(a, b, y, n_boot=300)
    assert d["lo"] > 0 and d["p_one_sided_le0"] < 0.01
