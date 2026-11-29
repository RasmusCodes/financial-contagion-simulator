"""Study D (pre-registered): how wrong are reconstructed interbank networks? Ground truth = BIS CBS bilateral
claims among reporting banking systems, every quarter from 2005Q1."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from ..data import bis
from ..models.debtrank import debtrank_centrality, leverage_matrix
from ..models.threshold import threshold_cascade_batch
from ..reconstruct import fitness_ensemble, max_entropy, min_density, reconstruction_scores


def _metrics(X: np.ndarray, K: np.ndarray, v: np.ndarray) -> dict[str, np.ndarray]:
    n = len(K)
    D, _ = threshold_cascade_batch(X, K, np.eye(n, dtype=bool), lgd=1.0)
    D = D & ~np.eye(n, dtype=bool)
    dr = debtrank_centrality(leverage_matrix(X, K), value=v)
    return {"defaults_per_trigger": D.sum(1).astype(float), "debtrank": dr}


def quarter(period: str, kappa: float = 0.5, n_fe: int = 100, real_capital: bool = False,
            n_links_lag: int | None = None, seed: int = 0) -> dict | None:
    b = bis.bilateral(period)
    X = b["X"]
    nodes = b["nodes"]
    a, l = X.sum(1), X.sum(0)
    keep = (a > 0) & (l > 0)
    if real_capital:
        keep &= np.isfinite(b["capital"]) & (b["capital"] > 0)
    if keep.sum() < 5:
        return None
    X = X[np.ix_(keep, keep)]
    nodes = [c for c, k in zip(nodes, keep) if k]
    a, l = X.sum(1), X.sum(0)
    K = b["capital"][keep] if real_capital else kappa * a
    v = K / K.sum()
    true = _metrics(X, K, v)
    ME = max_entropy(a, l, max_iter=5000, tol=1e-10)
    MD = min_density(a, l)
    links = int((X > 0).sum())
    ens = fitness_ensemble(a, l, links, n_samples=n_fe, seed=seed)
    res = {"period": period, "n": len(nodes), "links": links, "nodes": nodes,
           "true": true, "ME": _metrics(ME, K, v), "MD": _metrics(MD, K, v)}
    fe = [_metrics(Xs, K, v) for Xs in ens]
    res["FE"] = {k: np.mean([f[k] for f in fe], axis=0) for k in true}
    if n_links_lag:
        ens2 = fitness_ensemble(a, l, n_links_lag, n_samples=n_fe, seed=seed + 1)
        fe2 = [_metrics(Xs, K, v) for Xs in ens2]
        res["FE_lag"] = {k: np.mean([f[k] for f in fe2], axis=0) for k in true}
    res["scores"] = {"ME": reconstruction_scores(X, ME), "MD": reconstruction_scores(X, MD),
                     "FE_one_draw": reconstruction_scores(X, ens[0])}
    return res


def _block_bootstrap_mean(values: np.ndarray, years: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    uy = np.unique(years)
    groups = {y: values[years == y] for y in uy}
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uy, len(uy), replace=True)
        means.append(np.concatenate([groups[y] for y in pick]).mean())
    means = np.array(means)
    return {"mean": float(values.mean()), "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975)), "p_le0": float((means <= 0).mean()),
            "p_ge0": float((means >= 0).mean())}


def _sign_test(diff: np.ndarray, alternative: str) -> dict:
    d = diff[diff != 0]
    k = int((d < 0).sum()) if alternative == "less" else int((d > 0).sum())
    p = float(st.binomtest(k, len(d), 0.5, alternative="greater").pvalue) if len(d) else float("nan")
    return {"n_nonzero": int(len(d)), "k": k, "p": p}


def run(real_capital: bool = False) -> dict:
    ps = bis.periods()
    rows, per_q = [], []
    link_hist: dict[str, int] = {}
    for p in ps:
        y, q = int(p[:4]), int(p[-1])
        lag_key = f"{y - 1}-Q{q}"
        r = quarter(p, n_links_lag=link_hist.get(lag_key), real_capital=real_capital)
        if r is None:
            continue
        link_hist[p] = r["links"]
        t = r["true"]
        row = {"period": p, "year": y, "n": r["n"], "links": r["links"],
               "density": r["links"] / (r["n"] * (r["n"] - 1)),
               "true_mean_defaults": t["defaults_per_trigger"].mean()}
        for m in ("ME", "MD", "FE") + (("FE_lag",) if "FE_lag" in r else ()):
            row[f"{m}_mean_defaults"] = r[m]["defaults_per_trigger"].mean()
            row[f"{m}_debtrank_mae"] = float(np.abs(r[m]["debtrank"] - t["debtrank"]).mean())
            row[f"{m}_debtrank_spearman"] = float(st.spearmanr(r[m]["debtrank"], t["debtrank"]).statistic)
            top_t = set(np.argsort(-t["debtrank"])[:5])
            top_m = set(np.argsort(-r[m]["debtrank"])[:5])
            row[f"{m}_top5_overlap"] = len(top_t & top_m) / 5
        for m, s in r["scores"].items():
            row[f"{m}_link_precision"] = s["precision"]
            row[f"{m}_link_recall"] = s["recall"]
            row[f"{m}_cosine"] = s["cosine"]
        rows.append(row)
        per_q.append(r)
    df = pd.DataFrame(rows)
    years = df["year"].to_numpy()
    d_me = (df["ME_mean_defaults"] - df["true_mean_defaults"]).to_numpy()
    d_md = (df["MD_mean_defaults"] - df["true_mean_defaults"]).to_numpy()
    d_fe = (df["FE_debtrank_mae"] - df["ME_debtrank_mae"]).to_numpy()
    out = {
        "n_quarters": int(len(df)), "first": df["period"].iloc[0], "last": df["period"].iloc[-1],
        "D1_ME_underestimates": {"sign_test": _sign_test(d_me, "less"),
                                 "block_bootstrap": _block_bootstrap_mean(d_me, years)},
        "D2_MD_overestimates": {"sign_test": _sign_test(d_md, "greater"),
                                "block_bootstrap": _block_bootstrap_mean(d_md, years, seed=1)},
        "D3_FE_beats_ME": {"block_bootstrap": _block_bootstrap_mean(d_fe, years, seed=2),
                           "share_quarters_FE_better": float((d_fe < 0).mean())},
        "D4_ME_ranking": {"share_spearman_ge_0.8": float((df["ME_debtrank_spearman"] >= 0.8).mean()),
                          "median_spearman": float(df["ME_debtrank_spearman"].median()),
                          "mean_top5_overlap": float(df["ME_top5_overlap"].mean())},
    }
    out["D1_ME_underestimates"]["supported"] = bool(out["D1_ME_underestimates"]["sign_test"]["p"] < 0.05
                                                    and out["D1_ME_underestimates"]["block_bootstrap"]["hi"] < 0)
    out["D2_MD_overestimates"]["supported"] = bool(out["D2_MD_overestimates"]["sign_test"]["p"] < 0.05
                                                   and out["D2_MD_overestimates"]["block_bootstrap"]["lo"] > 0)
    out["D3_FE_beats_ME"]["supported"] = bool(out["D3_FE_beats_ME"]["block_bootstrap"]["hi"] < 0)
    out["D4_ME_ranking"]["supported"] = bool(out["D4_ME_ranking"]["share_spearman_ge_0.8"] >= 0.8)
    return {"summary": out, "table": df, "last_quarter": per_q[-1] if per_q else None}
