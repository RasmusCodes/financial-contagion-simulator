"""Correlated defaults and credit exposure matrices.

Factor copula: latent X_i = sqrt(rho_g) Z_g + sqrt(rho_s) Z_{s(i)} + sqrt(1 - rho_g - rho_s) eps_i, default if
X_i <= N^-1(PD_i). Each marginal default probability is exactly PD_i whatever the correlations; the factors only
change how defaults cluster. The Student-t version divides X by sqrt(W / nu), W ~ chi2(nu): a common
'panic' variable that creates tail dependence (joint extreme defaults) the Gaussian copula lacks.

Credit exposure matrix: EAD[i, j] (exposure at default of creditor i to obligor j), LGD and PD give
expected loss EL_i = sum_j PD_j LGD_ij EAD_ij; simulated loss distributions come from the copula draws.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, t as student_t


@dataclass
class FactorCopula:
    pd: np.ndarray
    rho_global: float = 0.15
    rho_sector: float = 0.10
    sector: np.ndarray | None = None      # integer sector label per node
    nu: float | None = None               # None = Gaussian, else Student-t degrees of freedom

    def latent(self, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        n = len(self.pd)
        sec = np.zeros(n, dtype=int) if self.sector is None else np.asarray(self.sector, int)
        n_sec = sec.max() + 1
        Zg = rng.standard_normal((n_paths, 1))
        Zs = rng.standard_normal((n_paths, n_sec))[:, sec]
        idio = 1.0 - self.rho_global - self.rho_sector
        if idio <= 0:
            raise ValueError("rho_global + rho_sector must be < 1")
        X = np.sqrt(self.rho_global) * Zg + np.sqrt(self.rho_sector) * Zs + np.sqrt(idio) * rng.standard_normal((n_paths, n))
        if self.nu is not None:
            W = rng.chisquare(self.nu, (n_paths, 1))
            X = X / np.sqrt(W / self.nu)
        return X

    def thresholds(self) -> np.ndarray:
        p = np.clip(np.asarray(self.pd, float), 1e-12, 1 - 1e-12)
        if self.nu is None:
            return norm.ppf(p)
        return student_t.ppf(p, self.nu)

    def sample_defaults(self, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        return self.latent(n_paths, rng) <= self.thresholds()[None, :]


def expected_loss(ead: np.ndarray, pd: np.ndarray, lgd: np.ndarray | float = 0.6) -> np.ndarray:
    """EL_i = sum_j PD_j * LGD_ij * EAD_ij for creditor i."""
    return (np.asarray(ead, float) * lgd) @ np.asarray(pd, float)


def loss_distribution(ead: np.ndarray, copula: FactorCopula, lgd: float = 0.6, n_paths: int = 50_000,
                      seed: int = 0) -> dict[str, np.ndarray]:
    """Direct (non-contagious) credit losses of every creditor under correlated obligor defaults."""
    rng = np.random.default_rng(seed)
    D = copula.sample_defaults(n_paths, rng).astype(float)
    L = D @ (np.asarray(ead, float) * lgd).T
    return {"losses": L, "defaults": D}


def hhi(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Herfindahl concentration of exposures (1/n for equal exposures, 1 for a single counterparty)."""
    x = np.asarray(x, float)
    s = x.sum(axis, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(s > 0, x / s, 0.0)
    return (w ** 2).sum(axis)
