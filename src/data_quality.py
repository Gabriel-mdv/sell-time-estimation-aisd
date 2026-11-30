"""Phase 3d helpers: formal missingness, outlier and collinearity diagnostics.

Only numpy, scipy and scikit-learn are used, so the same code runs in the notebook
and in CI. Every function is a pure statistic: callers decide which partition to
fit on (always the training block in this project).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Missingness
# --------------------------------------------------------------------------- #
def cramers_v(x, y, bias_corrected: bool = True) -> dict:
    """Cramér's V between two categorical variables, with the chi-square test.

    The bias-corrected version (Bergsma 2013) avoids inflated V for many-level
    variables with modest sample sizes.
    """
    table = pd.crosstab(pd.Series(x).astype(str).to_numpy(), pd.Series(y).astype(str).to_numpy())
    if min(table.shape) < 2:
        return {"v": 0.0, "chi2": 0.0, "dof": 0, "p": 1.0, "n": int(table.to_numpy().sum())}
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = chi2 / n
    if bias_corrected:
        phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
        r = r - (r - 1) ** 2 / (n - 1)
        k = k - (k - 1) ** 2 / (n - 1)
    denom = min(k - 1, r - 1)
    v = float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0
    return {"v": v, "chi2": float(chi2), "dof": int(dof), "p": float(p), "n": int(n)}


def _em_mvn(X: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood mean and covariance of a multivariate normal with gaps (EM)."""
    n, p = X.shape
    observed = ~np.isnan(X)
    mu = np.nanmean(X, axis=0)
    sigma = np.diag(np.nanvar(X, axis=0) + 1e-9)
    patterns, inverse = np.unique(observed, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for _ in range(max_iter):
        sum_x = np.zeros(p)
        sum_xx = np.zeros((p, p))
        for j, pattern in enumerate(patterns):
            rows = X[inverse == j]
            o, m = pattern, ~pattern
            filled = rows.copy()
            correction = np.zeros((p, p))
            if m.any():
                if o.any():
                    s_oo_inv = np.linalg.pinv(sigma[np.ix_(o, o)])
                    beta = sigma[np.ix_(m, o)] @ s_oo_inv
                    filled[:, m] = mu[m] + (rows[:, o] - mu[o]) @ beta.T
                    correction[np.ix_(m, m)] = sigma[np.ix_(m, m)] - beta @ sigma[np.ix_(o, m)]
                else:
                    filled[:, m] = mu[m]
                    correction[np.ix_(m, m)] = sigma[np.ix_(m, m)]
            sum_x += filled.sum(axis=0)
            sum_xx += filled.T @ filled + len(rows) * correction
        new_mu = sum_x / n
        new_sigma = sum_xx / n - np.outer(new_mu, new_mu)
        converged = np.max(np.abs(new_mu - mu)) < tol and np.max(np.abs(new_sigma - sigma)) < tol
        mu, sigma = new_mu, new_sigma
        if converged:
            break
    return mu, sigma


def little_mcar_test(frame: pd.DataFrame) -> dict:
    """Little's (1988) chi-square test of Missing Completely At Random.

    H0: the mean of every observed variable is the same in every missing-data
    pattern. Columns are standardised first for numerical stability (the
    statistic is scale invariant). Rows with every value missing are dropped.
    """
    X = frame.astype(float).to_numpy()
    X = X[~np.isnan(X).all(axis=1)]
    X = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)
    n, p = X.shape
    mu, sigma = _em_mvn(X)
    observed = ~np.isnan(X)
    patterns, inverse = np.unique(observed, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    d2, dof = 0.0, 0
    for j, o in enumerate(patterns):
        rows = X[inverse == j][:, o]
        diff = rows.mean(axis=0) - mu[o]
        d2 += len(rows) * diff @ np.linalg.pinv(sigma[np.ix_(o, o)]) @ diff
        dof += int(o.sum())
    dof -= p
    return {"chi2": float(d2), "dof": int(dof), "p": float(stats.chi2.sf(d2, dof)) if dof > 0 else 1.0,
            "n_patterns": int(len(patterns)), "n": int(n)}


# --------------------------------------------------------------------------- #
# Outliers
# --------------------------------------------------------------------------- #
def generalized_esd(values, max_outliers: int, alpha: float = 0.05) -> np.ndarray:
    """Rosner's generalized extreme Studentized deviate test.

    Returns the positional indices of the values declared outliers (assumes the
    bulk of the data is approximately normal, so pass log prices).
    """
    x = np.asarray(values, float)
    idx = np.arange(len(x))
    removed, n_out = [], 0
    for i in range(1, max_outliers + 1):
        if len(x) < 3:
            break
        dev = np.abs(x - x.mean())
        k = int(np.argmax(dev))
        r = dev[k] / x.std(ddof=1)
        n = len(x) + i - 1          # size of the original sample
        df = n - i - 1
        t = stats.t.ppf(1 - alpha / (2 * (n - i + 1)), df)
        lam = (n - i) * t / np.sqrt((df + t ** 2) * (n - i + 1))
        removed.append(idx[k])
        if r > lam:
            n_out = i
        x, idx = np.delete(x, k), np.delete(idx, k)
    return np.asarray(removed[:n_out], int)


def robust_z(values, center: float | None = None, scale: float | None = None) -> np.ndarray:
    """(x - median) / (1.4826 * MAD); pass a training center/scale to apply them to new data."""
    x = np.asarray(values, float)
    c = np.nanmedian(x) if center is None else center
    s = 1.4826 * np.nanmedian(np.abs(x - c)) if scale is None else scale
    return (x - c) / (s if s > 0 else np.nan)


# --------------------------------------------------------------------------- #
# Collinearity
# --------------------------------------------------------------------------- #
def vif_table(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of every column (1 / (1 - R^2) on all others)."""
    A = X.astype(float).to_numpy()
    A = (A - A.mean(axis=0)) / np.where(A.std(axis=0) > 0, A.std(axis=0), 1)
    out = {}
    for j, col in enumerate(X.columns):
        others = np.delete(A, j, axis=1)
        design = np.column_stack([np.ones(len(A)), others])
        coef, *_ = np.linalg.lstsq(design, A[:, j], rcond=None)
        resid = A[:, j] - design @ coef
        r2 = 1 - resid.var() / A[:, j].var() if A[:, j].var() > 0 else 0.0
        out[col] = np.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2)
    return pd.Series(out).sort_values(ascending=False)


def prune_by_vif(X: pd.DataFrame, threshold: float = 10.0, keep: tuple[str, ...] = ()) -> tuple[list[str], list[tuple[str, float]]]:
    """Drop the highest-VIF column (never one in ``keep``) until all VIF <= threshold."""
    cols = list(X.columns)
    dropped = []
    while True:
        v = vif_table(X[cols])
        candidates = v.drop([c for c in keep if c in v.index])
        if candidates.empty or candidates.iloc[0] <= threshold:
            return cols, dropped
        dropped.append((candidates.index[0], float(candidates.iloc[0])))
        cols.remove(candidates.index[0])


def high_correlation_pairs(X: pd.DataFrame, threshold: float = 0.85) -> pd.DataFrame:
    """Feature pairs whose |Pearson| or |Spearman| correlation reaches the threshold."""
    pear, spear = X.corr(method="pearson"), X.corr(method="spearman")
    rows = []
    cols = list(X.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if max(abs(pear.loc[a, b]), abs(spear.loc[a, b])) >= threshold:
                rows.append({"feature_a": a, "feature_b": b, "pearson": pear.loc[a, b], "spearman": spear.loc[a, b]})
    out = pd.DataFrame(rows, columns=["feature_a", "feature_b", "pearson", "spearman"])
    return out.reindex(out[["pearson", "spearman"]].abs().max(axis=1).sort_values(ascending=False).index).reset_index(drop=True)
