"""Phase 3b helpers: confidence intervals, calibrated prediction intervals and decision thresholds.

All resampling is done over *forecast origin dates* (block bootstrap), because rows that share
an origin date share the same market shock and are not independent. Every interval is
calibrated on an earlier period than the one it is evaluated on.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .modeling import StorageAssumption, net_revenue_if_wait

# Student-t 97.5 % quantiles for small fold counts (df = n_folds - 1); avoids a scipy dependency.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


# --------------------------------------------------------------------------- #
# Confidence intervals
# --------------------------------------------------------------------------- #
def fold_ci(scores, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-interval over cross-validation folds. Returns (mean, low, high)."""
    if level != 0.95:
        raise ValueError("only 95 % fold intervals are tabulated")
    s = np.asarray(scores, dtype=float)
    m = float(s.mean())
    if len(s) < 2:
        return m, float("nan"), float("nan")
    half = _T975[len(s) - 1] * s.std(ddof=1) / math.sqrt(len(s))
    return m, m - half, m + half


def _date_blocks(dates, *values):
    """Per-date sums of each value array and per-date row counts."""
    codes, uniq = pd.factorize(pd.Series(dates), sort=True)
    n = np.bincount(codes)
    sums = [np.bincount(codes, weights=np.asarray(v, dtype=float)) for v in values]
    return n, sums


def block_bootstrap_mae(y, pred, dates, n_boot: int = 2000, seed: int = 42, level: float = 0.95) -> dict:
    """MAE with a bootstrap interval that resamples whole origin dates."""
    err = np.abs(np.asarray(y, float) - np.asarray(pred, float))
    n, (s,) = _date_blocks(dates, err)
    idx = np.random.default_rng(seed).integers(0, len(n), size=(n_boot, len(n)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    a = (1 - level) / 2
    return {"mae": float(err.mean()), "low": float(np.quantile(boot, a)), "high": float(np.quantile(boot, 1 - a)),
            "n_rows": int(len(err)), "n_dates": int(len(n))}


def paired_bootstrap_diff(y, pred_a, pred_b, dates, n_boot: int = 2000, seed: int = 42, level: float = 0.95) -> dict:
    """MAE(a) - MAE(b) with a paired date-block bootstrap interval and the share of resamples where a is worse."""
    y = np.asarray(y, float)
    ea, eb = np.abs(y - np.asarray(pred_a, float)), np.abs(y - np.asarray(pred_b, float))
    n, (sa, sb) = _date_blocks(dates, ea, eb)
    idx = np.random.default_rng(seed).integers(0, len(n), size=(n_boot, len(n)))
    boot = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    a = (1 - level) / 2
    return {"diff": float(ea.mean() - eb.mean()), "low": float(np.quantile(boot, a)),
            "high": float(np.quantile(boot, 1 - a)), "p_a_worse": float((boot > 0).mean())}


def bootstrap_mean_ci(values, dates, n_boot: int = 2000, seed: int = 42, level: float = 0.95) -> tuple[float, float, float]:
    """Mean of a per-row quantity (e.g. RWF/kg gain) with a date-block bootstrap interval."""
    v = np.asarray(values, float)
    n, (s,) = _date_blocks(dates, v)
    idx = np.random.default_rng(seed).integers(0, len(n), size=(n_boot, len(n)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    a = (1 - level) / 2
    return float(v.mean()), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


# --------------------------------------------------------------------------- #
# Calibrated prediction intervals (split conformal)
# --------------------------------------------------------------------------- #
def conformal_quantile(abs_residuals, coverage: float = 0.8) -> float:
    """Split-conformal radius: the ceil((n+1)·coverage)-th smallest absolute residual.

    If calibration and new cases are exchangeable, [forecast - q, forecast + q] contains
    the true value with probability at least ``coverage``.
    """
    r = np.sort(np.asarray(abs_residuals, float))
    n = len(r)
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * coverage)
    return float(r[k - 1]) if k <= n else float("inf")


def conformal_radii(calibration: pd.DataFrame, pred_col: str, coverage: float = 0.8,
                    groups=("product", "horizon"), min_n: int = 30) -> dict:
    """Radius per group; groups with fewer than ``min_n`` calibration rows fall back to the crop-level radius."""
    res = (calibration["target_price"] - calibration[pred_col]).abs()
    radii = {}
    crop_r = {c: conformal_quantile(r, coverage) for c, r in res.groupby(calibration["product"])}
    for key, r in res.groupby([calibration[g] for g in groups]):
        key = tuple(int(k) if isinstance(k, (np.integer,)) else k for k in key)
        radii[key] = conformal_quantile(r, coverage) if len(r) >= min_n else crop_r[key[0]]
    return radii


def relative_conformal_radii(calibration: pd.DataFrame, pred_col: str, coverage: float = 0.8,
                             groups=("product", "horizon"), min_n: int = 30) -> dict:
    """Split-conformal radius on the *log ratio* |log(actual / forecast)| per group.

    The interval is multiplicative, ``[forecast·e^-q, forecast·e^q]``, so a 10 % move counts the
    same at a 300 RWF/kg market as at a 1,200 RWF/kg one. Small groups fall back to the crop radius.
    """
    lr = np.abs(np.log(calibration["target_price"] / calibration[pred_col]))
    crop_r = {c: conformal_quantile(r, coverage) for c, r in lr.groupby(calibration["product"])}
    radii = {}
    for key, r in lr.groupby([calibration[g] for g in groups]):
        key = tuple(int(k) if isinstance(k, np.integer) else k for k in key)
        radii[key] = conformal_quantile(r, coverage) if len(r) >= min_n else crop_r[key[0]]
    return radii


def move_aware_radii(calibration: pd.DataFrame, pred_col: str, coverage: float = 0.8, move_col: str = "moved") -> dict:
    """Radius per (crop, horizon, moved): the larger of the crop-horizon radius and the per-group (Mondrian) radius.

    Widening only where a group needs it fixes under-coverage after a price move without ever producing a
    zero-width range for "no move" groups, where most outcomes are exactly unchanged.
    """
    base = relative_conformal_radii(calibration, pred_col, coverage)
    grp = relative_conformal_radii(calibration, pred_col, coverage, ("product", "horizon", move_col))
    return {(c, h, m): max(base[(c, h)], r) for (c, h, m), r in grp.items()}


def relative_interval_report(frame: pd.DataFrame, pred_col: str, radii: dict, groups=("product", "horizon")) -> pd.DataFrame:
    """Coverage and mean width (RWF/kg) of the multiplicative interval, per group and overall."""
    q = np.array([radii[tuple(int(v) if isinstance(v, np.integer) else v for v in key)]
                  for key in frame[list(groups)].itertuples(index=False, name=None)])
    f = frame[pred_col].to_numpy(float)
    hit = np.abs(np.log(frame["target_price"].to_numpy(float) / f)) <= q
    out = frame[list(groups)].assign(covered=hit, width=f * (np.exp(q) - np.exp(-q)), radius_pct=100 * (np.exp(q) - 1))
    tbl = (out.groupby(list(groups)).agg(n=("covered", "size"), coverage=("covered", "mean"), width=("width", "mean"),
                                         radius_pct=("radius_pct", "mean")).reset_index())
    total = {g: "All" for g in groups} | {"n": len(out), "coverage": out["covered"].mean(), "width": out["width"].mean(),
                                          "radius_pct": out["radius_pct"].mean()}
    tbl[list(groups)] = tbl[list(groups)].astype(str)
    return pd.concat([tbl, pd.DataFrame([total])], ignore_index=True)


def interval_report(frame: pd.DataFrame, pred_col: str, radii: dict, groups=("product", "horizon")) -> pd.DataFrame:
    """Empirical coverage and mean width of forecast ± radius, per group and overall."""
    q = np.array([radii[tuple(int(v) if isinstance(v, (np.integer,)) else v for v in key)]
                  for key in frame[list(groups)].itertuples(index=False, name=None)])
    hit = (frame["target_price"] - frame[pred_col]).abs().to_numpy() <= q
    out = frame[list(groups)].assign(covered=hit, width=2 * q)
    tbl = (out.groupby(list(groups)).agg(n=("covered", "size"), coverage=("covered", "mean"), width=("width", "mean"))
           .reset_index())
    total = {g: "All" for g in groups} | {"n": len(out), "coverage": out["covered"].mean(), "width": out["width"].mean()}
    tbl[list(groups)] = tbl[list(groups)].astype(str)
    return pd.concat([tbl, pd.DataFrame([total])], ignore_index=True)


# --------------------------------------------------------------------------- #
# Probability calibration (the app's "chance waiting pays")
# --------------------------------------------------------------------------- #
def breakeven_ratio(price, horizon, a: StorageAssumption):
    """Price multiple a wait of ``horizon`` days must reach to match selling now."""
    return (1 + a.daily_cost_per_kg * horizon / np.asarray(price, float)) / (1 - a.daily_loss_rate * horizon)


def chance_wait_pays(history: pd.DataFrame, frame: pd.DataFrame, assumptions: dict, min_local: int = 30) -> np.ndarray:
    """The advisor's probability, estimated only from ``history`` (an earlier period).

    Share of past (crop, horizon[, market]) cases whose target/price ratio reached the break-even ratio.
    Uses the market's own history when it has at least ``min_local`` cases, otherwise the crop's.
    """
    ratio = history["target_price"] / history["price"]
    crop_h = {k: np.sort(v.to_numpy()) for k, v in ratio.groupby([history["product"], history["horizon"]])}
    local = {k: np.sort(v.to_numpy()) for k, v in ratio.groupby([history["product"], history["horizon"], history["market_id"]])}
    out = np.empty(len(frame))
    for i, (p, h, m, price) in enumerate(frame[["product", "horizon", "market_id", "price"]].itertuples(index=False)):
        arr = local.get((p, h, m), np.empty(0))
        if len(arr) < min_local:
            arr = crop_h.get((p, h), np.empty(0))
        need = breakeven_ratio(price, h, assumptions[p])
        out[i] = (len(arr) - np.searchsorted(arr, need, side="left")) / len(arr) if len(arr) else np.nan
    return out


def wait_paid(frame: pd.DataFrame, assumptions: dict) -> np.ndarray:
    """1 if waiting (after storage loss and cost) beat selling at today's price."""
    a = [assumptions[p] for p in frame["product"]]
    net = np.array([net_revenue_if_wait(t, h, s) for t, h, s in zip(frame["target_price"], frame["horizon"], a)])
    return (net > frame["price"].to_numpy()).astype(int)


def brier(prob, outcome) -> float:
    return float(np.mean((np.asarray(prob, float) - np.asarray(outcome, float)) ** 2))


def average_precision(prob, outcome) -> float:
    """PR-AUC (average precision); its no-skill value is the positive rate."""
    p, y = np.asarray(prob, float), np.asarray(outcome, int)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def reliability_table(prob, outcome, bins=(0, .1, .2, .3, .5, 1.0001)) -> pd.DataFrame:
    """Mean predicted vs observed frequency per probability bin."""
    df = pd.DataFrame({"prob": prob, "y": outcome})
    df["bin"] = pd.cut(df["prob"], bins=list(bins), right=False)
    return (df.groupby("bin", observed=True)
              .agg(n=("y", "size"), mean_predicted=("prob", "mean"), observed_rate=("y", "mean")))


# --------------------------------------------------------------------------- #
# Decision thresholds
# --------------------------------------------------------------------------- #
def threshold_policy(frame: pd.DataFrame, wait_signal, assumptions: dict) -> pd.DataFrame:
    """Score a boolean wait decision per row using the price that actually happened."""
    a = [assumptions[p] for p in frame["product"]]
    true_wait = np.array([net_revenue_if_wait(t, h, s) for t, h, s in zip(frame["target_price"], frame["horizon"], a)])
    wait = np.asarray(wait_signal, bool)
    revenue = np.where(wait, true_wait, frame["price"].to_numpy())
    return pd.DataFrame({"observed_date": frame["observed_date"].to_numpy(), "wait": wait,
                         "gain_vs_sell_now": revenue - frame["price"].to_numpy()})


def sweep(frame: pd.DataFrame, score, thresholds, assumptions: dict, wait_if_above: bool = True) -> pd.DataFrame:
    """Gain vs selling now for each threshold on ``score`` (wait when score > threshold)."""
    s = np.asarray(score, float)
    rows = []
    for t in thresholds:
        r = threshold_policy(frame, s > t if wait_if_above else s < t, assumptions)
        rows.append({"threshold": t, "pct_wait": 100 * r["wait"].mean(), "gain_vs_sell_now": r["gain_vs_sell_now"].mean(),
                     "n_wait": int(r["wait"].sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Error slicing and shift diagnostics (Phase 3c)
# --------------------------------------------------------------------------- #
def slice_table(frame: pd.DataFrame, by, pred: str = "pred", alt: str | None = None,
                n_boot: int = 1000, seed: int = 42, min_rows: int = 15) -> pd.DataFrame:
    """Error per subgroup: MAE with a date-block CI, error as % of price, bias, and share of exact hits.

    ``alt`` adds a paired MAE difference (alt - pred) per subgroup. Groups smaller than ``min_rows``
    are reported but without intervals, because a bootstrap over a handful of dates is meaningless.
    """
    rows = []
    for key, g in frame.groupby(by, observed=True):
        err = g["target_price"] - g[pred]
        row = {"group": key, "n": len(g), "dates": g["observed_date"].nunique(), "MAE": err.abs().mean(),
               "MAE_%_price": 100 * (err.abs() / g["price"]).mean(), "bias": err.mean(),
               "exact_%": 100 * (err.abs() < 0.5).mean(), "MAE_low": np.nan, "MAE_high": np.nan}
        if len(g) >= min_rows and g["observed_date"].nunique() >= 5:
            b = block_bootstrap_mae(g["target_price"], g[pred], g["observed_date"], n_boot, seed)
            row["MAE_low"], row["MAE_high"] = b["low"], b["high"]
            if alt is not None:
                d = paired_bootstrap_diff(g["target_price"], g[alt], g[pred], g["observed_date"], n_boot, seed)
                row |= {"alt_minus_pred": d["diff"], "diff_low": d["low"], "diff_high": d["high"]}
        rows.append(row)
    return pd.DataFrame(rows)


def population_stability(expected, actual, bins: int = 10) -> float:
    """Population stability index of ``actual`` against quantile bins of ``expected``.

    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift.
    """
    e, a = pd.Series(expected).dropna().to_numpy(float), pd.Series(actual).dropna().to_numpy(float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))
