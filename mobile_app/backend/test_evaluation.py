"""Unit tests for src/evaluation.py (interval, bootstrap and calibration helpers)."""

import numpy as np
import pandas as pd

from mobile_app.backend import advisor  # noqa: F401  (puts the repository root on sys.path)
from src.evaluation import (average_precision, block_bootstrap_mae, brier, conformal_quantile, fold_ci,
                            paired_bootstrap_diff, relative_conformal_radii, relative_interval_report)


def test_conformal_quantile_uses_finite_sample_rank():
    r = np.arange(1, 11)  # n = 10 -> ceil(11 * 0.8) = 9th smallest
    assert conformal_quantile(r, 0.8) == 9
    assert conformal_quantile(r, 0.95) == float("inf")  # ceil(11 * 0.95) = 11 > n
    assert conformal_quantile([], 0.8) == float("inf")


def test_conformal_interval_reaches_nominal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    def frame(n):
        price = rng.uniform(300, 1200, n)
        return pd.DataFrame({"product": "Tomato", "horizon": 1, "price": price, "pred": price,
                             "target_price": price * np.exp(rng.normal(0, 0.1, n))})
    cal, new = frame(2000), frame(5000)
    rep = relative_interval_report(new, "pred", relative_conformal_radii(cal, "pred", 0.8))
    assert abs(rep.iloc[-1]["coverage"] - 0.8) < 0.03


def test_bootstrap_intervals_contain_point_estimate_and_pair_cancels():
    rng = np.random.default_rng(1)
    dates = np.repeat(pd.date_range("2026-01-01", periods=40), 5)
    y = rng.normal(500, 50, len(dates)); p = y + rng.normal(0, 20, len(dates))
    b = block_bootstrap_mae(y, p, dates, n_boot=500)
    assert b["low"] <= b["mae"] <= b["high"] and b["n_dates"] == 40
    same = paired_bootstrap_diff(y, p, p, dates, n_boot=200)
    assert same["diff"] == same["low"] == same["high"] == 0


def test_fold_ci_and_probability_scores():
    m, lo, hi = fold_ci([42.7, 41.35, 46.73])
    assert lo < m < hi and round(m, 2) == 43.59
    y = np.array([0, 0, 1, 1]); assert average_precision([.1, .2, .8, .9], y) == 1.0
    assert brier([0, 0, 1, 1], y) == 0.0
