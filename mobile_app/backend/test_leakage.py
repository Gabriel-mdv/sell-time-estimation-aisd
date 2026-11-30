"""Executable leakage proofs (Phase 3e): split isolation, as-of features, training-only fitting, serving parity."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from mobile_app.backend import advisor
from src.leakage import future_invariance, split_integrity, truncation_check
from src.modeling import LEARNED_FEATURES, MARKET_CONTEXT_FEATURES, ResidualModel, add_market_context, expanding_window_folds, make_matrix
from src.transformers import (NUMERIC_FEATURES, CropMedianImputer, apply_training_eligibility, asof_feature_row, build_asof_examples,
                              build_history_features, chronological_split, clean_market_prices, crop_iqr_fences, load_raw_exports)

FEATURES = [c for c in NUMERIC_FEATURES if c != "horizon"] + MARKET_CONTEXT_FEATURES


@pytest.fixture(scope="module")
def data():
    clean = clean_market_prices(load_raw_exports(advisor.RAW_DIR)).clean
    dataset = add_market_context(build_asof_examples(clean), clean)
    split, elig = apply_training_eligibility(chronological_split(dataset), minimum_pairs=20)
    return clean, dataset, split, elig


def build_examples(clean):
    return add_market_context(build_asof_examples(clean), clean)


def build_inputs(clean):  # label-free: inputs only
    return add_market_context(build_history_features(clean).assign(horizon=1), clean)


def test_split_is_time_disjoint_purged_and_hash_disjoint(data):
    _, _, split, _ = data
    report = split_integrity(split)
    assert report.passed.all(), report[~report.passed]


def test_features_do_not_change_when_the_future_is_scrambled(data):
    clean, _, split, _ = data
    for cut in (split.train_end, split.validation_end):
        r = future_invariance(build_examples, clean, cut, FEATURES)
        assert r["rows_compared"] > 1000 and r["changed_columns"] == []


def test_features_equal_their_recomputation_from_truncated_data(data):
    clean, _, _, _ = data
    dates = np.sort(clean.observed_date.unique())[::25]
    r = truncation_check(build_inputs, clean, dates, FEATURES)
    assert r["rows_compared"] > 100 and r["changed_columns"] == []


def test_positive_control_a_leaky_feature_is_detected(data):
    clean, _, split, _ = data
    def leaky(c):  # cross-market average on the TARGET date: a classic look-ahead feature
        ex = build_examples(c)
        day = c.groupby(["product", "observed_date"]).price.mean().rename("future_ctx")
        return ex.join(day, on=["product", "target_date"])
    assert future_invariance(leaky, clean, split.train_end, ["future_ctx"])["changed_columns"] == ["future_ctx"]


def test_fitted_objects_depend_on_training_rows_only(data):
    _, dataset, split, elig = data
    rng = np.random.default_rng(1)
    corrupt = dataset.copy()
    later = corrupt.observed_date > split.train_end
    corrupt.loc[later, ["price", "target_price", "lag_1_price"]] *= rng.uniform(0.2, 5, (later.sum(), 1))
    split2, elig2 = apply_training_eligibility(chronological_split(corrupt), minimum_pairs=20)
    pd.testing.assert_frame_equal(elig, elig2)
    pd.testing.assert_frame_equal(split.train.reset_index(drop=True), split2.train.reset_index(drop=True))
    tr = split.train
    cols = NUMERIC_FEATURES
    imp1 = CropMedianImputer(cols).fit(split.train[cols + ["product"]])
    imp2 = CropMedianImputer(cols).fit(split2.train[cols + ["product"]])
    pd.testing.assert_frame_equal(imp1.crop_medians_, imp2.crop_medians_)
    pd.testing.assert_frame_equal(crop_iqr_fences(split.train), crop_iqr_fences(split2.train))
    X = make_matrix(tr, LEARNED_FEATURES, ["product"])
    m = ResidualModel(advisor.HistGradientBoostingRegressor(loss="absolute_error", max_iter=50, random_state=0), "delta")
    p1 = clone(m).fit(X, tr.target_price).predict(X)
    p2 = clone(m).fit(make_matrix(split2.train, LEARNED_FEATURES, ["product"]), split2.train.target_price).predict(X)
    assert np.array_equal(p1, p2)


def test_inner_cv_folds_are_forward_only_and_purged(data):
    _, _, split, _ = data
    tr = split.train.reset_index(drop=True)
    for fit_idx, ev_idx, fit_end, eval_end in expanding_window_folds(tr, 3):
        fit, ev = tr.iloc[fit_idx], tr.iloc[ev_idx]
        assert fit.target_date.max() <= fit_end < ev.observed_date.min()
        assert ev.target_date.max() <= eval_end
        assert not set(fit.observed_date) & set(ev.observed_date)


def test_serving_features_match_training_features(data):
    clean, dataset, _, _ = data
    sample = dataset.drop_duplicates(["product", "market_id", "observed_date"]).sample(40, random_state=0)
    cols = [c for c in LEARNED_FEATURES if c != "horizon"]
    for _, r in sample.iterrows():
        series = clean[(clean["product"] == r["product"]) & (clean.market_id == r.market_id)]
        served = asof_feature_row(series, r.observed_date, r.price)
        np.testing.assert_allclose(served[cols].to_numpy(float), r[cols].to_numpy(float), equal_nan=True)


def test_deployed_learned_features_are_available_at_forecast_time():
    from src.modeling import NOT_AVAILABLE_AT_ORIGIN, SHORTCUT_FEATURES
    assert not set(advisor.NUMERIC) & set(NOT_AVAILABLE_AT_ORIGIN + SHORTCUT_FEATURES)
    assert "target_price" not in advisor.NUMERIC and "target_date" not in advisor.NUMERIC
