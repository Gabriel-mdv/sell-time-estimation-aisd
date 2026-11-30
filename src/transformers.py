"""Deterministic, leakage-aware preparation for the market-price data.

This module deliberately separates two kinds of work:

* deterministic *as-of* preparation (validation, de-duplication, historical
  features, exact-date labels, and temporal partitions); and
* learned preprocessing, which belongs in the Scikit-Learn pipelines assembled
  in :mod:`src.pipeline_builder`.

An as-of feature for an origin date may use only that origin's observed price
and earlier observations in the same crop-market series. It never consumes a
future target price, interpolates a gap, or learns a statistic from validation
or test data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


RAW_FILENAMES = (
    "tangabid_market_prices.csv",
    "tangabid_market_prices_carrots.csv",
)

SERIES_COLUMNS = ["product", "market_id"]
IDENTITY_COLUMNS = [
    "product",
    "region",
    "location",
    "unit",
    "currency",
    "channel",
    "observed_date",
    "variety",
    "grade",
]
REQUIRED_COLUMNS = [
    "observed_date",
    "product",
    "unit",
    "channel",
    "location",
    "region",
    "price",
    "currency",
]
NUMERIC_FEATURES = [
    "price",
    "lag_1_price",
    "lag_2_price",
    "lag_3_price",
    "lag_1_age_days",
    "lag_2_age_days",
    "lag_3_age_days",
    "trailing_7d_mean",
    "trailing_7d_std",
    "trailing_7d_count",
    "previous_relative_change",
    "month_sin",
    "month_cos",
    "day_of_week",
    "horizon",
]
CATEGORICAL_FEATURES = ["product", "region", "market_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class CleanedData:
    """The clean modelling records plus excluded records retained for audit."""

    raw: pd.DataFrame
    clean: pd.DataFrame
    invalid: pd.DataFrame
    conflicts: pd.DataFrame


@dataclass(frozen=True)
class TemporalSplit:
    """Chronological partitions and their reproducible origin-date cut-offs."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_end: pd.Timestamp
    validation_end: pd.Timestamp


def load_raw_exports(raw_dir: Path | str, filenames: Iterable[str] = RAW_FILENAMES) -> pd.DataFrame:
    """Read the declared raw CSV exports without altering their source files."""

    raw_dir = Path(raw_dir)
    frames = [pd.read_csv(raw_dir / filename) for filename in filenames]
    return pd.concat(frames, ignore_index=True)


def clean_market_prices(raw: pd.DataFrame) -> CleanedData:
    """Validate records, normalize labels, and isolate price conflicts.

    Equal-price repetitions collapse to one identity record. If an identity has
    multiple prices, *all* records for that identity are quarantined rather than
    averaging a potentially erroneous observation.
    """

    prepared = raw.copy()
    prepared["observed_date"] = pd.to_datetime(prepared["observed_date"], errors="coerce")
    prepared["price"] = pd.to_numeric(prepared["price"], errors="coerce")
    prepared["product"] = prepared["product"].replace({"Tomatos": "Tomato"}).astype("string").str.strip()

    for column in ("unit", "channel", "location", "region", "currency", "source"):
        prepared[column] = prepared[column].astype("string").str.strip()

    required_missing = prepared[REQUIRED_COLUMNS].isna().any(axis=1)
    incompatible_scope = (
        prepared["unit"].str.casefold().ne("kg")
        | prepared["currency"].str.casefold().ne("rwf")
        | prepared["channel"].str.casefold().ne("farmgate")
    )
    invalid_mask = required_missing | prepared["price"].le(0) | incompatible_scope
    invalid = prepared.loc[invalid_mask].copy()
    valid = prepared.loc[~invalid_mask].copy()

    price_counts = valid.groupby(IDENTITY_COLUMNS, dropna=False)["price"].nunique()
    conflict_index = price_counts[price_counts.gt(1)].index
    identity_index = pd.MultiIndex.from_frame(valid[IDENTITY_COLUMNS])
    conflicts = valid.loc[identity_index.isin(conflict_index)].copy()
    clean = valid.loc[~identity_index.isin(conflict_index)].drop_duplicates(IDENTITY_COLUMNS).copy()

    clean["market_id"] = clean["region"] + " | " + clean["location"]
    clean = clean.sort_values(SERIES_COLUMNS + ["observed_date"]).reset_index(drop=True)
    return CleanedData(raw=prepared, clean=clean, invalid=invalid, conflicts=conflicts)


def _add_rolling_features(group: pd.DataFrame) -> pd.DataFrame:
    """Add an actual-calendar seven-day window to one sorted price series."""

    group = group.sort_values("observed_date").copy()
    rolling = group.rolling("7D", on="observed_date", closed="both")["price"]
    group["trailing_7d_mean"] = rolling.mean().to_numpy()
    group["trailing_7d_std"] = rolling.std().to_numpy()
    group["trailing_7d_count"] = rolling.count().to_numpy()
    return group


def build_asof_examples(
    clean: pd.DataFrame,
    horizons: Iterable[int] = (1, 2, 3),
    staleness_days: int = 7,
) -> pd.DataFrame:
    """Create historical features and exact-date future price labels.

    ``lag_n_price`` is masked when the corresponding previous observation is
    more than ``staleness_days`` old. The age remains available to the model,
    while the later pipeline adds a missingness indicator when it imputes the
    masked price. Seven-day rolling statistics use real dates, so an extended
    reporting gap cannot be interpreted as a dense recent window.
    """

    history = build_history_features(clean, staleness_days)

    target_lookup = clean[SERIES_COLUMNS + ["observed_date", "price"]].rename(
        columns={"observed_date": "target_date", "price": "target_price"}
    )
    examples: list[pd.DataFrame] = []
    for horizon in horizons:
        if horizon < 1:
            raise ValueError("forecast horizons must be positive calendar days")
        candidate = history.copy()
        candidate["horizon"] = horizon
        candidate["target_date"] = candidate["observed_date"] + pd.Timedelta(days=horizon)
        candidate = candidate.merge(target_lookup, on=SERIES_COLUMNS + ["target_date"], how="left")
        examples.append(candidate.dropna(subset=["target_price"]))

    dataset = pd.concat(examples, ignore_index=True)
    dataset = dataset.sort_values(["observed_date", "product", "market_id", "horizon"]).reset_index(drop=True)
    if not dataset["target_date"].gt(dataset["observed_date"]).all():
        raise AssertionError("every label must be after its forecast origin")
    return dataset


def build_history_features(clean: pd.DataFrame, staleness_days: int = 7) -> pd.DataFrame:
    """Compute the as-of input features for every observation, without labels.

    This is the label-free half of :func:`build_asof_examples`. It also covers the
    most recent observation of each series, which has no future price yet and is
    exactly the row a deployed advisor needs to forecast from.
    """

    if staleness_days < 1:
        raise ValueError("staleness_days must be at least one calendar day")

    history = clean.sort_values(SERIES_COLUMNS + ["observed_date"]).copy()
    grouped = history.groupby(SERIES_COLUMNS, sort=False)
    for lag in range(1, 4):
        history[f"lag_{lag}_price"] = grouped["price"].shift(lag)
        previous_date = grouped["observed_date"].shift(lag)
        history[f"lag_{lag}_age_days"] = (history["observed_date"] - previous_date).dt.days

    history = pd.concat(
        [_add_rolling_features(group) for _, group in history.groupby(SERIES_COLUMNS, sort=False)],
        ignore_index=True,
    )
    for lag in range(1, 4):
        is_stale = history[f"lag_{lag}_age_days"].gt(staleness_days)
        history.loc[is_stale, f"lag_{lag}_price"] = np.nan

    history["previous_relative_change"] = history["price"].div(history["lag_1_price"]).sub(1)
    history["month_sin"] = np.sin(2 * np.pi * history["observed_date"].dt.month / 12)
    history["month_cos"] = np.cos(2 * np.pi * history["observed_date"].dt.month / 12)
    history["day_of_week"] = history["observed_date"].dt.dayofweek
    return history


def asof_feature_row(series: pd.DataFrame, origin_date, price: float, staleness_days: int = 7) -> pd.Series:
    """Features for a new price observed on ``origin_date``, computed exactly as in training.

    ``series`` holds the clean records of one crop-market series. Only records
    strictly before ``origin_date`` are used, the new price becomes the origin
    observation, and :func:`build_history_features` does the rest, so a price
    entered at serving time gets the same lags, ages, masking and rolling
    statistics a training row would have had (no training-serving skew).
    """

    origin_date = pd.Timestamp(origin_date)
    history = series.loc[series["observed_date"] < origin_date]
    template = (history if len(history) else series).iloc[-1:].copy()
    template["observed_date"] = origin_date
    template["price"] = float(price)
    return build_history_features(pd.concat([history, template], ignore_index=True), staleness_days).iloc[-1]


def chronological_split(dataset: pd.DataFrame, train_fraction: float = 0.70, validation_fraction: float = 0.15) -> TemporalSplit:
    """Split on distinct origin dates and purge labels that cross a boundary."""

    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("fractions must be positive and leave a non-empty test period")

    origin_dates = np.array(sorted(pd.to_datetime(dataset["observed_date"]).unique()))
    if len(origin_dates) < 3:
        raise ValueError("at least three distinct origin dates are required")
    train_position = int(np.floor(len(origin_dates) * train_fraction)) - 1
    validation_position = int(np.floor(len(origin_dates) * (train_fraction + validation_fraction))) - 1
    train_end = pd.Timestamp(origin_dates[train_position])
    validation_end = pd.Timestamp(origin_dates[validation_position])

    train = dataset.loc[
        dataset["observed_date"].le(train_end) & dataset["target_date"].le(train_end)
    ].copy()
    validation = dataset.loc[
        dataset["observed_date"].gt(train_end)
        & dataset["observed_date"].le(validation_end)
        & dataset["target_date"].le(validation_end)
    ].copy()
    test = dataset.loc[dataset["observed_date"].gt(validation_end)].copy()

    if not train["target_date"].le(train_end).all() or not validation["target_date"].le(validation_end).all():
        raise AssertionError("a target crossed a temporal partition boundary")
    return TemporalSplit(train=train, validation=validation, test=test, train_end=train_end, validation_end=validation_end)


def apply_training_eligibility(
    split: TemporalSplit,
    minimum_pairs: int = 20,
) -> tuple[TemporalSplit, pd.DataFrame]:
    """Keep only crop-market-horizon series supported by training observations."""

    if minimum_pairs < 1:
        raise ValueError("minimum_pairs must be positive")
    series_columns = SERIES_COLUMNS + ["horizon"]
    eligibility = split.train.groupby(series_columns).size().rename("training_pairs").reset_index()
    eligible = eligibility.loc[eligibility["training_pairs"].ge(minimum_pairs)].copy()
    eligible_index = pd.MultiIndex.from_frame(eligible[series_columns])

    def keep_eligible(frame: pd.DataFrame) -> pd.DataFrame:
        frame_index = pd.MultiIndex.from_frame(frame[series_columns])
        return frame.loc[frame_index.isin(eligible_index)].copy()

    filtered = TemporalSplit(
        train=keep_eligible(split.train),
        validation=keep_eligible(split.validation),
        test=keep_eligible(split.test),
        train_end=split.train_end,
        validation_end=split.validation_end,
    )
    return filtered, eligibility.assign(eligible=eligibility["training_pairs"].ge(minimum_pairs))


def crop_iqr_fences(frame: pd.DataFrame, value_column: str = "price", factor: float = 1.5) -> pd.DataFrame:
    """Compute crop-specific investigation fences from a training partition."""

    grouped = frame.groupby("product")[value_column]
    summary = grouped.quantile([0.25, 0.75]).unstack().rename(columns={0.25: "q1", 0.75: "q3"})
    summary["iqr"] = summary["q3"] - summary["q1"]
    summary["lower_fence"] = summary["q1"] - factor * summary["iqr"]
    summary["upper_fence"] = summary["q3"] + factor * summary["iqr"]
    return summary.reset_index()


class CropMedianImputer(BaseEstimator, TransformerMixin):
    """Fill numeric inputs from crop-level training medians plus a global fallback.

    The transformer must receive the whole feature DataFrame because crop is the
    grouping variable. It emits one boolean indicator per numeric input before
    replacing missing values, so downstream estimators can distinguish a true
    median-valued observation from a value that was unavailable or stale.
    """

    def __init__(self, numeric_features: Iterable[str] = NUMERIC_FEATURES, group_column: str = "product"):
        self.numeric_features = numeric_features
        self.group_column = group_column

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CropMedianImputer requires a pandas DataFrame with the crop column")
        self.numeric_features_ = list(self.numeric_features)
        missing = set(self.numeric_features_ + [self.group_column]).difference(X.columns)
        if missing:
            raise ValueError(f"missing required columns: {sorted(missing)}")
        numeric = X[self.numeric_features_].apply(pd.to_numeric, errors="coerce")
        self.global_medians_ = numeric.median(axis=0)
        self.crop_medians_ = pd.concat([X[[self.group_column]], numeric], axis=1).groupby(
            self.group_column, dropna=False
        )[self.numeric_features_].median()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.indicator_features_ = [f"{feature}_was_missing" for feature in self.numeric_features_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, attributes=["global_medians_", "crop_medians_", "indicator_features_"])
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CropMedianImputer requires a pandas DataFrame with the crop column")
        result = X.copy()
        for feature, indicator in zip(self.numeric_features_, self.indicator_features_):
            values = pd.to_numeric(result[feature], errors="coerce")
            result[indicator] = values.isna().astype("int8")
            crop_median = result[self.group_column].map(self.crop_medians_[feature])
            result[feature] = values.fillna(crop_median).fillna(self.global_medians_[feature])
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, attributes=["feature_names_in_", "indicator_features_"])
        input_features = self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)
        return np.concatenate([input_features, self.indicator_features_])


class IQRCapper(BaseEstimator, TransformerMixin):
    """Optional training-fitted numeric clipping for sensitivity experiments.

    The final tree pipeline does not enable this transformer by default. It is
    supplied so a capping sensitivity comparison can learn its bounds from each
    training block rather than from validation or test rows.
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1 = np.nanquantile(values, 0.25, axis=0)
        q3 = np.nanquantile(values, 0.75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, attributes=["lower_", "upper_"])
        values = np.asarray(X, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted capper")
        return np.clip(values, self.lower_, self.upper_)
