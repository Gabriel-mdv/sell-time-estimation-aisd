"""Phase 3 helpers: market-context features, candidate models, CV and sell-timing.

Everything here is leakage-aware: a feature for an origin date uses only
observations available on or before that date, and every learned object is fitted
on a training block only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .transformers import NUMERIC_FEATURES

# --------------------------------------------------------------------------- #
# Feature groups (used by the ablation study)
# --------------------------------------------------------------------------- #
LAG_FEATURES = ["lag_1_price", "lag_2_price", "lag_3_price", "lag_1_age_days", "lag_2_age_days",
                "lag_3_age_days", "previous_relative_change"]
ROLLING_FEATURES = ["trailing_7d_mean", "trailing_7d_std", "trailing_7d_count"]
CALENDAR_FEATURES = ["month_sin", "month_cos", "day_of_week"]
MARKET_CONTEXT_FEATURES = ["crop_day_mean", "gap_to_crop", "crop_day_n"]
CORE_FEATURES = ["price", "horizon"]

# Phase 3d shortcut screen: calendar and reporting-process features are time proxies
# (adversarial AUC up to 0.94) that add nothing to the learned model out of sample.
REPORTING_PROCESS_FEATURES = ["crop_day_n", "trailing_7d_count", "lag_1_age_days", "lag_2_age_days", "lag_3_age_days"]
SHORTCUT_FEATURES = CALENDAR_FEATURES + REPORTING_PROCESS_FEATURES
# Phase 3e availability audit: prices reach the data feed 1-3 days late, so the same-day
# cross-market average is not known on the forecast day; removing it costs nothing.
NOT_AVAILABLE_AT_ORIGIN = ["crop_day_mean", "gap_to_crop", "crop_day_n"]
LEARNED_FEATURES = [f for f in CORE_FEATURES + LAG_FEATURES + ROLLING_FEATURES + MARKET_CONTEXT_FEATURES
                    if f not in SHORTCUT_FEATURES + NOT_AVAILABLE_AT_ORIGIN]


def add_market_context(dataset: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Add same-day cross-market context (the crop's average price on the origin date).

    Only prices observed on the origin date are used, so no future information enters.
    """
    day = (clean.groupby(["product", "observed_date"])["price"]
           .agg(crop_day_mean="mean", crop_day_n="count").reset_index())
    out = dataset.merge(day, on=["product", "observed_date"], how="left")
    out["gap_to_crop"] = out["price"] / out["crop_day_mean"] - 1
    return out


def make_matrix(frame: pd.DataFrame, numeric: list[str], categorical: list[str], columns=None) -> pd.DataFrame:
    """One-hot encode categoricals; align to the training columns when supplied."""
    X = frame[numeric + categorical].copy()
    X = pd.get_dummies(X, columns=categorical, dtype=float)
    X = X.astype(float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
class Persistence(BaseEstimator, RegressorMixin):
    """Predicts that the future price equals today's price."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X["price"], dtype=float)


class TrailingMean(BaseEstimator, RegressorMixin):
    """Predicts the trailing 7-calendar-day mean (falls back to today's price)."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X["trailing_7d_mean"].fillna(X["price"]).to_numpy(dtype=float)


class ResidualModel(BaseEstimator, RegressorMixin):
    """Learns the *change* from today's price (``target - price``) and adds it back.

    ``mode='delta'`` predicts RWF/kg change; ``mode='level'`` predicts the price
    itself (the Phase 2 style); ``mode='logratio'`` predicts log(target/price).
    """

    def __init__(self, estimator, mode: str = "delta"):
        self.estimator = estimator
        self.mode = mode

    def fit(self, X, y):
        price = X["price"].to_numpy(dtype=float)
        y = np.asarray(y, dtype=float)
        target = {"delta": lambda: y - price, "level": lambda: y, "logratio": lambda: np.log(y / price)}[self.mode]()
        self.model_ = clone(self.estimator).fit(X.fillna(-1.0), target)
        return self

    def predict(self, X):
        price = X["price"].to_numpy(dtype=float)
        raw = self.model_.predict(X.fillna(-1.0))
        return {"delta": lambda: price + raw, "level": lambda: raw, "logratio": lambda: price * np.exp(raw)}[self.mode]()


def candidate_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """The model families compared in the tournament (all operate on a numeric matrix)."""
    from xgboost import XGBRegressor  # imported lazily so serving code does not need xgboost
    hgb = lambda loss: HistGradientBoostingRegressor(loss=loss, learning_rate=0.03, max_iter=150,
                                                     max_depth=3, min_samples_leaf=40,
                                                     random_state=random_state)
    return {
        "Persistence (baseline)": Persistence(),
        "Trailing 7-day mean (baseline)": TrailingMean(),
        "Ridge (level)": ResidualModel(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), "level"),
        "Ridge (change)": ResidualModel(make_pipeline(StandardScaler(), Ridge(alpha=100.0)), "delta"),
        "Random forest (change)": ResidualModel(RandomForestRegressor(300, min_samples_leaf=20, n_jobs=-1,
                                                                      random_state=random_state), "delta"),
        "Extra trees (change)": ResidualModel(ExtraTreesRegressor(300, min_samples_leaf=20, n_jobs=-1,
                                                                  random_state=random_state), "delta"),
        "XGBoost (level, Phase 2)": ResidualModel(XGBRegressor(n_estimators=220, max_depth=4, learning_rate=0.05,
                                                               subsample=0.85, colsample_bytree=0.85,
                                                               random_state=random_state, n_jobs=1), "level"),
        "XGBoost (change)": ResidualModel(XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.03,
                                                       subsample=0.85, colsample_bytree=0.85,
                                                       objective="reg:absoluteerror", min_child_weight=10,
                                                       random_state=random_state, n_jobs=1), "delta"),
        "HistGB squared (change)": ResidualModel(hgb("squared_error"), "delta"),
        "HistGB absolute (change)": ResidualModel(hgb("absolute_error"), "delta"),
    }


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def expanding_window_folds(train: pd.DataFrame, n_folds: int = 3):
    """Yield (fit_idx, eval_idx) positions using expanding windows over origin dates.

    Labels that would cross the fold boundary are purged from the fitting block.
    """
    dates = np.array(sorted(train["observed_date"].unique()))
    edges = np.linspace(0, len(dates), n_folds + 2).astype(int)  # n_folds+1 blocks
    for k in range(1, n_folds + 1):
        fit_end = pd.Timestamp(dates[edges[k] - 1])
        eval_end = pd.Timestamp(dates[edges[k + 1] - 1])
        fit = (train["observed_date"] <= fit_end) & (train["target_date"] <= fit_end)
        ev = (train["observed_date"] > fit_end) & (train["observed_date"] <= eval_end) & (train["target_date"] <= eval_end)
        yield np.flatnonzero(fit.to_numpy()), np.flatnonzero(ev.to_numpy()), fit_end, eval_end


def cross_validate(model, frame: pd.DataFrame, numeric, categorical, n_folds: int = 3) -> list[float]:
    scores = []
    for fit_idx, ev_idx, *_ in expanding_window_folds(frame, n_folds):
        fit, ev = frame.iloc[fit_idx], frame.iloc[ev_idx]
        Xf = make_matrix(fit, numeric, categorical)
        Xe = make_matrix(ev, numeric, categorical, Xf.columns)
        m = clone(model).fit(Xf, fit["target_price"])
        scores.append(mae(ev["target_price"], m.predict(Xe)))
    return scores


# --------------------------------------------------------------------------- #
# Sell-timing economics
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StorageAssumption:
    """Assumed (not measured) storage economics for one crop."""

    daily_loss_rate: float      # share of the lot lost per day stored (shrink/spoilage)
    daily_cost_per_kg: float    # RWF per kg per day (handling, space, security)


def net_revenue_if_wait(target_price, horizon, a: StorageAssumption):
    """Revenue per kg *originally harvested* if sold after ``horizon`` days of storage."""
    return target_price * (1 - a.daily_loss_rate * horizon) - a.daily_cost_per_kg * horizon


def simulate_policy(frame: pd.DataFrame, predicted_price, assumptions: dict[str, StorageAssumption],
                    margin: float = 0.0) -> pd.DataFrame:
    """Decide wait/sell per row, then score using the price that actually occurred."""
    out = frame[["product", "market_id", "observed_date", "horizon", "price", "target_price"]].copy()
    out["pred"] = np.asarray(predicted_price, float)
    rev_wait_pred, rev_wait_true = [], []
    for product, h, pred, true in zip(out["product"], out["horizon"], out["pred"], out["target_price"]):
        a = assumptions[product]
        rev_wait_pred.append(net_revenue_if_wait(pred, h, a))
        rev_wait_true.append(net_revenue_if_wait(true, h, a))
    out["wait_pred"], out["wait_true"] = rev_wait_pred, rev_wait_true
    out["decision_wait"] = out["wait_pred"] > out["price"] + margin
    out["revenue"] = np.where(out["decision_wait"], out["wait_true"], out["price"])
    out["oracle"] = np.maximum(out["price"], out["wait_true"])
    out["regret"] = out["oracle"] - out["revenue"]
    out["gain_vs_sell_now"] = out["revenue"] - out["price"]
    return out
