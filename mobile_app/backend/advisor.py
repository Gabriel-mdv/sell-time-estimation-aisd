"""Sell-timing advisor service built on the project's Phase 2/3 code.

On start-up it rebuilds the leakage-safe dataset from ``data/raw`` with the same
functions the notebooks use and fits the **selected model**: the best trained model
of the Phase 3 tournament (HistGB, absolute loss, predicting the *change* from
today's price). Persistence ("the price in h days = today's price") is kept as the
benchmark and can still be requested with ``model="baseline"``. A split-conformal
80 % prediction interval is calibrated on the selected model's *out-of-sample*
errors per crop and horizon (Phase 3b notebook), so the app's price range has a
tested coverage level.
"""

from __future__ import annotations

import hashlib
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modeling import (  # noqa: E402
    LEARNED_FEATURES,
    ResidualModel,
    StorageAssumption,
    add_market_context,
    make_matrix,
    net_revenue_if_wait,
)
from src.evaluation import move_aware_radii, relative_interval_report  # noqa: E402

from .condition import CHILLING_TEMP_C, adjusted_loss_rate, stages_for  # noqa: E402
from src.transformers import (  # noqa: E402
    apply_training_eligibility,
    asof_feature_row,
    build_asof_examples,
    build_history_features,
    chronological_split,
    clean_market_prices,
    load_raw_exports,
)

HORIZONS = (1, 2, 3)
# 8 features: Phase 3d removed calendar / reporting-process proxies, Phase 3e removed same-day
# cross-market context, which is not yet published on the forecast day.
NUMERIC = LEARNED_FEATURES
CATEGORICAL = ["product"]

# Same planning assumptions as the Phase 3 notebook (assumptions, not measurements).
DEFAULT_ASSUMPTIONS = {
    "Tomato": StorageAssumption(daily_loss_rate=0.020, daily_cost_per_kg=3.0),
    "Carrot": StorageAssumption(daily_loss_rate=0.005, daily_cost_per_kg=1.0),
}
SELECTED_MODEL = "HistGB absolute (change)"  # trained model; the default forecast
BASELINE_MODEL = "Persistence (baseline)"     # benchmark the selected model is tested against
LEARNED_MODEL = SELECTED_MODEL                # kept for clients built before API 1.6
MIN_LOCAL_HISTORY = 30  # below this, the "chance waiting pays" uses all markets for the crop
RAW_DIR = ROOT / "data" / "raw"
RANDOM_STATE = 42
INTERVAL_LEVEL = 0.80  # nominal coverage of the forecast range shown in the app
# Demonstration scenario (documented in the README, section 9): these exact inputs show what the app looks
# like when prices are expected to rise, which the deployed model never forecasts on the current data.
DEMO_SCENARIO = {"crop": "Tomato", "market_id": "MUSANZE | Musanze", "quantity_kg": 100.0, "price_today": 650.0,
                 "ripeness": "turning"}
DEMO_FORECAST = {1: 690.0, 2: 760.0, 3: 720.0}

ARTIFACT_SCHEMA = 7    # bump when the Advisor fields change, so old artifacts are rebuilt

# Deployment guardrails (thresholds measured in phase3c_error_analysis_robustness.ipynb).
STALE_DAYS = 7              # a price moves ~12 % on average within 7 days, double the 1-day change
UNENTERED_MAE = (42, 78)    # Phase 3e test MAE of the selected model: with today's price vs from the last published report
ENTERED_PRICE_JUMP = 0.30   # entered price this far from the last report: likely a typo or a new regime
RECENT_MOVE = 0.005         # after a reported move, forecast error is 60-75 % higher than after no change
MIN_MARKET_OBS = 30         # below this the market's own history is too thin
VOLATILE_QUANTILE = 0.85    # top 15 % recent volatility: error about 1.5x the overall level


def new_selected_model() -> ResidualModel:
    """The selected model: HistGB with absolute loss predicting the change from today's price (Phase 3 tournament)."""
    return ResidualModel(HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.03, max_iter=150, max_depth=3,
        min_samples_leaf=40, random_state=RANDOM_STATE), "delta")


def _fit_predict(fit_rows: pd.DataFrame, predict_rows: pd.DataFrame) -> np.ndarray:
    """Fit a fresh selected model on ``fit_rows`` and predict ``predict_rows`` (out-of-sample forecasts)."""
    X = make_matrix(fit_rows, NUMERIC, CATEGORICAL)
    return new_selected_model().fit(X, fit_rows["target_price"]).predict(
        make_matrix(predict_rows, NUMERIC, CATEGORICAL, X.columns))


def moved_flag(previous_relative_change: pd.Series) -> np.ndarray:
    """'moved' if the price changed at the previous report (or that is unknown), else 'still'."""
    return np.where(pd.to_numeric(previous_relative_change, errors="coerce").abs().fillna(1.0) > RECENT_MOVE, "moved", "still")


class AdviceError(ValueError):
    """Raised for a request the advisor cannot answer (unknown crop or market)."""


def data_fingerprint(raw_dir: Path | str = RAW_DIR) -> str:
    """SHA-256 over the raw CSV exports, so a saved artifact is only reused for identical data."""
    h = hashlib.sha256()
    for p in sorted(Path(raw_dir).glob("*.csv")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


@dataclass
class Advisor:
    clean: pd.DataFrame
    examples: pd.DataFrame
    latest: pd.DataFrame
    learned: ResidualModel
    learned_columns: pd.Index
    interval_radius: dict[tuple[str, int, str], float]  # conformal radius on |log(actual / forecast)|
    info: dict = field(default_factory=dict)
    # Pre-computed at build time so a request does no DataFrame scans:
    ratios: dict[tuple, np.ndarray] = field(default_factory=dict)  # sorted target/price ratios
    meta_cache: dict | None = None
    limits: dict = field(default_factory=dict)  # guardrail reference values, computed at build time

    # ------------------------------------------------------------- artifact
    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @classmethod
    def load_or_build(cls, path: Path | str | None, raw_dir: Path | str = RAW_DIR) -> tuple["Advisor", str]:
        """Load a pre-built artifact if it matches the current data and library versions; otherwise rebuild."""
        if path and Path(path).exists():
            try:
                obj = joblib.load(path)
                same = (obj.info.get("data_fingerprint") == data_fingerprint(raw_dir)
                        and obj.info.get("sklearn_version") == sklearn.__version__
                        and obj.info.get("artifact_schema") == ARTIFACT_SCHEMA)
                if isinstance(obj, cls) and same:
                    return obj, "artifact"
            except Exception:  # corrupt or incompatible artifact -> rebuild below
                pass
        return cls.build(raw_dir), "built_at_startup"

    # ------------------------------------------------------------------ setup
    @classmethod
    def build(cls, raw_dir: Path | str = RAW_DIR) -> "Advisor":
        t0 = time.perf_counter()
        clean = clean_market_prices(load_raw_exports(raw_dir)).clean
        examples = add_market_context(build_asof_examples(clean), clean)

        history = add_market_context(build_history_features(clean), clean)
        latest = (history.sort_values("observed_date")
                  .groupby(["product", "market_id"], as_index=False).tail(1)
                  .set_index(["product", "market_id"]))

        # Deployed selected model: fitted on every labelled example, so it has seen the most recent prices.
        learned = new_selected_model()
        X = make_matrix(examples, NUMERIC, CATEGORICAL)
        learned.fit(X, examples["target_price"])

        # Split-conformal 80 % interval around the selected model's forecast (Phase 3b notebook).
        # The calibration errors must be out-of-sample, so they come from models that never saw those rows:
        # validation is predicted by a model fitted on train, test by a model fitted on train + validation.
        # Evidence: calibrated on validation, scored on test. Deployed: the same procedure rolled
        # forward, calibrated on everything after the training period (validation + test).
        split, _ = apply_training_eligibility(chronological_split(examples), minimum_pairs=20)
        trainval = pd.concat([split.train, split.validation], ignore_index=True)
        pred_val = _fit_predict(split.train, split.validation)
        pred_test = _fit_predict(trainval, split.test)
        # Move-aware calibration: Phase 3c found one radius per crop/horizon under-covers right after a reported
        # price move (72 %) and over-covers otherwise (89 %), so the radius is widened where a move happened.
        val = split.validation.assign(pred=pred_val, moved=lambda d: moved_flag(d["previous_relative_change"]))
        test = split.test.assign(pred=pred_test, moved=lambda d: moved_flag(d["previous_relative_change"]))
        groups = ("product", "horizon", "moved")
        evidence = relative_interval_report(test, "pred", move_aware_radii(val, "pred", INTERVAL_LEVEL), groups).iloc[-1]
        radius = move_aware_radii(pd.concat([val, test]), "pred", INTERVAL_LEVEL)
        for crop in examples["product"].unique():  # fallback for any cell without calibration data
            crop_r = [v for k, v in radius.items() if k[0] == crop]
            for h in HORIZONS:
                for m in ("moved", "still"):
                    radius.setdefault((crop, h, m), max(crop_r) if crop_r else float(np.log(1.25)))
        info = {
            "data_fingerprint": data_fingerprint(raw_dir),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "build_seconds": round(time.perf_counter() - t0, 2),
            "random_state": RANDOM_STATE,
            "artifact_schema": ARTIFACT_SCHEMA,
            "learned_features": list(NUMERIC),
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "n_examples": int(len(examples)),
            "n_test_examples": int(len(test)),
            "interval": {
                "level": INTERVAL_LEVEL,
                "method": ("split conformal on out-of-sample |log(actual/forecast)| of the selected model, "
                           "per crop and horizon, widened after a recent price move"),
                "evidence_test_coverage": round(float(evidence["coverage"]), 4),
                "calibration_rows": int(len(val) + len(test)),
                "radius_pct": {"|".join(map(str, k)): round(float(100 * (np.exp(v) - 1)), 2) for k, v in sorted(radius.items())},
            },
        }
        ratio = examples["target_price"] / examples["price"]
        ratios = {(p, int(h)): np.sort(r.to_numpy()) for (p, h), r in ratio.groupby([examples["product"], examples["horizon"]])}
        ratios |= {(p, int(h), m): np.sort(r.to_numpy())
                   for (p, h, m), r in ratio.groupby([examples["product"], examples["horizon"], examples["market_id"]])}

        rel_vol = (history["trailing_7d_std"] / history["price"]).dropna()
        limits = {
            "price_range": {c: (float(g.min()), float(g.max())) for c, g in clean.groupby("product")["price"]},
            "market_obs": {k: int(v) for k, v in clean.groupby(["product", "market_id"]).size().items()},
            "volatile_rel_std": float(rel_vol.quantile(VOLATILE_QUANTILE)),
        }
        advisor = cls(clean, examples, latest, learned, X.columns, radius, info, ratios, limits=limits)
        advisor.meta_cache = advisor._compute_meta()
        return advisor

    # --------------------------------------------------------------- queries
    @property
    def data_through(self) -> str:
        return self.clean["observed_date"].max().date().isoformat()

    def meta(self) -> dict:
        if self.meta_cache is None:
            self.meta_cache = self._compute_meta()
        return self.meta_cache

    def _compute_meta(self) -> dict:
        counts = self.clean.groupby(["product", "market_id"]).size()
        crops = []
        for crop, grp in self.latest.reset_index().groupby("product"):
            grp = grp.sort_values("observed_date", ascending=False)
            markets = [{
                "id": r.market_id,
                "location": r.location,
                "region": r.region.title(),
                "latest_price": float(r.price),
                "latest_date": r.observed_date.date().isoformat(),
                "observations": int(counts.get((crop, r.market_id), 0)),
            } for r in grp.itertuples()]
            a = DEFAULT_ASSUMPTIONS.get(crop, StorageAssumption(0.01, 2.0))
            crops.append({"name": crop, "markets": markets,
                          "default_daily_loss_rate": a.daily_loss_rate,
                          "default_daily_cost_per_kg": a.daily_cost_per_kg,
                          "condition_stages": stages_for(crop)})
        return {"data_through": self.data_through, "crops": crops, "horizons": list(HORIZONS),
                "selected_model": SELECTED_MODEL, "baseline_model": BASELINE_MODEL, "learned_model": LEARNED_MODEL,
                "source": "TangaBid / Esoko Rwanda farmgate prices (RWF/kg)"}

    def history(self, crop: str, market_id: str, days: int = 90) -> list[dict]:
        self._check(crop, market_id)
        s = self.clean[(self.clean["product"] == crop) & (self.clean["market_id"] == market_id)]
        s = s[s["observed_date"] > s["observed_date"].max() - pd.Timedelta(days=days)]
        return [{"date": d.date().isoformat(), "price": float(p)} for d, p in zip(s["observed_date"], s["price"])]

    def advise(self, crop: str, market_id: str, quantity_kg: float = 100.0, price_today: float | None = None,
               daily_loss_rate: float | None = None, daily_cost_per_kg: float | None = None,
               model: str = "selected", margin_per_kg: float = 0.0, today: date | None = None,
               ripeness: str | None = None, storage_temp_c: float | None = None,
               storage_humidity_pct: float | None = None, expected_price: float | None = None,
               expected_in_days: int | None = None) -> dict:
        self._check(crop, market_id)
        if (expected_price is None) != (expected_in_days is None):
            raise AdviceError("Give both the expected price and the number of days, or neither")
        if expected_in_days is not None and expected_in_days not in HORIZONS:
            raise AdviceError(f"Expected-price days must be one of {list(HORIZONS)}")
        latest = self.latest.loc[(crop, market_id)]
        default = DEFAULT_ASSUMPTIONS.get(crop, StorageAssumption(0.01, 2.0))
        base_loss = default.daily_loss_rate if daily_loss_rate is None else daily_loss_rate
        # Optional crop condition (photo stage, temperature, humidity) scales the loss rate; see condition.py.
        loss, loss_factors = adjusted_loss_rate(crop, base_loss, daily_loss_rate is not None, ripeness,
                                                storage_temp_c, storage_humidity_pct)
        a = StorageAssumption(loss, default.daily_cost_per_kg if daily_cost_per_kg is None else daily_cost_per_kg)

        observed = float(latest["price"])
        price = observed if price_today is None else float(price_today)
        if price_today is None:
            row = latest.copy()
        else:  # an entered price is a new observation today: rebuild its features exactly as in training
            series = self.clean[(self.clean["product"] == crop) & (self.clean["market_id"] == market_id)]
            row = asof_feature_row(series, today or date.today(), price)

        frame = pd.DataFrame([{**row.to_dict(), "product": crop, "horizon": h} for h in HORIZONS])
        learned_pred = self.learned.predict(make_matrix(frame, NUMERIC, CATEGORICAL, self.learned_columns))
        use_baseline = model == "baseline"  # "selected" and the older alias "learned" both mean the trained model
        demo = (crop, market_id, float(quantity_kg), None if price_today is None else float(price_today), ripeness) ==             tuple(DEMO_SCENARIO.values())

        options = [{"horizon": 0, "label": "Sell today", "forecast_price": price, "net_per_kg": price,
                    "total_rwf": price * quantity_kg, "gain_vs_now_rwf": 0.0}]
        for h, lp in zip(HORIZONS, learned_pred):
            forecast = price if use_baseline else float(lp)
            # The farmer's own expected price (e.g. a trader's promise) replaces the forecast for that day only.
            own = expected_in_days == h
            if own:
                forecast = float(expected_price)
            elif demo:
                forecast = DEMO_FORECAST[h]
            net = float(net_revenue_if_wait(forecast, h, a))
            q = self.interval_radius[(crop, h, str(moved_flag(pd.Series([row["previous_relative_change"]]))[0]))]
            breakeven = (price + a.daily_cost_per_kg * h) / max(1 - a.daily_loss_rate * h, 1e-9)
            chance, n = self._chance_reaches(crop, market_id, h, breakeven / price)
            options.append({
                "horizon": h, "label": f"Wait {h} day{'s' if h > 1 else ''}",
                "forecast_price": forecast, "forecast_low": forecast * float(np.exp(-q)), "forecast_high": forecast * float(np.exp(q)),
                "forecast_source": "farmer" if own else "model",
                "interval_level": INTERVAL_LEVEL,
                "selected_forecast": float(lp), "baseline_forecast": price, "learned_forecast": float(lp),
                "net_per_kg": net, "total_rwf": net * quantity_kg, "gain_vs_now_rwf": (net - price) * quantity_kg,
                "breakeven_price": breakeven, "chance_wait_pays_pct": chance, "history_cases": n,
            })

        best = max(options[1:], key=lambda o: o["net_per_kg"])
        wait = best["net_per_kg"] > price + margin_per_kg
        if wait:
            headline = f"Wait {best['horizon']} day{'s' if best['horizon'] > 1 else ''}"
            what = "The price you expect" if best["forecast_source"] == "farmer" else "The forecast"
            reason = (f"{what} of {best['forecast_price']:.0f} RWF/kg in {best['horizon']} day(s) is above the "
                      f"break-even price of {best['breakeven_price']:.0f} RWF/kg, so waiting is expected to earn "
                      f"about {best['gain_vs_now_rwf']:,.0f} RWF more for {quantity_kg:,.0f} kg.")
        else:
            nxt = options[1]
            headline = "Sell now"
            reason = (f"Storage loss and cost mean that waiting 1 day only pays if the price reaches "
                      f"{nxt['breakeven_price']:.0f} RWF/kg. The forecast does not expect that "
                      f"(historically it happened in {nxt['chance_wait_pays_pct']:.0f}% of cases).")

        age = (pd.Timestamp(self.data_through) - latest["observed_date"]).days
        warnings = self._warnings(crop, market_id, latest, row, observed, price, price_today is not None, today)
        if crop == "Tomato" and storage_temp_c is not None and storage_temp_c < CHILLING_TEMP_C:
            warnings.append({"code": "CHILLING_RISK", "message": (
                f"Tomatoes stored below {CHILLING_TEMP_C:.0f} °C can suffer chilling damage: they may not ripen "
                f"properly and can rot quickly once taken out. Colder storage is not counted as slowing losses.")})
        return {
            "crop": crop, "market_id": market_id, "location": latest["location"], "region": str(latest["region"]).title(),
            "quantity_kg": quantity_kg, "price_today": price,
            "price_source": "entered" if price_today is not None else "latest_observed",
            "observed_price": observed, "observed_date": latest["observed_date"].date().isoformat(),
            "observation_age_days": int(age), "data_through": self.data_through,
            "recommendation": "WAIT" if wait else "SELL_NOW", "best_horizon": best["horizon"] if wait else 0,
            "headline": headline, "reason": reason, "options": options,
            "expected_price_used": expected_price is not None,
            "assumptions": {"daily_loss_rate": a.daily_loss_rate, "daily_cost_per_kg": a.daily_cost_per_kg,
                            "base_daily_loss_rate": base_loss,
                            "loss_rate_source": "entered" if daily_loss_rate is not None else "default",
                            "loss_rate_factors": loss_factors},
            "model_used": BASELINE_MODEL if use_baseline else SELECTED_MODEL,
            "warnings": warnings,
        }

    # ---------------------------------------------------------------- helpers
    def _check(self, crop: str, market_id: str) -> None:
        if crop not in self.latest.index.get_level_values(0):
            raise AdviceError(f"Unknown crop '{crop}'")
        if (crop, market_id) not in self.latest.index:
            raise AdviceError(f"No price data for {crop} at market '{market_id}'")

    def _warnings(self, crop: str, market_id: str, latest: pd.Series, row: pd.Series, observed: float, price: float,
                  entered: bool, today: date | None) -> list[dict]:
        """Conditions under which Phases 3c and 3e measured the advice to be less reliable."""
        out = []
        days_old = ((today or date.today()) - latest["observed_date"].date()).days
        if not entered and days_old > STALE_DAYS:
            out.append({"code": "STALE_PRICE", "message": (
                f"The last reported price for this market is {days_old} days old. Prices move about 12% in a week on "
                f"average, so enter today's price for reliable advice.")})
        elif not entered:
            out.append({"code": "PRICE_NOT_ENTERED", "message": (
                f"This uses the last published report ({max(days_old, 0)} day(s) old), not today's price. Reports reach "
                f"the data feed 1-3 days late; forecasts made this way were about {UNENTERED_MAE[1]} RWF/kg off in testing, "
                f"against {UNENTERED_MAE[0]} with today's price. Enter the price you are offered today.")})
        if entered and abs(price / observed - 1) > ENTERED_PRICE_JUMP:
            out.append({"code": "PRICE_FAR_FROM_REPORT", "message": (
                f"The price you entered is {100 * (price / observed - 1):+.0f}% away from the last report "
                f"({observed:.0f} RWF/kg). Check it: a 10% error in this price roughly doubles the forecast error.")})
        lo, hi = self.limits["price_range"][crop]
        if not lo <= price <= hi:
            out.append({"code": "OUTSIDE_HISTORY", "message": (
                f"{price:.0f} RWF/kg is outside every {crop.lower()} price in the data ({lo:.0f} to {hi:.0f}). "
                f"The forecast and range have not been tested at this level.")})
        n_obs = self.limits["market_obs"].get((crop, market_id), 0)
        if n_obs < MIN_MARKET_OBS:
            out.append({"code": "THIN_HISTORY", "message": (
                f"This market has only {n_obs} price reports, so the waiting statistics use all {crop.lower()} markets.")})
        prev = row.get("previous_relative_change")
        if pd.notna(prev) and abs(prev) > RECENT_MOVE:
            out.append({"code": "RECENT_MOVE", "message": (
                f"The price moved {100 * prev:+.0f}% at the previous report. After a move, prices are harder to predict "
                f"(typical error is about 60-75% higher).")})
        vol = row.get("trailing_7d_std")
        if pd.notna(vol) and vol / price > self.limits["volatile_rel_std"]:
            out.append({"code": "VOLATILE_MARKET", "message": (
                "Prices at this market have been unusually unstable this week; treat the range as a minimum.")})
        return out

    def _chance_reaches(self, crop: str, market_id: str, horizon: int, ratio: float) -> tuple[float, int]:
        """Share of past cases where the price h days later was at least ``ratio`` times the origin price."""
        local = self.ratios.get((crop, horizon, market_id), np.empty(0))
        use = local if len(local) >= MIN_LOCAL_HISTORY else self.ratios.get((crop, horizon), np.empty(0))
        if len(use) == 0:
            return float("nan"), 0
        at_least = len(use) - np.searchsorted(use, ratio, side="left")  # count of ratios >= ratio
        return float(100 * at_least / len(use)), int(len(use))
