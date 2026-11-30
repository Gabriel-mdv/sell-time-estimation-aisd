"""Sell-timing advisor service built on the project's Phase 2/3 code.

On start-up it rebuilds the leakage-safe dataset from ``data/raw`` with the same
functions the notebooks use, fits the best learned model from the Phase 3
tournament (HistGB, absolute loss, predicting the *change*) as a second opinion,
and calibrates a split-conformal 80 % prediction interval per crop and horizon
(Phase 3b notebook) so the app's price range has a tested coverage level.
"""

from __future__ import annotations

import hashlib
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
    CALENDAR_FEATURES,
    CORE_FEATURES,
    LAG_FEATURES,
    MARKET_CONTEXT_FEATURES,
    ROLLING_FEATURES,
    ResidualModel,
    StorageAssumption,
    add_market_context,
    make_matrix,
    net_revenue_if_wait,
)
from src.evaluation import relative_conformal_radii, relative_interval_report  # noqa: E402
from src.transformers import (  # noqa: E402
    apply_training_eligibility,
    build_asof_examples,
    build_history_features,
    chronological_split,
    clean_market_prices,
    load_raw_exports,
)

HORIZONS = (1, 2, 3)
NUMERIC = CORE_FEATURES + LAG_FEATURES + ROLLING_FEATURES + CALENDAR_FEATURES + MARKET_CONTEXT_FEATURES
CATEGORICAL = ["product"]

# Same planning assumptions as the Phase 3 notebook (assumptions, not measurements).
DEFAULT_ASSUMPTIONS = {
    "Tomato": StorageAssumption(daily_loss_rate=0.020, daily_cost_per_kg=3.0),
    "Carrot": StorageAssumption(daily_loss_rate=0.005, daily_cost_per_kg=1.0),
}
SELECTED_MODEL = "Persistence (baseline)"
LEARNED_MODEL = "HistGB absolute (change)"
MIN_LOCAL_HISTORY = 30  # below this, the "chance waiting pays" uses all markets for the crop
RAW_DIR = ROOT / "data" / "raw"
RANDOM_STATE = 42
INTERVAL_LEVEL = 0.80  # nominal coverage of the forecast range shown in the app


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
    interval_radius: dict[tuple[str, int], float]  # conformal radius on |log(actual / forecast)|
    info: dict = field(default_factory=dict)
    # Pre-computed at build time so a request does no DataFrame scans:
    ratios: dict[tuple, np.ndarray] = field(default_factory=dict)  # sorted target/price ratios
    meta_cache: dict | None = None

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
                        and obj.info.get("sklearn_version") == sklearn.__version__)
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

        learned = ResidualModel(HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.03, max_iter=150, max_depth=3,
            min_samples_leaf=40, random_state=RANDOM_STATE), "delta")
        X = make_matrix(examples, NUMERIC, CATEGORICAL)
        learned.fit(X, examples["target_price"])

        # Split-conformal 80 % interval for the persistence forecast (Phase 3b notebook).
        # Evidence: calibrated on validation, scored on test. Deployed: the same procedure rolled
        # forward, calibrated on everything after the training period (validation + test).
        split, _ = apply_training_eligibility(chronological_split(examples), minimum_pairs=20)
        val, test = split.validation.assign(pred=split.validation["price"]), split.test.assign(pred=split.test["price"])
        evidence = relative_interval_report(test, "pred", relative_conformal_radii(val, "pred", INTERVAL_LEVEL)).iloc[-1]
        radius = relative_conformal_radii(pd.concat([val, test]), "pred", INTERVAL_LEVEL)
        for crop in examples["product"].unique():  # fallback for any crop/horizon without calibration data
            crop_r = [v for (c, _), v in radius.items() if c == crop]
            for h in HORIZONS:
                radius.setdefault((crop, h), max(crop_r) if crop_r else float(np.log(1.25)))
        info = {
            "data_fingerprint": data_fingerprint(raw_dir),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "build_seconds": round(time.perf_counter() - t0, 2),
            "random_state": RANDOM_STATE,
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "n_examples": int(len(examples)),
            "n_test_examples": int(len(test)),
            "interval": {
                "level": INTERVAL_LEVEL,
                "method": "split conformal on |log(actual/forecast)| per crop and horizon",
                "evidence_test_coverage": round(float(evidence["coverage"]), 4),
                "calibration_rows": int(len(val) + len(test)),
                "radius_pct": {f"{c}|{h}": round(100 * (np.exp(v) - 1), 2) for (c, h), v in sorted(radius.items())},
            },
        }
        ratio = examples["target_price"] / examples["price"]
        ratios = {(p, int(h)): np.sort(r.to_numpy()) for (p, h), r in ratio.groupby([examples["product"], examples["horizon"]])}
        ratios |= {(p, int(h), m): np.sort(r.to_numpy())
                   for (p, h, m), r in ratio.groupby([examples["product"], examples["horizon"], examples["market_id"]])}

        advisor = cls(clean, examples, latest, learned, X.columns, radius, info, ratios)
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
                          "default_daily_cost_per_kg": a.daily_cost_per_kg})
        return {"data_through": self.data_through, "crops": crops, "horizons": list(HORIZONS),
                "selected_model": SELECTED_MODEL, "learned_model": LEARNED_MODEL,
                "source": "TangaBid / Esoko Rwanda farmgate prices (RWF/kg)"}

    def history(self, crop: str, market_id: str, days: int = 90) -> list[dict]:
        self._check(crop, market_id)
        s = self.clean[(self.clean["product"] == crop) & (self.clean["market_id"] == market_id)]
        s = s[s["observed_date"] > s["observed_date"].max() - pd.Timedelta(days=days)]
        return [{"date": d.date().isoformat(), "price": float(p)} for d, p in zip(s["observed_date"], s["price"])]

    def advise(self, crop: str, market_id: str, quantity_kg: float = 100.0, price_today: float | None = None,
               daily_loss_rate: float | None = None, daily_cost_per_kg: float | None = None,
               model: str = "selected", margin_per_kg: float = 0.0) -> dict:
        self._check(crop, market_id)
        row = self.latest.loc[(crop, market_id)].copy()
        default = DEFAULT_ASSUMPTIONS.get(crop, StorageAssumption(0.01, 2.0))
        a = StorageAssumption(default.daily_loss_rate if daily_loss_rate is None else daily_loss_rate,
                              default.daily_cost_per_kg if daily_cost_per_kg is None else daily_cost_per_kg)

        observed = float(row["price"])
        price = observed if price_today is None else float(price_today)
        if price_today is not None:  # keep the derived features consistent with the entered price
            row["price"] = price
            if pd.notna(row["lag_1_price"]):
                row["previous_relative_change"] = price / row["lag_1_price"] - 1
            row["gap_to_crop"] = price / row["crop_day_mean"] - 1

        frame = pd.DataFrame([{**row.to_dict(), "product": crop, "horizon": h} for h in HORIZONS])
        learned_pred = self.learned.predict(make_matrix(frame, NUMERIC, CATEGORICAL, self.learned_columns))

        options = [{"horizon": 0, "label": "Sell today", "forecast_price": price, "net_per_kg": price,
                    "total_rwf": price * quantity_kg, "gain_vs_now_rwf": 0.0}]
        for h, lp in zip(HORIZONS, learned_pred):
            forecast = price if model == "selected" else float(lp)
            net = float(net_revenue_if_wait(forecast, h, a))
            q = self.interval_radius[(crop, h)]
            breakeven = (price + a.daily_cost_per_kg * h) / max(1 - a.daily_loss_rate * h, 1e-9)
            chance, n = self._chance_reaches(crop, market_id, h, breakeven / price)
            options.append({
                "horizon": h, "label": f"Wait {h} day{'s' if h > 1 else ''}",
                "forecast_price": forecast, "forecast_low": forecast * float(np.exp(-q)), "forecast_high": forecast * float(np.exp(q)),
                "interval_level": INTERVAL_LEVEL,
                "selected_forecast": price, "learned_forecast": float(lp),
                "net_per_kg": net, "total_rwf": net * quantity_kg, "gain_vs_now_rwf": (net - price) * quantity_kg,
                "breakeven_price": breakeven, "chance_wait_pays_pct": chance, "history_cases": n,
            })

        best = max(options[1:], key=lambda o: o["net_per_kg"])
        wait = best["net_per_kg"] > price + margin_per_kg
        if wait:
            headline = f"Wait {best['horizon']} day{'s' if best['horizon'] > 1 else ''}"
            reason = (f"The forecast of {best['forecast_price']:.0f} RWF/kg in {best['horizon']} day(s) is above the "
                      f"break-even price of {best['breakeven_price']:.0f} RWF/kg, so waiting is expected to earn "
                      f"about {best['gain_vs_now_rwf']:,.0f} RWF more for {quantity_kg:,.0f} kg.")
        else:
            nxt = options[1]
            headline = "Sell now"
            reason = (f"Storage loss and cost mean that waiting 1 day only pays if the price reaches "
                      f"{nxt['breakeven_price']:.0f} RWF/kg. The forecast does not expect that "
                      f"(historically it happened in {nxt['chance_wait_pays_pct']:.0f}% of cases).")

        age = (pd.Timestamp(self.data_through) - row["observed_date"]).days
        return {
            "crop": crop, "market_id": market_id, "location": row["location"], "region": str(row["region"]).title(),
            "quantity_kg": quantity_kg, "price_today": price,
            "price_source": "entered" if price_today is not None else "latest_observed",
            "observed_price": observed, "observed_date": row["observed_date"].date().isoformat(),
            "observation_age_days": int(age), "data_through": self.data_through,
            "recommendation": "WAIT" if wait else "SELL_NOW", "best_horizon": best["horizon"] if wait else 0,
            "headline": headline, "reason": reason, "options": options,
            "assumptions": {"daily_loss_rate": a.daily_loss_rate, "daily_cost_per_kg": a.daily_cost_per_kg},
            "model_used": SELECTED_MODEL if model == "selected" else LEARNED_MODEL,
        }

    # ---------------------------------------------------------------- helpers
    def _check(self, crop: str, market_id: str) -> None:
        if crop not in self.latest.index.get_level_values(0):
            raise AdviceError(f"Unknown crop '{crop}'")
        if (crop, market_id) not in self.latest.index:
            raise AdviceError(f"No price data for {crop} at market '{market_id}'")

    def _chance_reaches(self, crop: str, market_id: str, horizon: int, ratio: float) -> tuple[float, int]:
        """Share of past cases where the price h days later was at least ``ratio`` times the origin price."""
        local = self.ratios.get((crop, horizon, market_id), np.empty(0))
        use = local if len(local) >= MIN_LOCAL_HISTORY else self.ratios.get((crop, horizon), np.empty(0))
        if len(use) == 0:
            return float("nan"), 0
        at_least = len(use) - np.searchsorted(use, ratio, side="left")  # count of ratios >= ratio
        return float(100 * at_least / len(use)), int(len(use))
