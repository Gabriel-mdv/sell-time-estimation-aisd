"""Crop condition -> daily storage loss rate.

The farmer can describe the lot by picking the photo that looks most like it (five stages
per crop) and, if known, the storage temperature and humidity. Each input scales the crop's
default daily loss rate.

**These multipliers are planning assumptions, not measurements.** They follow general
post-harvest rules of thumb (riper or older produce decays faster; decay roughly doubles
for every 10 °C warmer; dry air dehydrates carrots fastest; tomatoes are damaged by chilling
below about 10 °C). They were not estimated from this project's price data, and they should
be replaced by measured losses from a field study. Every input is optional; with none of
them the advisor uses the default rate, exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    key: str
    label: str
    hint: str
    multiplier: float  # applied to the crop's daily loss rate


# Five stages per crop, in order. Tomatoes ripen after harvest; carrots do not, so their
# stages describe freshness. The default loss rate corresponds to the middle stage (x1.0).
STAGES: dict[str, tuple[Stage, ...]] = {
    "Tomato": (
        Stage("green", "Green", "Fully green and hard", 0.5),
        Stage("turning", "Turning", "First yellow or pink at the bottom", 0.75),
        Stage("half_red", "Half red", "About half the skin is pink or red", 1.0),
        Stage("red", "Red and firm", "Fully red, still firm when pressed", 1.5),
        Stage("very_ripe", "Very ripe", "Deep red and soft, may have splits", 2.5),
    ),
    "Carrot": (
        Stage("crisp", "Fresh and crisp", "Just harvested, snaps cleanly", 0.6),
        Stage("firm", "Firm", "Firm and bright; leaves may be wilting", 1.0),
        Stage("bendy", "Slightly bendy", "Bends a little before it breaks", 1.5),
        Stage("limp", "Limp", "Bends easily, skin wrinkling", 2.5),
        Stage("spoiling", "Soft spots", "Soft or dark patches, hairy roots or sprouts", 4.0),
    ),
}

REFERENCE_TEMP_C = 20.0       # the default loss rates assume ordinary ambient storage
Q10 = 2.0                     # decay roughly doubles for every 10 °C warmer
MIN_TEMP_C = {"Tomato": 10.0, "Carrot": 0.0}  # no further benefit below this (tomatoes: chilling injury)
REFERENCE_HUMIDITY = 70.0     # % relative humidity assumed by the default rates
HUMIDITY_SENSITIVITY = {"Tomato": 1.0, "Carrot": 2.0}  # carrots lose water fastest in dry air
TOMATO_MOULD_HUMIDITY = 95.0  # above this, mould offsets the benefit of moist air for tomatoes
MAX_DAILY_LOSS = 0.25         # same upper bound the API accepts for an entered rate
CHILLING_TEMP_C = 10.0


class ConditionError(ValueError):
    """Raised for a ripeness stage that does not exist for the crop."""


def stages_for(crop: str) -> list[dict]:
    return [{"key": s.key, "label": s.label, "hint": s.hint, "multiplier": s.multiplier}
            for s in STAGES.get(crop, ())]


def temperature_multiplier(crop: str, temp_c: float) -> float:
    t = min(max(temp_c, MIN_TEMP_C.get(crop, 0.0)), 40.0)
    return Q10 ** ((t - REFERENCE_TEMP_C) / 10.0)


def humidity_multiplier(crop: str, humidity_pct: float) -> float:
    m = 1.0 + HUMIDITY_SENSITIVITY.get(crop, 1.0) * (REFERENCE_HUMIDITY - humidity_pct) / 100.0
    if crop == "Tomato" and humidity_pct > TOMATO_MOULD_HUMIDITY:
        m = max(m, 1.0)
    return min(max(m, 0.6), 2.0)


def adjusted_loss_rate(crop: str, base_rate: float, farmer_rate: bool, ripeness: str | None = None,
                       temp_c: float | None = None, humidity_pct: float | None = None) -> tuple[float, list[dict]]:
    """Daily loss rate for this lot, and the factors that produced it.

    ``farmer_rate`` is True when the farmer entered their own loss rate. That rate already
    reflects their storage, so temperature and humidity are then not applied a second time;
    the ripeness stage still is, because it describes this particular lot.
    """
    factors: list[dict] = []
    rate = base_rate
    if ripeness is not None:
        stage = next((s for s in STAGES.get(crop, ()) if s.key == ripeness), None)
        if stage is None:
            valid = ", ".join(s.key for s in STAGES.get(crop, ())) or "none"
            raise ConditionError(f"Unknown condition '{ripeness}' for {crop}; use one of: {valid}")
        rate *= stage.multiplier
        factors.append({"factor": "condition", "value": stage.label, "multiplier": stage.multiplier})
    if not farmer_rate and temp_c is not None:
        m = temperature_multiplier(crop, temp_c)
        rate *= m
        factors.append({"factor": "temperature", "value": f"{temp_c:g} °C", "multiplier": round(m, 3)})
    if not farmer_rate and humidity_pct is not None:
        m = humidity_multiplier(crop, humidity_pct)
        rate *= m
        factors.append({"factor": "humidity", "value": f"{humidity_pct:g} %", "multiplier": round(m, 3)})
    return min(rate, MAX_DAILY_LOSS), factors
