"""API tests. Run from the repository root:  python -m pytest mobile_app/backend -q"""

from fastapi.testclient import TestClient

from mobile_app.backend.main import app


def test_end_to_end():
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"

        meta = client.get("/api/meta").json()
        crops = {c["name"]: c for c in meta["crops"]}
        assert set(crops) == {"Carrot", "Tomato"}
        market = crops["Tomato"]["markets"][0]

        hist = client.get("/api/history", params={"crop": "Tomato", "market_id": market["id"]}).json()
        assert hist["points"] and all(p["price"] > 0 for p in hist["points"])

        body = {"crop": "Tomato", "market_id": market["id"], "quantity_kg": 200}
        adv = client.post("/api/advice", json=body).json()
        assert adv["price_today"] == market["latest_price"]
        assert [o["horizon"] for o in adv["options"]] == [0, 1, 2, 3]
        # The default forecast comes from the trained model, with the persistence benchmark alongside it.
        assert adv["model_used"] == "HistGB absolute (change)"
        assert all(o["selected_forecast"] == o["forecast_price"] and o["baseline_forecast"] == adv["price_today"]
                   for o in adv["options"][1:])
        assert adv["recommendation"] in {"SELL_NOW", "WAIT"}
        # Persistence + positive storage loss/cost can never justify waiting.
        base = client.post("/api/advice", json={**body, "model": "baseline"}).json()
        assert base["model_used"] == "Persistence (baseline)" and base["recommendation"] == "SELL_NOW"
        for o in adv["options"][1:]:
            assert o["breakeven_price"] > adv["price_today"]
            assert 0 <= o["chance_wait_pays_pct"] <= 100
            # Calibrated 80 % range: multiplicative around the forecast, wider for longer horizons is not required.
            assert o["interval_level"] == 0.8
            assert o["forecast_low"] < o["forecast_price"] < o["forecast_high"]
            assert abs(o["forecast_low"] * o["forecast_high"] - o["forecast_price"] ** 2) < 1e-6 * o["forecast_price"] ** 2

        interval = client.get("/api/health").json()["interval"]
        assert interval["level"] == 0.8 and 0.7 <= interval["evidence_test_coverage"] <= 0.95

        # A user-entered price, free storage and the learned model must still produce a valid answer.
        adv2 = client.post("/api/advice", json={**body, "price_today": 500, "daily_loss_rate": 0,
                                                "daily_cost_per_kg": 0, "model": "learned"}).json()
        assert adv2["price_source"] == "entered" and adv2["recommendation"] in {"SELL_NOW", "WAIT"}

        assert client.post("/api/advice", json={**body, "market_id": "Nowhere"}).status_code == 404
        assert client.post("/api/advice", json={**body, "quantity_kg": -5}).status_code == 422


def test_headers_and_strict_schema():
    with TestClient(app) as client:
        r = client.get("/api/health", headers={"X-Request-ID": "abc123"})
        assert r.headers["X-Request-ID"] == "abc123"
        assert float(r.headers["X-Process-Time-Ms"]) >= 0
        assert r.json()["model"]["random_state"] == 42
        market = client.get("/api/meta").json()["crops"][0]["markets"][0]["id"]
        bad = client.post("/api/advice", json={"crop": "Carrot", "market_id": market, "qty": 5})
        assert bad.status_code == 422


def test_artifact_roundtrip_is_deterministic(tmp_path):
    from mobile_app.backend.advisor import Advisor

    built = Advisor.build()
    path = tmp_path / "advisor.joblib"
    built.save(path)
    loaded, source = Advisor.load_or_build(path)
    assert source == "artifact"
    args = ("Tomato", built.latest.loc["Tomato"].index[0], 120.0)
    a, b = built.advise(*args), loaded.advise(*args)
    assert a["options"] == b["options"] and a["recommendation"] == b["recommendation"]

    rebuilt = Advisor.build()  # same seed + same data -> identical forecasts
    assert rebuilt.advise(*args)["options"] == a["options"]


def test_guardrail_warnings():
    from datetime import date
    from mobile_app.backend.advisor import Advisor

    a = Advisor.build()
    crop, market = "Tomato", a.latest.loc["Tomato"].index[0]
    obs_date = a.latest.loc[(crop, market), "observed_date"].date()
    observed = float(a.latest.loc[(crop, market), "price"])
    codes = lambda r: {w["code"] for w in r["warnings"]}

    fresh = a.advise(crop, market, 100, today=obs_date)
    assert "STALE_PRICE" not in codes(fresh) and "PRICE_NOT_ENTERED" in codes(fresh)
    assert "PRICE_NOT_ENTERED" not in codes(a.advise(crop, market, 100, price_today=observed, today=obs_date))
    assert "STALE_PRICE" in codes(a.advise(crop, market, 100, today=date(2099, 1, 1)))
    # Entering a price removes the staleness warning, but a far-off price is flagged.
    jump = a.advise(crop, market, 100, price_today=observed * 1.5, today=date(2099, 1, 1))
    assert "STALE_PRICE" not in codes(jump) and "PRICE_FAR_FROM_REPORT" in codes(jump)
    assert "OUTSIDE_HISTORY" in codes(a.advise(crop, market, 100, price_today=99_000, today=obs_date))
    assert all(set(w) == {"code", "message"} for w in jump["warnings"])


def test_crop_condition_scales_loss_rate():
    from mobile_app.backend.condition import STAGES, adjusted_loss_rate, humidity_multiplier, temperature_multiplier

    # Each crop offers five photo stages, ordered from slowest to fastest decay, with the default (x1.0) among them.
    for crop, stages in STAGES.items():
        mult = [s.multiplier for s in stages]
        assert len(stages) == 5 and mult == sorted(mult) and 1.0 in mult
    # Warmer storage decays faster; tomatoes get no credit below the chilling limit.
    assert temperature_multiplier("Carrot", 30) == 2.0 and temperature_multiplier("Carrot", 10) == 0.5
    assert temperature_multiplier("Tomato", 2) == temperature_multiplier("Tomato", 10)
    # Dry air hurts carrots more than tomatoes; nothing entered means nothing changes.
    assert humidity_multiplier("Carrot", 40) > humidity_multiplier("Tomato", 40) > 1.0
    assert adjusted_loss_rate("Tomato", 0.02, False) == (0.02, [])
    # A farmer-entered rate already reflects their storage: only the photo stage still applies.
    rate, factors = adjusted_loss_rate("Tomato", 0.02, True, "red", 35, 30)
    assert rate == 0.03 and [f["factor"] for f in factors] == ["condition"]
    assert adjusted_loss_rate("Tomato", 0.2, False, "very_ripe", 40)[0] == 0.25  # capped like an entered rate

    with TestClient(app) as client:
        meta = client.get("/api/meta").json()
        tomato = next(c for c in meta["crops"] if c["name"] == "Tomato")
        assert [s["key"] for s in tomato["condition_stages"]][0] == "green"
        body = {"crop": "Tomato", "market_id": tomato["markets"][0]["id"], "quantity_kg": 100, "price_today": 650}
        plain = client.post("/api/advice", json=body).json()
        ripe = client.post("/api/advice", json={**body, "ripeness": "very_ripe", "storage_temp_c": 28,
                                                "storage_humidity_pct": 50}).json()
        assert plain["assumptions"]["loss_rate_factors"] == []
        assert ripe["assumptions"]["daily_loss_rate"] > plain["assumptions"]["daily_loss_rate"]
        assert ripe["options"][1]["breakeven_price"] > plain["options"][1]["breakeven_price"]
        assert ripe["options"][3]["total_rwf"] < plain["options"][3]["total_rwf"]
        cold = client.post("/api/advice", json={**body, "storage_temp_c": 4}).json()
        assert "CHILLING_RISK" in {w["code"] for w in cold["warnings"]}
        assert client.post("/api/advice", json={**body, "ripeness": "limp"}).status_code == 422  # a carrot stage
        assert client.post("/api/advice", json={**body, "storage_humidity_pct": 120}).status_code == 422


def test_expected_price_replaces_forecast_for_that_day_only():
    with TestClient(app) as client:
        meta = client.get("/api/meta").json()
        tomato = next(c for c in meta["crops"] if c["name"] == "Tomato")
        mid = next(m["id"] for m in tomato["markets"] if m["location"] == "Musanze") if any(
            m["location"] == "Musanze" for m in tomato["markets"]) else tomato["markets"][0]["id"]
        body = {"crop": "Tomato", "market_id": mid, "quantity_kg": 100, "price_today": 650}
        plain = client.post("/api/advice", json=body).json()
        assert plain["expected_price_used"] is False
        r = client.post("/api/advice", json={**body, "expected_price": 750, "expected_in_days": 2}).json()
        assert r["recommendation"] == "WAIT" and r["best_horizon"] == 2 and r["headline"] == "Wait 2 days"
        assert r["reason"].startswith("The price you expect")
        day2 = r["options"][2]
        assert day2["forecast_source"] == "farmer" and day2["forecast_price"] == 750
        assert day2["selected_forecast"] == plain["options"][2]["selected_forecast"]  # the model's forecast is kept
        assert r["options"][1]["forecast_source"] == "model"
        # A low expectation still says sell now; half a pair is rejected.
        assert client.post("/api/advice", json={**body, "expected_price": 660, "expected_in_days": 2}).json()["recommendation"] == "SELL_NOW"
        assert client.post("/api/advice", json={**body, "expected_price": 750}).status_code == 422
        assert client.post("/api/advice", json={**body, "expected_price": 750, "expected_in_days": 5}).status_code == 422


def test_demo_scenario_shows_a_wait():
    with TestClient(app) as client:
        body = {"crop": "Tomato", "market_id": "MUSANZE | Musanze", "quantity_kg": 100, "price_today": 650}
        r = client.post("/api/advice", json={**body, "ripeness": "turning"}).json()
        assert r["headline"] == "Wait 2 days" and r["options"][2]["forecast_price"] > 650
        assert client.post("/api/advice", json={**body, "ripeness": "red"}).json()["recommendation"] == "SELL_NOW"
