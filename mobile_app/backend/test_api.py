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
        # Persistence + positive storage loss/cost can never justify waiting.
        assert adv["recommendation"] == "SELL_NOW"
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
    a, b = built.advise(*args, model="learned"), loaded.advise(*args, model="learned")
    assert a["options"] == b["options"] and a["recommendation"] == b["recommendation"]

    rebuilt = Advisor.build()  # same seed + same data -> identical forecasts
    assert rebuilt.advise(*args, model="learned")["options"] == a["options"]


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
