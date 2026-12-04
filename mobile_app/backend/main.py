"""HTTP API for the Multi-Crop Sell-Timing Advisor mobile app.

Run locally (from the repository root):
    python -m uvicorn mobile_app.backend.main:app --reload --host 0.0.0.0 --port 8000

Environment variables (all optional; the service needs no secrets):
    MODEL_ARTIFACT   path of a pre-built advisor (default: artifacts/advisor.joblib)
    ALLOWED_ORIGINS  comma-separated CORS origins (default: *)
    LOG_LEVEL        INFO (default), DEBUG, WARNING ...
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator
from threadpoolctl import threadpool_limits

from .advisor import ROOT, AdviceError, Advisor
from .condition import ConditionError

# Each request predicts only 3 rows; OpenMP thread start-up per tree costs more than it saves and
# oversubscribes the CPU under concurrent requests (measured: 35 ms -> 7 ms per prediction).
threadpool_limits(1)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(message)s")
log = logging.getLogger("advisor.api")

ARTIFACT = os.environ.get("MODEL_ARTIFACT", str(ROOT / "artifacts" / "advisor.joblib"))
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.perf_counter()
    advisor, source = Advisor.load_or_build(ARTIFACT)
    state.update(advisor=advisor, model_source=source, startup_seconds=round(time.perf_counter() - t0, 2),
                 started_at=time.time())
    log.info(json.dumps({"event": "startup", "model_source": source, "startup_seconds": state["startup_seconds"],
                         **advisor.info}))
    yield
    state.clear()


app = FastAPI(title="Multi-Crop Sell-Timing Advisor API", version="1.8.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    """One structured log line per request, with server-side latency (also returned as a header)."""
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        ms = round((time.perf_counter() - t0) * 1000, 2)
        log.info(json.dumps({"event": "request", "id": rid, "method": request.method, "path": request.url.path,
                             "status": status, "ms": ms}))
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-Ms"] = str(ms)
    return response


class AdviceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject misspelled fields instead of silently ignoring them

    crop: str = Field(min_length=1, max_length=40, examples=["Tomato"])
    market_id: str = Field(min_length=1, max_length=120, examples=["BURERA | Kirambo"])
    quantity_kg: float = Field(100.0, gt=0, le=1_000_000)
    price_today: float | None = Field(None, gt=0, le=100_000, description="Price offered today; defaults to the latest observed price")
    daily_loss_rate: float | None = Field(None, ge=0, le=0.25, description="Share of the lot lost per day of storage")
    daily_cost_per_kg: float | None = Field(None, ge=0, le=1_000, description="Storage cost in RWF per kg per day")
    model: Literal["selected", "baseline", "learned"] = Field(
        "selected", description="selected = trained HistGB model (default); baseline = persistence benchmark; learned = alias of selected")
    # Optional crop condition; each scales the daily loss rate (planning assumptions, see condition.py).
    ripeness: str | None = Field(None, max_length=20, examples=["red"],
                                 description="Condition stage key from /api/meta crops[].condition_stages (the photo that looks most like the crop)")
    storage_temp_c: float | None = Field(None, ge=-5, le=50, description="Storage temperature in °C, if known")
    storage_humidity_pct: float | None = Field(None, ge=0, le=100, description="Storage relative humidity in %, if known")
    # Optional: a price the farmer expects on a given day (e.g. a trader's promise); replaces the forecast for that day.
    expected_price: float | None = Field(None, gt=0, le=100_000, description="Price the farmer expects, RWF/kg")
    expected_in_days: int | None = Field(None, ge=1, le=3, description="Day (1-3) on which the farmer expects that price")

    @model_validator(mode="after")
    def _expected_pair(self):
        if (self.expected_price is None) != (self.expected_in_days is None):
            raise ValueError("give both expected_price and expected_in_days, or neither")
        return self


def advisor() -> Advisor:
    return state["advisor"]


@app.get("/")
def root():
    return {"service": app.title, "docs": "/docs", "health": "/api/health"}


@app.get("/api/health")
def health():
    a = advisor()
    return {
        "status": "ok",
        "version": app.version,
        "data_through": a.data_through,
        "model_source": state["model_source"],
        "startup_seconds": state["startup_seconds"],
        "uptime_seconds": round(time.time() - state["started_at"], 1),
        "model": {k: a.info.get(k) for k in ("data_fingerprint", "built_at", "random_state", "sklearn_version", "learned_features")},
        "interval": a.info.get("interval"),
    }


@app.get("/api/meta")
def meta():
    return advisor().meta()


@app.get("/api/history")
def history(crop: str, market_id: str, days: int = Query(90, ge=7, le=730)):
    try:
        return {"crop": crop, "market_id": market_id, "points": advisor().history(crop, market_id, days)}
    except AdviceError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/advice")
def advice(req: AdviceRequest):
    try:
        return advisor().advise(**req.model_dump())
    except ConditionError as exc:  # a valid crop/market but a condition stage that crop does not have
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AdviceError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
