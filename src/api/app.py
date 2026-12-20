"""
This file is the prediction API (FastAPI).

Endpoints:
    GET  /health           is the service up, which model it serves, how fresh the data is
    POST /predict          probabilities for feature rows you send (no network needed)
    GET  /predict/latest   fetches the newest Binance candles and predicts for BTC and ETH
    GET  /docs             interactive documentation (FastAPI)

Every prediction carries the model name and version, so it traces back to one
saved model and, through MLflow, to the run that trained it.

The `signal` is long if P(up) > SIGNAL_THRESHOLD (default 0.50), else cash. The
backtest found no threshold that beats buy-and-hold after fees at the 1-hour
horizon, so the signal is for research and shadow mode, not for trading.

Run it with:
    uvicorn src.api.app:app --port 8000
(see src/api/loader.py for the environment variables that choose the model)
"""

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Callable, Literal

import httpx
import numpy as np
import polars as pl
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, create_model

from src.api.loader import LoadedModel, load_from_env
from src.features.features import FEATURE_COLUMNS, INTEGER_FEATURE_RANGES
from src.features.live import FeaturesUnavailable, get_live_features

log = logging.getLogger("api")

DEFAULT_THRESHOLD = 0.5
MAX_ROWS = 1000


def _feature_field(name: str):
    if name in INTEGER_FEATURE_RANGES:
        low, high = INTEGER_FEATURE_RANGES[name]
        return Annotated[int, Field(ge=low, le=high)], ...
    return Annotated[float, Field(allow_inf_nan=False)], ...


FeatureRow = create_model(
    "FeatureRow",
    symbol=(str | None, None),
    time=(datetime | None, None),
    **{name: _feature_field(name) for name in FEATURE_COLUMNS},
)


class PredictRequest(BaseModel):
    rows: list[FeatureRow] = Field(min_length=1, max_length=MAX_ROWS)


class Prediction(BaseModel):
    symbol: str | None
    time: datetime | None
    probabilities: dict[str, float]
    p_up: float
    signal: Literal["long", "cash"]
    on_the_hour: bool | None = Field(
        None, description="True if the row is on the hour, like every training row (live rows only)"
    )


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    registered_version: str | None
    threshold: float
    predictions: list[Prediction]


class Health(BaseModel):
    status: Literal["ok"]
    model_name: str
    model_version: str
    registered_version: str | None
    model_source: str
    trained_until: str | None
    beats_baselines: bool | None
    demo: bool = Field(False, description="True for the made-up-data model from src.api.demo_model")
    newest_feature_time: datetime | None
    started_at: datetime


def threshold_from_env() -> float:
    value = float(os.environ.get("SIGNAL_THRESHOLD", DEFAULT_THRESHOLD))
    if not 0 < value < 1:
        raise ValueError(f"SIGNAL_THRESHOLD must be between 0 and 1, not {value}")
    return value


def predict_rows(
    loaded: LoadedModel,
    X: np.ndarray,
    symbols: list,
    times: list,
    threshold: float,
    on_the_hour: list | None = None,
) -> PredictResponse:
    proba = loaded.predict_proba(X)
    up = loaded.class_names.index("up")
    predictions = [
        Prediction(
            symbol=symbols[i],
            time=times[i],
            probabilities=dict(zip(loaded.class_names, map(float, proba[i]))),
            p_up=float(proba[i, up]),
            signal="long" if proba[i, up] > threshold else "cash",
            on_the_hour=on_the_hour[i] if on_the_hour else None,
        )
        for i in range(len(X))
    ]
    return PredictResponse(
        model_name=loaded.name,
        model_version=loaded.version,
        registered_version=loaded.registered_version,
        threshold=threshold,
        predictions=predictions,
    )


def create_app(
    loader: Callable[[], LoadedModel] = load_from_env,
    live_features: Callable[[], pl.DataFrame] = get_live_features,
    threshold: float | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = loader()
        app.state.threshold = threshold if threshold is not None else threshold_from_env()
        app.state.started_at = datetime.now(timezone.utc)
        app.state.newest_feature_time = None
        log.info("serving %s version %s from %s", app.state.model.name, app.state.model.version,
                 app.state.model.source)
        yield

    app = FastAPI(title="market-pipeline-mlops", summary="Fee-aware direction model for BTC and ETH",
                  lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default answer echoes the bad input, which fails when it is
        # Infinity or NaN (not valid JSON); say where and why, without the value
        errors = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        """The bare address opens the interactive documentation."""
        return RedirectResponse("/docs")

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        state = request.app.state
        metadata = state.model.metadata
        final_test = metadata.get("final_test") or {}
        return Health(
            status="ok",
            model_name=state.model.name,
            model_version=state.model.version,
            registered_version=state.model.registered_version,
            model_source=state.model.source,
            trained_until=metadata.get("trained_on", {}).get("last_time"),
            beats_baselines=final_test.get("beats_baselines"),
            demo=bool(metadata.get("demo", False)),
            newest_feature_time=state.newest_feature_time,
            started_at=state.started_at,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        state = request.app.state
        X = np.array([[getattr(row, name) for name in FEATURE_COLUMNS] for row in body.rows], dtype=np.float64)
        return predict_rows(state.model, X, [r.symbol for r in body.rows], [r.time for r in body.rows],
                            state.threshold)

    # a plain `def`, so the blocking Binance calls run in FastAPI's thread pool
    @app.get("/predict/latest", response_model=PredictResponse)
    def predict_latest(request: Request) -> PredictResponse:
        state = request.app.state
        try:
            rows = live_features()
        except FeaturesUnavailable as exc:
            raise HTTPException(status_code=503, detail=f"no clean live features right now: {exc}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"could not fetch candles from Binance: {exc}") from exc

        state.newest_feature_time = rows["time"].max()
        times = rows["time"].to_list()
        return predict_rows(
            state.model,
            rows.select(FEATURE_COLUMNS).to_numpy().astype(np.float64),
            rows["symbol"].to_list(),
            times,
            state.threshold,
            on_the_hour=[t.minute == 0 for t in times],
        )

    return app


# the model is loaded when the server starts (lifespan), not on import
app = create_app()
