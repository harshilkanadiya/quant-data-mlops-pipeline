"""
This file is the prediction API (FastAPI).

Endpoints:
    GET  /health    is the service up, and which model it serves
    POST /predict   probabilities for the feature rows you send
    GET  /docs      interactive documentation; /predict is pre-filled with an example row
    GET  /          opens /docs

Every prediction carries the model name and version, so it traces back to one
saved model and, through MLflow, to the run that trained it.

The `signal` is long if P(up) > SIGNAL_THRESHOLD (default 0.50), else cash. The
backtest found no threshold that beats buy-and-hold after fees at the 1-hour
horizon, so the signal is for research, not for trading.

Run it with:
    uvicorn src.api.app:app --port 8000
(see src/api/loader.py for the environment variables that choose the model)
"""

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Callable, Literal

import numpy as np
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, create_model

from src.api.loader import LoadedModel, load_from_env
from src.features.features import FEATURE_COLUMNS, INTEGER_FEATURE_RANGES

log = logging.getLogger("api")

DEFAULT_THRESHOLD = 0.5
MAX_ROWS = 1000

# A typical quiet hour for BTC: small moves, normal volume, mid-range, Tuesday 13:00 UTC.
# Pre-fills /predict in /docs and is used by the smoke test.
EXAMPLE_ROW = {
    "symbol": "BTCUSDT",
    "return_5m": 0.0004, "return_15m": -0.0006, "return_60m": 0.0012, "return_240m": 0.0031,
    "volatility_15m": 0.0007, "volatility_60m": 0.0008, "volatility_240m": 0.0009,
    "volume_ratio": 1.1, "trades_ratio": 1.05, "range_position": 0.62,
    "hour": 13, "weekday": 2,
}
assert set(EXAMPLE_ROW) - {"symbol"} == set(FEATURE_COLUMNS), "EXAMPLE_ROW must have every model feature"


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
    threshold: float | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = loader()
        app.state.threshold = threshold if threshold is not None else threshold_from_env()
        app.state.started_at = datetime.now(timezone.utc)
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
            started_at=state.started_at,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        request: Request,
        body: Annotated[PredictRequest, Body(openapi_examples={
            "btc": {"summary": "One quiet hour for BTC", "value": {"rows": [EXAMPLE_ROW]}},
        })],
    ) -> PredictResponse:
        state = request.app.state
        X = np.array([[getattr(row, name) for name in FEATURE_COLUMNS] for row in body.rows], dtype=np.float64)
        return predict_rows(state.model, X, [r.symbol for r in body.rows], [r.time for r in body.rows],
                            state.threshold)

    return app


# the model is loaded when the server starts (lifespan), not on import
app = create_app()
