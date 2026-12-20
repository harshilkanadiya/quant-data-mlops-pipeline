"""
Tests for the prediction API (src/api). A small model is trained on made-up
data, saved to a temporary folder and served through FastAPI's test client.
Live Binance calls are replaced by a fake.
"""

import json
import os
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from src.api import loader
from src.api.app import create_app
from src.features.features import FEATURE_COLUMNS
from src.features.live import LIVE_COLUMNS, FeaturesUnavailable
from src.models import models, train
from src.models.data import CLASS_NAMES
from tests.test_models import make_rows

UTC = timezone.utc
ON_THE_HOUR = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def dev() -> pl.DataFrame:
    return make_rows(datetime(2024, 1, 1, tzinfo=UTC), hours=24 * 60, seed=1)


@pytest.fixture(scope="module")
def saved_model(dev, tmp_path_factory) -> train.Path:
    """A small LightGBM model saved the way src.models.train saves it."""
    patch = pytest.MonkeyPatch()
    patch.setattr(models, "MAX_TREES", 40)
    patch.setattr(models, "STOP_ROUNDS", 5)
    try:
        version_dir, _, _ = train.train_and_save(dev, out_dir=tmp_path_factory.mktemp("models"))
    finally:
        patch.undo()
    return version_dir


def live_rows(dev: pl.DataFrame, time: datetime = ON_THE_HOUR) -> pl.DataFrame:
    """Two live feature rows (BTC, ETH) shaped like src.features.live output."""
    return realistic(dev.head(2)).with_columns(
        pl.lit(time).dt.cast_time_unit("ms").alias("time"), pl.lit(100.0).alias("close")
    ).select(LIVE_COLUMNS)


def make_client(saved_model, live=None, threshold=0.5) -> TestClient:
    app = create_app(
        loader=lambda: loader.load_from_dir(saved_model),
        live_features=live or (lambda: pytest.fail("live features were not expected")),
        threshold=threshold,
    )
    return TestClient(app)


def realistic(rows: pl.DataFrame) -> pl.DataFrame:
    """The made-up rows have random numbers for hour and weekday; give them real ones."""
    return rows.with_columns(pl.lit(12, pl.Int8).alias("hour"), pl.lit(3, pl.Int8).alias("weekday"))


def feature_payload(dev: pl.DataFrame, n: int = 3) -> dict:
    return {"rows": realistic(dev.head(n)).select("symbol", *FEATURE_COLUMNS).to_dicts()}


def payload_X(payload: dict) -> np.ndarray:
    return np.array([[row[name] for name in FEATURE_COLUMNS] for row in payload["rows"]], dtype=np.float64)


# ---------- /health ----------

def test_health_reports_the_served_model(saved_model):
    with make_client(saved_model) as client:
        body = client.get("/health").json()
    metadata = json.loads((saved_model / train.METADATA_FILE).read_text())
    assert body["status"] == "ok"
    assert body["model_name"] == "lightgbm"
    assert body["model_version"] == metadata["version"]
    assert body["model_source"] == str(saved_model)
    assert body["trained_until"] == metadata["trained_on"]["last_time"]
    assert body["beats_baselines"] is None          # this model was never scored on the final test
    assert body["newest_feature_time"] is None      # no live prediction yet
    assert body["demo"] is False


# ---------- POST /predict ----------

def test_predict_returns_the_models_probabilities_with_its_version(saved_model, dev):
    payload = feature_payload(dev)
    with make_client(saved_model) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()

    model, metadata = train.load_model(saved_model)
    expected = train.predict_proba(model, payload_X(payload))
    assert body["model_version"] == metadata["version"]
    assert len(body["predictions"]) == 3
    for row, proba in zip(body["predictions"], expected):
        assert list(row["probabilities"]) == CLASS_NAMES
        assert list(row["probabilities"].values()) == pytest.approx(proba.tolist())
        assert row["p_up"] == pytest.approx(row["probabilities"]["up"])
        assert sum(row["probabilities"].values()) == pytest.approx(1.0)
        assert row["on_the_hour"] is None


def test_the_signal_follows_the_threshold(saved_model, dev):
    for threshold, signal in ((0.0001, "long"), (0.9999, "cash")):
        with make_client(saved_model, threshold=threshold) as client:
            body = client.post("/predict", json=feature_payload(dev)).json()
        assert body["threshold"] == threshold
        assert {row["signal"] for row in body["predictions"]} == {signal}


@pytest.mark.parametrize("change", [
    lambda row: row.pop("return_60m"),                  # a feature is missing
    lambda row: row.update(hour=24),                    # out of range
    lambda row: row.update(weekday=0),                  # polars weekdays are 1..7
    lambda row: row.update(volatility_60m="high"),      # not a number
    lambda row: row.update(return_5m=float("inf")),     # not finite
    lambda row: row.update(range_position=float("nan")),
])
def test_bad_feature_rows_are_rejected(saved_model, dev, change):
    payload = feature_payload(dev, n=1)
    change(payload["rows"][0])
    with make_client(saved_model) as client:
        response = client.post("/predict", content=json.dumps(payload), headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:3] == ["body", "rows", 0]   # says which row is wrong


def test_an_empty_request_is_rejected(saved_model):
    with make_client(saved_model) as client:
        assert client.post("/predict", json={"rows": []}).status_code == 422


# ---------- GET /predict/latest ----------

def test_latest_predicts_from_live_features_and_updates_health(saved_model, dev):
    with make_client(saved_model, live=lambda: live_rows(dev)) as client:
        body = client.get("/predict/latest").json()
        health = client.get("/health").json()

    assert [row["symbol"] for row in body["predictions"]] == dev.head(2)["symbol"].to_list()
    assert all(row["on_the_hour"] for row in body["predictions"])
    assert datetime.fromisoformat(body["predictions"][0]["time"]) == ON_THE_HOUR
    assert datetime.fromisoformat(health["newest_feature_time"]) == ON_THE_HOUR


def test_latest_flags_rows_that_are_not_on_the_hour(saved_model, dev):
    later = ON_THE_HOUR + timedelta(minutes=17)
    with make_client(saved_model, live=lambda: live_rows(dev, later)) as client:
        body = client.get("/predict/latest").json()
    assert not any(row["on_the_hour"] for row in body["predictions"])


def test_latest_answers_503_when_features_are_unavailable(saved_model):
    def unavailable():
        raise FeaturesUnavailable("ETHUSDT: the newest candle's look-back touches an outage")

    with make_client(saved_model, live=unavailable) as client:
        response = client.get("/predict/latest")
    assert response.status_code == 503
    assert "outage" in response.json()["detail"]


def test_latest_answers_502_when_binance_cannot_be_reached(saved_model):
    def unreachable():
        raise httpx.ConnectError("connection refused")

    with make_client(saved_model, live=unreachable) as client:
        assert client.get("/predict/latest").status_code == 502


# ---------- loading the model ----------

def test_a_model_trained_on_other_features_is_refused(saved_model, tmp_path):
    model, metadata = train.load_model(saved_model)
    metadata["feature_columns"] = FEATURE_COLUMNS[:-1]
    stale = train.save_model(model, {**metadata, "version": "stale"}, tmp_path)
    with pytest.raises(loader.ModelMismatch, match="retrain"):
        loader.load_from_dir(stale)


def test_the_service_does_not_start_without_a_model(tmp_path):
    app = create_app(loader=lambda: loader.load_from_dir(train.latest_version_dir(tmp_path)))
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass


def test_load_from_env_picks_the_folder_and_rejects_unknown_sources(saved_model):
    assert loader.load_from_env({"MODEL_DIR": str(saved_model)}).version == saved_model.name
    with pytest.raises(ValueError, match="MODEL_SOURCE"):
        loader.load_from_env({"MODEL_SOURCE": "s3"})


def test_an_invalid_threshold_stops_start_up(saved_model, monkeypatch):
    monkeypatch.setenv("SIGNAL_THRESHOLD", "1.5")
    app = create_app(loader=lambda: loader.load_from_dir(saved_model))
    with pytest.raises(ValueError, match="SIGNAL_THRESHOLD"):
        with TestClient(app):
            pass


def test_the_registry_model_is_served_with_its_registered_version(saved_model, dev, tmp_path):
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from src.models import tracking

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model, metadata = train.load_model(saved_model)
    tracking.log_final_model(model, metadata, saved_model, uri, tmp_path / "artifacts")

    app = create_app(loader=lambda: loader.load_from_env(
        {"MODEL_SOURCE": "registry", "MODEL_ALIAS": tracking.STAGING, "MLFLOW_TRACKING_URI": uri}
    ))
    with TestClient(app) as client:
        health = client.get("/health").json()
        payload = feature_payload(dev)
        body = client.post("/predict", json=payload).json()

    assert health["registered_version"] == "1"
    assert health["model_source"].endswith("@staging")
    assert body["registered_version"] == "1"
    assert [r["p_up"] for r in body["predictions"]] == pytest.approx(
        train.predict_proba(model, payload_X(payload))[:, CLASS_NAMES.index("up")].tolist()
    )


def test_the_bare_address_opens_the_documentation(saved_model):
    with make_client(saved_model) as client:
        response = client.get("/", follow_redirects=False)
        assert response.status_code == 307 and response.headers["location"] == "/docs"
        assert client.get("/").status_code == 200   # following the redirect lands on /docs
