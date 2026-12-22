"""
Tests for the final training step (src/models/train.py) and MLflow tracking
(src/models/tracking.py). All data is small and made up, nothing is downloaded,
and every file goes to a temporary folder.

Based on Yuva444's tests in commit 8e16486.
"""

import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from src.features.features import FEATURE_COLUMNS
from src.models import evaluate, models, train
from src.models.data import CLASS_NAMES, to_xy
from tests.test_models import make_rows

UTC = timezone.utc


@pytest.fixture(scope="module")
def dev() -> pl.DataFrame:
    return make_rows(datetime(2024, 1, 1, tzinfo=UTC), hours=24 * 120, seed=1)


@pytest.fixture(scope="module")
def test_period() -> pl.DataFrame:
    return make_rows(datetime(2024, 6, 1, tzinfo=UTC), hours=24 * 40, seed=2)


@pytest.fixture
def small_trees(monkeypatch):
    """Fewer trees so the boosting tests run in a second or two."""
    monkeypatch.setattr(models, "MAX_TREES", 60)
    monkeypatch.setattr(models, "STOP_ROUNDS", 8)


# ---------- signal quality ----------

def test_signal_quality_for_perfect_and_useless_probabilities():
    y = np.array([0, 1, 2, 1, 0, 2])
    perfect = np.eye(3)[y] * 0.98 + 0.01
    useless = np.full((6, 3), 1 / 3)
    assert train.signal_quality(y, perfect) == {"move_auc": 1.0, "direction_auc": 1.0}
    assert train.signal_quality(y, useless) == {"move_auc": 0.5, "direction_auc": 0.5}


def test_signal_quality_is_none_when_a_class_is_missing():
    y = np.array([1, 1, 1])  # nothing ever moved
    assert train.signal_quality(y, np.full((3, 3), 1 / 3)) == {"move_auc": None, "direction_auc": None}


def test_signal_quality_is_skipped_for_the_two_class_target():
    assert train.signal_quality(np.array([0, 1]), np.full((2, 2), 0.5)) == {}


# ---------- final test: scored once, with the backtest ----------

def test_final_test_can_only_be_scored_once(dev, test_period, tmp_path, small_trees):
    model = train.fit_final_model(dev)
    results = train.score_final_test(model, dev, test_period, tmp_path)

    assert results["beats_baselines"] is True
    assert results["model"]["log_loss"] < results["prior"]["log_loss"]
    assert results["model"]["log_loss"] < results[evaluate.BASELINE]["log_loss"]
    assert results["rows"] == test_period.height
    assert (tmp_path / train.TEST_MARKER).exists()

    with pytest.raises(train.FinalTestAlreadyScored):
        train.score_final_test(model, dev, test_period, tmp_path)
    train.score_final_test(model, dev, test_period, tmp_path, force=True)  # explicit override works


def test_a_used_test_period_is_refused_before_any_training(dev, test_period, tmp_path, monkeypatch):
    (tmp_path / train.TEST_MARKER).write_text("{}")
    monkeypatch.setattr(train, "fit_final_model", lambda *a, **k: pytest.fail("trained anyway"))
    with pytest.raises(train.FinalTestAlreadyScored):
        train.train_and_save(dev, test_period, out_dir=tmp_path)


def test_final_test_saves_predictions_in_the_walk_forward_format(dev, test_period, tmp_path, small_trees):
    model = train.fit_final_model(dev)
    train.score_final_test(model, dev, test_period, tmp_path)

    predictions = pl.read_parquet(tmp_path / train.TEST_PREDICTIONS_FILE)
    assert predictions.height == test_period.height
    assert {"symbol", "time", "future_return", "window", "model"} <= set(predictions.columns)
    proba = predictions.select(f"p_{c}" for c in CLASS_NAMES).to_numpy()
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert predictions["window"].unique().to_list() == [train.FINAL_WINDOW]


def test_final_test_includes_the_backtest_at_every_threshold(dev, test_period, tmp_path, small_trees):
    from src.backtest.backtest import THRESHOLDS

    model = train.fit_final_model(dev)
    backtest = train.score_final_test(model, dev, test_period, tmp_path)["backtest"]

    assert [row["threshold"] for row in backtest] == THRESHOLDS
    for row in backtest:
        assert row["total_return"] <= row["return_before_fees"]  # fees never help
        assert row["hold_return"] == backtest[0]["hold_return"]  # same benchmark for every threshold
    saved = json.loads((tmp_path / train.TEST_MARKER).read_text())
    assert len(saved["backtest"]) == len(THRESHOLDS)


# ---------- saving and loading ----------

def test_train_and_save_writes_a_traceable_model(dev, test_period, tmp_path, small_trees):
    version_dir, metadata, test_results = train.train_and_save(dev, test_period, out_dir=tmp_path)

    assert (version_dir / train.MODEL_FILE).exists()
    saved = json.loads((version_dir / train.METADATA_FILE).read_text())
    assert saved["version"] == metadata["version"] == version_dir.name
    assert saved["feature_columns"] == FEATURE_COLUMNS
    assert saved["class_names"] == CLASS_NAMES
    assert saved["trained_on"]["rows"] == dev.height
    assert saved["trained_on"]["last_time"] == str(dev["time"].max())
    assert saved["trees"] >= 1
    assert saved["final_test"]["beats_baselines"] == test_results["beats_baselines"]


def test_train_without_the_test_period_leaves_it_unused(dev, tmp_path, small_trees):
    _, metadata, test_results = train.train_and_save(dev.head(2000), out_dir=tmp_path)
    assert test_results is None
    assert "final_test" not in metadata
    assert not (tmp_path / train.TEST_MARKER).exists()


def test_saved_model_gives_the_same_predictions_after_loading(dev, tmp_path, small_trees):
    model = train.fit_final_model(dev)
    metadata = train.build_metadata(model, train.FINAL_MODEL, dev, "v1", tmp_path)
    version_dir = train.save_model(model, metadata, tmp_path)

    loaded, loaded_metadata = train.load_model(version_dir)
    X, _ = to_xy(dev.head(100))
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))
    assert loaded_metadata["version"] == "v1"


def test_metadata_records_settings_for_wrapped_and_plain_models(dev, tmp_path, small_trees):
    lightgbm = train.fit_final_model(dev.head(2000), "lightgbm")
    logreg = train.fit_final_model(dev.head(2000), "logreg")
    assert train.build_metadata(lightgbm, "lightgbm", dev, "v1", tmp_path)["settings"]["max_depth"] == 4
    assert train.build_metadata(logreg, "logreg", dev, "v1", tmp_path)["trees"] is None
    json.dumps(train.build_metadata(logreg, "logreg", dev, "v1", tmp_path), default=str)  # serializable


def test_latest_version_dir_picks_the_newest_and_fails_clearly_when_empty(dev, tmp_path, small_trees):
    with pytest.raises(FileNotFoundError):
        train.latest_version_dir(tmp_path)
    model = train.fit_final_model(dev.head(2000))
    for version in ("20260101-000000", "20260102-000000"):
        train.save_model(model, train.build_metadata(model, "lightgbm", dev, version, tmp_path), tmp_path)
    assert train.latest_version_dir(tmp_path).name == "20260102-000000"


def test_walk_forward_summary_reads_the_saved_scores(tmp_path):
    assert train.walk_forward_summary("lightgbm", tmp_path) == []  # evaluate.py was never run
    rows = [
        {"window": "expanding", "fold": 1, "model": "lightgbm", "log_loss": 1.0, "brier": 0.6, "accuracy": 0.5},
        {"window": "expanding", "fold": 2, "model": "lightgbm", "log_loss": 0.8, "brier": 0.5, "accuracy": 0.5},
        {"window": "expanding", "fold": 1, "model": "logreg", "log_loss": 2.0, "brier": 0.9, "accuracy": 0.3},
    ]
    pl.DataFrame(rows).write_csv(tmp_path / "walk_forward_scores.csv")
    summary = train.walk_forward_summary("lightgbm", tmp_path)
    assert len(summary) == 1
    assert summary[0]["window"] == "expanding"
    assert summary[0]["log_loss"] == pytest.approx(0.9)
    assert summary[0]["folds"] == 2


def test_unknown_model_name_is_rejected_on_the_command_line():
    with pytest.raises(SystemExit):
        train.main(["--model", "neural_net"])


# ---------- MLflow tracking and registry ----------

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # tests never call home
mlflow = pytest.importorskip("mlflow")


@pytest.fixture
def mlflow_store(tmp_path):
    return f"sqlite:///{tmp_path / 'mlflow.db'}", tmp_path / "artifacts"


def registered_run(dev, test_period, out_dir, store, beats: bool = True):
    from src.models import tracking

    version_dir, metadata, _ = train.train_and_save(dev, test_period, out_dir=out_dir)
    metadata["final_test"]["beats_baselines"] = beats
    model, _ = train.load_model(version_dir)
    uri, artifacts = store
    return model, tracking.log_final_model(model, metadata, version_dir, uri, artifacts)


def test_walk_forward_results_are_logged_one_run_per_model_and_window(mlflow_store):
    from src.models import tracking

    uri, artifacts = mlflow_store
    rows = [
        {"window": window, "fold": fold, "model": model, "test_start": datetime(2022, 1, 1),
         "log_loss": loss, "brier": 0.6, "accuracy": 0.4}
        for window in ("expanding", "rolling_3y")
        for model, loss in (("lightgbm", 1.0), ("prior", 1.1))
        for fold in (1, 2)
    ]
    assert tracking.log_walk_forward(pl.DataFrame(rows), uri, artifacts) == 4

    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(tracking.COMPARISON_EXPERIMENT)
    runs = mlflow.search_runs([experiment.experiment_id])
    assert len(runs) == 4
    assert runs["metrics.mean_log_loss"].round(6).tolist().count(1.0) == 2


def test_final_model_is_registered_as_staging_and_loads_back(dev, test_period, tmp_path, mlflow_store, small_trees):
    from src.models import tracking

    model, version = registered_run(dev, test_period, tmp_path / "saved", mlflow_store)
    uri, _ = mlflow_store

    assert version == "1"
    assert tracking.alias_version(tracking.STAGING, uri) == "1"
    loaded = tracking.load_registered_model(tracking.STAGING, uri)
    X, _ = to_xy(dev.head(50))
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))

    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(tracking.FINAL_EXPERIMENT)
    run = mlflow.search_runs([experiment.experiment_id]).iloc[0]
    assert run["tags.beats_baselines"] == "true"
    assert "metrics.test_return_after_fees_t0.50" in run.index
    assert "metrics.test_hold_return" in run.index


def test_promotion_needs_a_passing_smoke_test_and_a_model_that_beats_the_baselines(
    dev, test_period, tmp_path, mlflow_store, small_trees
):
    from src.models import tracking

    uri, _ = mlflow_store
    _, good = registered_run(dev, test_period, tmp_path / "a", mlflow_store, beats=True)
    _, bad = registered_run(dev, test_period, tmp_path / "b", mlflow_store, beats=False)
    assert (good, bad) == ("1", "2")

    with pytest.raises(tracking.PromotionRefused, match="smoke test"):
        tracking.promote_to_production(good, smoke_test_passed=False, tracking_uri=uri)
    with pytest.raises(tracking.PromotionRefused, match="baselines"):
        tracking.promote_to_production(bad, smoke_test_passed=True, tracking_uri=uri)

    tracking.promote_to_production(good, smoke_test_passed=True, tracking_uri=uri)
    assert tracking.alias_version(tracking.PRODUCTION, uri) == "1"


def test_a_model_trained_without_the_final_test_cannot_be_promoted(dev, tmp_path, mlflow_store, small_trees):
    from src.models import tracking

    uri, artifacts = mlflow_store
    version_dir, metadata, _ = train.train_and_save(dev.head(2000), out_dir=tmp_path / "saved")
    model, _ = train.load_model(version_dir)
    version = tracking.log_final_model(model, metadata, version_dir, uri, artifacts)

    with pytest.raises(tracking.PromotionRefused, match="unknown"):
        tracking.promote_to_production(version, smoke_test_passed=True, tracking_uri=uri)


# ---------- predict: the last step on historical data ----------

def test_predict_shows_the_newest_hours_with_what_actually_happened(dev, small_trees):
    from src.models import predict

    model = train.fit_final_model(dev)
    rows = predict.newest_rows(dev, hours=3)
    assert rows.height == 6 and set(rows["symbol"]) == {"BTCUSDT", "ETHUSDT"}
    assert rows["time"].min() == dev["time"].max() - timedelta(hours=2)

    result = predict.predict_rows(model, rows)
    assert np.allclose(result.select(f"p_{c}" for c in CLASS_NAMES).to_numpy().sum(axis=1), 1.0)
    assert set(result["signal"]) <= {"long", "cash"}
    expected = rows["trade_label"].replace_strict(predict.OUTCOMES, return_dtype=pl.String)
    assert result["actual"].to_list() == expected.to_list()


def test_predict_json_is_a_valid_api_request(dev, saved_api_model):
    from fastapi.testclient import TestClient

    from src.api import loader
    from src.api.app import create_app
    from src.models import predict

    body = predict.api_request(predict.newest_rows(dev, hours=2).with_columns(
        pl.lit(13).alias("hour"), pl.lit(2).alias("weekday")))   # made-up rows have random hour values
    app = create_app(loader=lambda: loader.load_from_dir(saved_api_model), threshold=0.5)
    with TestClient(app) as client:
        response = client.post("/predict", json=json.loads(json.dumps(body)))
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 4


@pytest.fixture
def saved_api_model(dev, tmp_path, small_trees):
    version_dir, _, _ = train.train_and_save(dev.head(2000), out_dir=tmp_path / "models")
    return version_dir
