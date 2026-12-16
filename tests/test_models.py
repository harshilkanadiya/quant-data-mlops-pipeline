"""
Tests for src/models: splits, baselines, models, evaluation, final training and
MLflow tracking. All data is small and made up, nothing is downloaded, and every
file goes to a temporary folder.
"""

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from src.features.features import FEATURE_COLUMNS
from src.models import baseline, evaluate, models, train
from src.models.baseline import LAST_HOUR, LastHourBaseline, PriorBaseline, last_hour_class
from src.models.data import CLASS_NAMES, load_development_data, load_final_test, to_xy
from src.models.evaluate import brier_score, run_walk_forward, save_results, score, summarize
from src.models.models import make_model
from src.models.splits import PURGE, add_months, split_fold, walk_forward_folds

UTC = timezone.utc
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def make_dataset(start: datetime, hours: int, seed: int = 0) -> pl.DataFrame:
    """Hourly rows for two symbols. Quiet vs busy hours are predictable from volatility_60m,
    and the direction of a busy hour follows return_5m, so a real model can find some signal."""
    rng = np.random.default_rng(seed)
    times = pl.datetime_range(start, start + timedelta(hours=hours - 1), "1h", time_unit="ms", eager=True)
    frames = []
    for symbol in SYMBOLS:
        n = times.len()
        features = {name: rng.normal(size=n) for name in FEATURE_COLUMNS}
        busy = features["volatility_60m"] > 0.3
        direction = np.sign(features["return_5m"] + 0.5 * rng.normal(size=n)).astype(int)
        trade_label = np.where(busy, direction, 0)
        frames.append(pl.DataFrame({
            "symbol": [symbol] * n,
            "time": times,
            **features,
            "future_return": trade_label * 0.004 + rng.normal(scale=0.001, size=n),
            "label": (trade_label > 0).astype(np.int8),
            "trade_label": trade_label.astype(np.int8),
        }))
    return pl.concat(frames).sort("time", "symbol")


@pytest.fixture(scope="module")
def dev() -> pl.DataFrame:
    return make_dataset(datetime(2024, 1, 1, tzinfo=UTC), hours=24 * 120, seed=1)


@pytest.fixture(scope="module")
def test_period() -> pl.DataFrame:
    return make_dataset(datetime(2024, 6, 1, tzinfo=UTC), hours=24 * 40, seed=2)


@pytest.fixture
def small_trees(monkeypatch):
    """Fewer trees so the boosting tests run in a second or two."""
    monkeypatch.setattr(models, "MAX_TREES", 60)
    monkeypatch.setattr(models, "STOP_ROUNDS", 8)


# ---------- splits ----------

def test_add_months_rolls_over_the_year_in_both_directions():
    assert add_months(datetime(2022, 7, 1, tzinfo=UTC), 6) == datetime(2023, 1, 1, tzinfo=UTC)
    assert add_months(datetime(2022, 1, 1, tzinfo=UTC), -36) == datetime(2019, 1, 1, tzinfo=UTC)
    assert add_months(datetime(2022, 12, 1, tzinfo=UTC), 1) == datetime(2023, 1, 1, tzinfo=UTC)


def test_walk_forward_folds_are_back_to_back_and_purged():
    df = make_dataset(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)  # until early 2023-03
    folds = walk_forward_folds(df)
    assert [f.number for f in folds] == [1, 2, 3]
    for earlier, later in zip(folds, folds[1:]):
        assert earlier.test_end == later.test_start  # no gap, no overlap between test blocks
    for fold in folds:
        assert fold.train_end == fold.test_start - PURGE  # the purge
        assert fold.train_start is None  # expanding window


def test_rolling_window_starts_three_years_before_the_test_block():
    df = make_dataset(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)
    fold = walk_forward_folds(df, train_years=3)[0]
    assert fold.train_start == datetime(2019, 1, 1, tzinfo=UTC)


def test_split_fold_never_lets_training_see_the_test_block_or_its_purge():
    df = make_dataset(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)
    fold = walk_forward_folds(df)[0]
    train, test = split_fold(df, fold)
    assert train["time"].max() < fold.test_start - PURGE
    assert test["time"].min() >= fold.test_start
    assert test["time"].max() < fold.test_end
    assert train.height + test.height < df.height  # the purge hour and later data are left out


def test_rolling_split_drops_old_rows():
    df = make_dataset(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)
    fold = walk_forward_folds(df, train_years=1)[0]
    train, _ = split_fold(df, fold)
    assert train["time"].min() >= fold.train_start


# ---------- baselines ----------

def test_prior_baseline_predicts_the_training_class_shares():
    model = PriorBaseline().fit(np.zeros((4, 12)), np.array([0, 1, 1, 2]))
    proba = model.predict_proba(np.zeros((3, 12)))
    assert proba.shape == (3, 3)
    assert proba[0].tolist() == [0.25, 0.5, 0.25]
    assert model.predict(np.zeros((2, 12))).tolist() == [1, 1]


def features_with_last_hour(values: list[float]) -> np.ndarray:
    X = np.zeros((len(values), len(FEATURE_COLUMNS)))
    X[:, LAST_HOUR] = values
    return X


def test_last_hour_class_uses_the_fee_as_threshold():
    X = features_with_last_hour([0.003, -0.003, 0.0, 0.002, -0.002])
    assert last_hour_class(X).tolist() == [2, 0, 1, 1, 1]  # up, down, flat, exactly the fee is not enough


def test_last_hour_baseline_learns_mean_reversion():
    X = features_with_last_hour([0.01] * 50 + [-0.01] * 50)
    y = np.array([0] * 50 + [2] * 50)  # after up comes down, after down comes up
    model = LastHourBaseline().fit(X, y)
    assert model.predict(features_with_last_hour([0.01, -0.01])).tolist() == [0, 2]
    assert np.allclose(model.table_.sum(axis=1), 1.0)


# ---------- models ----------

def test_unknown_model_name_is_rejected_with_the_choices():
    with pytest.raises(ValueError, match="lightgbm"):
        make_model("magic")


@pytest.mark.parametrize("name", list(models.MODELS))
def test_every_model_gives_valid_probabilities(name, dev, small_trees):
    X, y = to_xy(dev.head(3000))
    model = make_model(name).fit(X, y)
    proba = np.asarray(model.predict_proba(X[:200]))
    assert proba.shape == (200, 3)
    assert (proba >= 0).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("name", ["lightgbm", "xgboost"])
def test_early_stopping_picks_a_tree_count_and_uses_it(name, dev, small_trees):
    X, y = to_xy(dev.head(4000))
    model = make_model(name).fit(X, y)
    assert 1 <= model.best_trees_ <= models.MAX_TREES
    assert model.model_.get_params()["n_estimators"] == model.best_trees_


def test_lightgbm_finds_the_signal_and_beats_the_prior(dev, test_period, small_trees):
    X_train, y_train = to_xy(dev)
    X_test, y_test = to_xy(test_period)
    tree = make_model("lightgbm").fit(X_train, y_train)
    prior = make_model("prior").fit(X_train, y_train)
    tree_loss = score(y_test, tree.predict_proba(X_test))["log_loss"]
    prior_loss = score(y_test, prior.predict_proba(X_test))["log_loss"]
    assert tree_loss < prior_loss - 0.1


# ---------- data ----------

def test_to_xy_orders_features_and_shifts_labels_to_0_1_2(dev):
    X, y = to_xy(dev.head(10))
    assert X.shape == (10, len(FEATURE_COLUMNS))
    assert np.allclose(X[:, 0], dev.head(10)[FEATURE_COLUMNS[0]].to_numpy())
    assert set(np.unique(y)) <= {0, 1, 2}
    assert (y == dev.head(10)["trade_label"].to_numpy() + 1).all()
    assert CLASS_NAMES == ["down", "no_trade", "up"]


def test_loading_development_and_test_data(tmp_path):
    early = make_dataset(datetime(2024, 1, 1, tzinfo=UTC), hours=48)
    middle = make_dataset(datetime(2024, 1, 3, tzinfo=UTC), hours=48)
    late = make_dataset(datetime(2024, 1, 5, tzinfo=UTC), hours=48)
    early.write_parquet(tmp_path / "train.parquet")
    middle.write_parquet(tmp_path / "val.parquet")
    late.write_parquet(tmp_path / "test.parquet")

    development = load_development_data(tmp_path)
    assert development.height == early.height + middle.height
    assert development["time"].max() < late["time"].min()  # the final test is not in development data
    assert development["time"].to_list() == sorted(development["time"].to_list())
    assert load_final_test(tmp_path).height == late.height


# ---------- evaluation ----------

def test_brier_score_hand_values():
    y = np.array([0])
    assert brier_score(y, np.array([[1.0, 0.0, 0.0]])) == 0.0
    assert brier_score(y, np.array([[0.0, 1.0, 0.0]])) == pytest.approx(2.0)
    assert brier_score(y, np.full((1, 3), 1 / 3)) == pytest.approx(6 / 9)


def test_score_of_a_know_nothing_guess_is_log_3():
    y = np.array([0, 1, 2, 1])
    result = score(y, np.full((4, 3), 1 / 3))
    assert result["log_loss"] == pytest.approx(math.log(3))
    assert set(result) == {"log_loss", "brier", "accuracy"}


def test_summarize_counts_folds_that_beat_the_baseline():
    rows = []
    for fold, (good, base) in enumerate([(0.9, 1.0), (1.1, 1.0)], start=1):
        for name, loss in (("good", good), (evaluate.BASELINE, base)):
            rows.append({"window": "expanding", "fold": fold, "model": name,
                         "log_loss": loss, "brier": 0.6, "accuracy": 0.4})
    table = summarize(pl.DataFrame(rows)).filter(pl.col("model") == "good")
    assert table["folds_beating_baseline"].item() == 1
    assert table["folds"].item() == 2
    assert table["log_loss"].item() == pytest.approx(1.0)


def test_walk_forward_run_trains_before_testing_and_saves_results(tmp_path):
    df = make_dataset(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)
    scores, predictions = run_walk_forward(df, ("prior", "last_hour", "logreg"), {"expanding": None})

    assert set(scores["model"]) == {"prior", "last_hour", "logreg"}
    assert scores["fold"].max() == 3
    assert (scores["train_rows"] > 0).all() and (scores["test_rows"] > 0).all()
    totals = predictions.select(pl.sum_horizontal("p_down", "p_no_trade", "p_up")).to_series()
    assert np.allclose(totals.to_numpy(), 1.0)
    assert predictions["time"].min() >= datetime(2022, 1, 1, tzinfo=UTC)  # only out-of-sample hours

    save_results(scores, predictions, tmp_path)
    assert (tmp_path / "walk_forward_scores.csv").exists()
    assert pl.read_parquet(tmp_path / "walk_forward_predictions.parquet").height == predictions.height


# ---------- signal quality ----------

def test_signal_quality_for_perfect_and_useless_probabilities():
    y = np.array([0, 1, 2, 1, 0, 2])
    perfect = np.eye(3)[y] * 0.98 + 0.01
    useless = np.full((6, 3), 1 / 3)
    assert train.signal_quality(y, perfect) == {"move_auc": 1.0, "direction_auc": 1.0}
    assert train.signal_quality(y, useless) == {"move_auc": 0.5, "direction_auc": 0.5}


def test_signal_quality_is_none_when_a_class_is_missing():
    y = np.array([1, 1, 1])  # nothing ever moved
    result = train.signal_quality(y, np.full((3, 3), 1 / 3))
    assert result == {"move_auc": None, "direction_auc": None}


# ---------- final training, final test, saving ----------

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


def test_saved_model_gives_the_same_predictions_after_loading(dev, tmp_path, small_trees):
    model = train.fit_final_model(dev)
    metadata = train.build_metadata(model, train.FINAL_MODEL, dev, "v1")
    version_dir = train.save_model(model, metadata, tmp_path)

    loaded, loaded_metadata = train.load_model(version_dir)
    X, _ = to_xy(dev.head(100))
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))
    assert loaded_metadata["version"] == "v1"


def test_latest_version_dir_picks_the_newest_and_fails_clearly_when_empty(dev, tmp_path, small_trees):
    with pytest.raises(FileNotFoundError):
        train.latest_version_dir(tmp_path)
    model = train.fit_final_model(dev.head(2000))
    for version in ("20260101-000000", "20260102-000000"):
        train.save_model(model, train.build_metadata(model, "lightgbm", dev, version), tmp_path)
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


# ---------- MLflow tracking and registry ----------

mlflow = pytest.importorskip("mlflow")


@pytest.fixture
def mlflow_store(tmp_path):
    return f"sqlite:///{tmp_path / 'mlflow.db'}", tmp_path / "artifacts"


def registered_run(dev, test_period, tmp_path, store, beats: bool = True):
    from src.models import tracking

    version_dir, metadata, _ = train.train_and_save(dev, test_period, out_dir=tmp_path / "saved")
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

    model, version = registered_run(dev, test_period, tmp_path, mlflow_store)
    uri, _ = mlflow_store

    assert version == "1"
    assert tracking.alias_version(tracking.STAGING, uri) == "1"
    loaded = tracking.load_registered_model(tracking.STAGING, uri)
    X, _ = to_xy(dev.head(50))
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))


def test_promotion_needs_a_passing_smoke_test_and_a_model_that_beats_the_baselines(
    dev, test_period, tmp_path, mlflow_store, small_trees
):
    from src.models import tracking

    uri, _ = mlflow_store
    _, good = registered_run(dev, test_period, tmp_path / "a", mlflow_store, beats=True)
    (tmp_path / "b").mkdir()
    _, bad = registered_run(dev, test_period, tmp_path / "b", mlflow_store, beats=False)
    assert (good, bad) == ("1", "2")

    with pytest.raises(tracking.PromotionRefused, match="smoke test"):
        tracking.promote_to_production(good, smoke_test_passed=False, tracking_uri=uri)
    with pytest.raises(tracking.PromotionRefused, match="baselines"):
        tracking.promote_to_production(bad, smoke_test_passed=True, tracking_uri=uri)

    tracking.promote_to_production(good, smoke_test_passed=True, tracking_uri=uri)
    assert tracking.alias_version(tracking.PRODUCTION, uri) == "1"