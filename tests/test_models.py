"""
this file is for testing our models , the walk forward splits
baseline and evaluation

we use makeup data for this
"""


import math
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from src.features.dataset import HORIZON_MINUTES
from src.features.features import FEATURE_COLUMNS
from src.ingest import collector
from src.models import models
from src.models.baseline import LAST_HOUR, LastHourBaseline, PriorBaseline, last_hour_class
from src.models.data import TARGET_CLASSES, to_xy
from src.models.evaluate import BASELINE, brier_score, run_walk_forward, save_results, score, summarize
from src.models.models import make_model
from src.models.splits import PURGE, add_months, split_fold, walk_forward_folds

UTC = timezone.utc

def make_rows(start: datetime, hours: int, seed: int = 0) -> pl.DataFrame:
    """Fake hourly rows for BTC and ETH, shaped like data/features/*.parquet.

    The label is made to depend on two features, so a real model can learn it:
    - busy hours (volatility_60m > 0.3) move, quiet hours don't
    - when they move, the direction follows return_5m
    """
    rng = np.random.default_rng(seed)
    times = [start + timedelta(hours=h) for h in range(hours)]
    frames = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        features = {name: rng.normal(size=hours) for name in FEATURE_COLUMNS}
        busy = features["volatility_60m"] > 0.3
        direction = np.where(features["return_5m"] + 0.5 * rng.normal(size=hours) > 0, 1, -1)
        trade_label = np.where(busy, direction, 0)
        frames.append(pl.DataFrame({
            "symbol": symbol,
            "time": times,
            **features,
            "future_return": trade_label * 0.004,
            "label": (trade_label > 0).astype(np.int8),
            "trade_label": trade_label.astype(np.int8),
        }))
    return pl.concat(frames).sort("time", "symbol")


# ---------- splits ----------

def test_add_months_crosses_years_both_ways():
    assert add_months(datetime(2022, 7, 1, tzinfo=UTC), 6) == datetime(2023, 1, 1, tzinfo=UTC)
    assert add_months(datetime(2022, 1, 1, tzinfo=UTC), -36) == datetime(2019, 1, 1, tzinfo=UTC)


def test_test_blocks_are_back_to_back_and_training_stops_one_purge_before():
    rows = make_rows(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)   # until early 2023
    folds = walk_forward_folds(rows)
    assert len(folds) == 3
    for earlier, later in zip(folds, folds[1:]):
        assert earlier.test_end == later.test_start
    for fold in folds:
        assert fold.train_end == fold.test_start - PURGE
        assert fold.train_start is None


def test_rolling_window_keeps_only_the_last_years():
    rows = make_rows(datetime(2018, 1, 1, tzinfo=UTC), hours=24 * 1550)   # until 2022-03
    fold = walk_forward_folds(rows, train_years=3)[0]
    train, _ = split_fold(rows, fold)
    assert fold.train_start == datetime(2019, 1, 1, tzinfo=UTC)
    assert train["time"].min() == fold.train_start


def test_split_never_lets_training_reach_the_test_block():
    rows = make_rows(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)
    fold = walk_forward_folds(rows)[0]
    train, test = split_fold(rows, fold)
    assert train["time"].max() + PURGE < fold.test_start
    assert test["time"].min() == fold.test_start
    assert test["time"].max() < fold.test_end

# ---------- data ----------

@pytest.mark.parametrize("target", list(TARGET_CLASSES))
def test_to_xy_gives_class_numbers_that_match_the_class_names(target):
    rows = make_rows(datetime(2024, 1, 1, tzinfo=UTC), hours=200)
    X, y = to_xy(rows, target)
    assert X.shape == (rows.height, len(FEATURE_COLUMNS))
    assert set(np.unique(y)) == set(range(len(TARGET_CLASSES[target])))


# ---------- baselines ----------

def last_hour_rows(returns: list[float]) -> np.ndarray:
    X = np.zeros((len(returns), len(FEATURE_COLUMNS)))
    X[:, LAST_HOUR] = returns
    return X


def test_prior_baseline_predicts_training_shares_for_every_row():
    model = PriorBaseline().fit(np.zeros((4, 12)), np.array([0, 1, 1, 2]))
    assert model.predict_proba(np.zeros((2, 12))).tolist() == [[0.25, 0.5, 0.25]] * 2


def test_last_hour_class_uses_the_fee_threshold():
    X = last_hour_rows([0.003, -0.003, 0.001, 0.002])
    assert last_hour_class(X).tolist() == [2, 0, 1, 1]   # 0.2% exactly is not more than the fee


def test_last_hour_baseline_learns_what_follows_each_state():
    X = last_hour_rows([0.01] * 50 + [-0.01] * 50)
    y = np.array([0] * 50 + [2] * 50)                    # after up comes down, after down comes up
    model = LastHourBaseline().fit(X, y)
    assert model.predict(last_hour_rows([0.01, -0.01])).tolist() == [0, 2]


@pytest.mark.parametrize("n_classes", [2, 3])
def test_baselines_give_one_column_per_class(n_classes):
    X = last_hour_rows([0.01, -0.01, 0.0, 0.01, -0.01, 0.0])
    y = np.arange(6) % n_classes
    for model in (PriorBaseline(n_classes), LastHourBaseline(n_classes)):
        proba = model.fit(X, y).predict_proba(X)
        assert proba.shape == (6, n_classes)
        assert np.allclose(proba.sum(axis=1), 1.0)

# ---------- models ----------

@pytest.fixture
def small_trees(monkeypatch):
    """Fewer trees so the boosting tests take a second, not a minute."""
    monkeypatch.setattr(models, "MAX_TREES", 60)
    monkeypatch.setattr(models, "STOP_ROUNDS", 10)


@pytest.mark.parametrize("target", list(TARGET_CLASSES))
@pytest.mark.parametrize("name", ["logreg", "lightgbm", "xgboost"])
def test_real_models_give_probabilities_for_every_class(name, target, small_trees):
    X, y = to_xy(make_rows(datetime(2024, 1, 1, tzinfo=UTC), hours=1500), target)
    proba = np.asarray(make_model(name).fit(X, y).predict_proba(X[:100]))
    assert proba.shape == (100, len(TARGET_CLASSES[target]))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_lightgbm_learns_the_planted_signal(small_trees):
    X_train, y_train = to_xy(make_rows(datetime(2024, 1, 1, tzinfo=UTC), hours=2000, seed=1))
    X_test, y_test = to_xy(make_rows(datetime(2024, 6, 1, tzinfo=UTC), hours=500, seed=2))
    tree = make_model("lightgbm").fit(X_train, y_train)
    prior = make_model("prior").fit(X_train, y_train)
    tree_loss = score(y_test, tree.predict_proba(X_test))["log_loss"]
    prior_loss = score(y_test, prior.predict_proba(X_test))["log_loss"]
    assert tree_loss < prior_loss - 0.1


def test_purge_covers_every_coin_for_the_whole_label_horizon():
    assert models.ROWS_PER_HOUR == len(collector.SYMBOLS)
    assert models.PURGE_ROWS == len(collector.SYMBOLS) * math.ceil(HORIZON_MINUTES / 60)


def test_early_stopping_splits_grow_purge_watch_without_overlap(small_trees, monkeypatch):
    seen = {}
    real_fit = models.LGBMClassifier.fit

    def spy_fit(self, X, y, **kwargs):
        if "eval_X" in kwargs:
            seen["grow"], seen["watch"] = len(X), len(kwargs["eval_X"])
        return real_fit(self, X, y, **kwargs)

    monkeypatch.setattr(models.LGBMClassifier, "fit", spy_fit)
    X, y = to_xy(make_rows(datetime(2024, 1, 1, tzinfo=UTC), hours=500))
    model = make_model("lightgbm").fit(X, y)
    assert seen["grow"] + models.PURGE_ROWS + seen["watch"] == len(X)
    assert 1 <= model.best_trees_ <= models.MAX_TREES
    assert model.model_.get_params()["n_estimators"] == model.best_trees_


def test_unknown_model_name_lists_the_choices():
    with pytest.raises(ValueError, match="lightgbm"):
        make_model("lstm")

        # ---------- evaluation ----------

def test_brier_score_by_hand():
    assert brier_score(np.array([0]), np.array([[1.0, 0.0, 0.0]])) == 0.0
    assert brier_score(np.array([0]), np.array([[0.0, 1.0, 0.0]])) == pytest.approx(2.0)


def test_a_know_nothing_guess_scores_log_3():
    result = score(np.array([0, 1, 2]), np.full((3, 3), 1 / 3))
    assert result["log_loss"] == pytest.approx(math.log(3))


def test_summarize_counts_folds_that_beat_the_baseline():
    rows = [
        {"window": "expanding", "fold": fold, "model": model, "log_loss": loss, "brier": 0.6, "accuracy": 0.4}
        for fold, good, base in [(1, 0.9, 1.0), (2, 1.1, 1.0)]
        for model, loss in [("good", good), (BASELINE, base)]
    ]
    good = summarize(pl.DataFrame(rows)).filter(pl.col("model") == "good")
    assert good["folds_beating_baseline"].item() == 1
    assert good["folds"].item() == 2


def test_walk_forward_scores_only_unseen_hours_and_saves_both_files(tmp_path):
    rows = make_rows(datetime(2021, 6, 1, tzinfo=UTC), hours=24 * 640)
    scores, predictions = run_walk_forward(rows, ("prior", "last_hour", "logreg"), {"expanding": None})
    assert scores.height == 3 * 3                         # 3 folds x 3 models
    assert predictions["time"].min() >= datetime(2022, 1, 1, tzinfo=UTC)
    totals = predictions.select(pl.sum_horizontal("p_down", "p_no_trade", "p_up")).to_series()
    assert np.allclose(totals.to_numpy(), 1.0)
    save_results(scores, predictions, tmp_path)
    assert (tmp_path / "walk_forward_scores.csv").exists()
    assert pl.read_parquet(tmp_path / "walk_forward_predictions.parquet").height == predictions.height


