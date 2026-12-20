"""
This file trains the FINAL model and saves it.

evaluate.py compares the models fold by fold. When one model is chosen, this
file does the last steps:

1. train it once on all development data (train.parquet + val.parquet)
2. score it on the held-out test period, ONCE (a marker file stops a second try):
   log loss, Brier, accuracy, signal quality, both baselines, and the long-only
   backtest after fees, so the one look at the test period answers every question
3. save the model with a metadata file (version, features, training dates, scores)
4. log the run to MLflow and register the model (see tracking.py)

Run it with:
    python -m src.models.train                 # train + save + log to MLflow
    python -m src.models.train --score-test    # also score the final test period (once)

Based on Yuva444's commit 8e16486.
"""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from src.backtest.backtest import RUN, run_backtest
from src.features.dataset import FEATURES_DIR
from src.features.features import FEATURE_COLUMNS
from src.models.data import CLASS_NAMES, TARGET, load_development_data, load_final_test, to_xy
from src.models.evaluate import BASELINE, RESULTS_DIR, score
from src.models.models import MODELS, make_model

log = logging.getLogger("train")

# LightGBM and XGBoost tied on walk-forward log loss (0.9998); LightGBM is
# the simpler, faster of the two, so it is the model that gets served.
FINAL_MODEL = "lightgbm"
MODELS_DIR = FEATURES_DIR.parent / "models"
MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
TEST_MARKER = "final_test_scored.json"
TEST_PREDICTIONS_FILE = "final_test_predictions.parquet"
FINAL_WINDOW = "final_test"   # the `window` value the backtest sees for test-period predictions
DOWN, NO_TRADE, UP = 0, 1, 2


class FinalTestAlreadyScored(RuntimeError):
    """The final test period was already used. Using it again would make it a second tuning set."""


def fit_final_model(dev: pl.DataFrame, name: str = FINAL_MODEL):
    """Train a fresh model on all development data."""
    X, y = to_xy(dev)
    model = make_model(name).fit(X, y)
    log.info("trained %s on %d rows", name, len(y))
    return model


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """Class probabilities that always sum to 1 (order: CLASS_NAMES)."""
    proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    return proba / proba.sum(axis=1, keepdims=True)


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """AUC, or None when only one class is present (it is undefined then)."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def signal_quality(y: np.ndarray, proba: np.ndarray) -> dict:
    """Two simple questions about the probabilities.

    move_auc      : can the model tell hours that move more than the fees from quiet hours?
    direction_auc : among hours that did move, can it tell up from down?

    A long-only strategy needs the second one, so it is the number to watch.
    Only defined for the 3-class trade_label target.
    """
    if proba.shape[1] != 3:
        return {}
    moved = y != NO_TRADE
    p_move = proba[:, DOWN] + proba[:, UP]
    p_up_given_move = proba[:, UP] / np.clip(p_move, 1e-12, None)
    return {
        "move_auc": _auc(moved, p_move),
        "direction_auc": _auc(y[moved] == UP, p_up_given_move[moved]),
    }


def evaluate_model(model, X: np.ndarray, y: np.ndarray) -> dict:
    proba = predict_proba(model, X)
    return {**score(y, proba), **signal_quality(y, proba)}


def final_test_predictions(model, test: pl.DataFrame, name: str) -> pl.DataFrame:
    """Test-period probabilities in the same shape as walk_forward_predictions.parquet."""
    X, _ = to_xy(test)
    proba = predict_proba(model, X)
    return test.select("symbol", "time", "future_return", TARGET).with_columns(
        pl.lit(FINAL_WINDOW).alias("window"),
        pl.lit(name).alias("model"),
        *[pl.Series(f"p_{c}", proba[:, i]) for i, c in enumerate(CLASS_NAMES)],
    )


def final_test_backtest(predictions: pl.DataFrame) -> list[dict]:
    """The long-only backtest on the test period, after and before fees, at every threshold.

    Reported as is: no threshold is picked from these numbers.
    """
    with_fees = run_backtest(predictions)
    no_fees = run_backtest(predictions, fee_rate=0.0).select(
        *RUN, pl.col("total_return").alias("return_before_fees")
    )
    return with_fees.join(no_fees, on=RUN).drop("window", "model").to_dicts()


def check_test_unused(out_dir: Path = MODELS_DIR) -> None:
    marker = out_dir / TEST_MARKER
    if marker.exists():
        raise FinalTestAlreadyScored(
            f"the final test period was already scored ({marker}); "
            "use --force-test only if you accept that it is no longer a clean test"
        )


def score_final_test(
    model,
    dev: pl.DataFrame,
    test: pl.DataFrame,
    out_dir: Path = MODELS_DIR,
    force: bool = False,
    name: str = FINAL_MODEL,
) -> dict:
    """Score the held-out test period ONCE: the model, both baselines and the backtest.

    A marker file records that this happened. A second call is refused unless
    force=True, so the test period cannot quietly turn into a tuning set.
    """
    if not force:
        check_test_unused(out_dir)

    X_dev, y_dev = to_xy(dev)
    X_test, y_test = to_xy(test)
    results = {"model_name": name, "model": evaluate_model(model, X_test, y_test)}
    for baseline in ("prior", BASELINE):
        results[baseline] = evaluate_model(make_model(baseline).fit(X_dev, y_dev), X_test, y_test)

    results["rows"] = int(len(y_test))
    results["first_time"] = str(test["time"].min())
    results["last_time"] = str(test["time"].max())
    results["beats_baselines"] = bool(
        results["model"]["log_loss"] < results["prior"]["log_loss"]
        and results["model"]["log_loss"] < results[BASELINE]["log_loss"]
    )

    predictions = final_test_predictions(model, test, name)
    if "p_up" in predictions.columns:
        results["backtest"] = final_test_backtest(predictions)

    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(out_dir / TEST_PREDICTIONS_FILE)
    _write_json(out_dir / TEST_MARKER, {"scored_at": _now(), **results})
    return results


def walk_forward_summary(model_name: str, results_dir: Path = RESULTS_DIR) -> list[dict]:
    """The walk-forward numbers evaluate.py saved for this model (empty if it was not run)."""
    path = results_dir / "walk_forward_scores.csv"
    if not path.exists():
        return []
    scores = pl.read_csv(path).filter(pl.col("model") == model_name)
    return (
        scores.group_by("window")
        .agg(
            pl.col("log_loss").mean(),
            pl.col("brier").mean(),
            pl.col("accuracy").mean(),
            pl.len().alias("folds"),
        )
        .sort("window")
        .to_dicts()
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_version() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def build_metadata(model, name: str, dev: pl.DataFrame, version: str, results_dir: Path = RESULTS_DIR) -> dict:
    """Everything needed to trace a prediction back to this model."""
    inner = getattr(model, "model_", model)
    return {
        "version": version,
        "model_name": name,
        "built_at": _now(),
        "target": TARGET,
        "class_names": CLASS_NAMES,
        "feature_columns": FEATURE_COLUMNS,
        "trained_on": {
            "rows": dev.height,
            "first_time": str(dev["time"].min()),
            "last_time": str(dev["time"].max()),
        },
        "trees": getattr(model, "best_trees_", None),
        "settings": inner.get_params() if hasattr(inner, "get_params") else None,
        "walk_forward": walk_forward_summary(name, results_dir),
    }


def save_model(model, metadata: dict, out_dir: Path = MODELS_DIR) -> Path:
    """Write model.joblib and metadata.json into out_dir/<version>/."""
    version_dir = out_dir / metadata["version"]
    version_dir.mkdir(parents=True, exist_ok=True)
    tmp = version_dir / (MODEL_FILE + ".tmp")
    joblib.dump(model, tmp)
    tmp.replace(version_dir / MODEL_FILE)
    _write_json(version_dir / METADATA_FILE, metadata)
    return version_dir


def load_model(version_dir: Path):
    """Load a saved model and its metadata."""
    metadata = json.loads((version_dir / METADATA_FILE).read_text(encoding="utf-8"))
    return joblib.load(version_dir / MODEL_FILE), metadata


def latest_version_dir(out_dir: Path = MODELS_DIR) -> Path:
    versions = sorted(p for p in out_dir.glob("*") if (p / MODEL_FILE).exists())
    if not versions:
        raise FileNotFoundError(f"no saved model under {out_dir}; run python -m src.models.train")
    return versions[-1]


def train_and_save(
    dev: pl.DataFrame,
    test: pl.DataFrame | None = None,
    name: str = FINAL_MODEL,
    out_dir: Path = MODELS_DIR,
    force_test: bool = False,
) -> tuple[Path, dict, dict | None]:
    """Train, optionally score the final test period once, save. Returns (folder, metadata, test results)."""
    if test is not None and not force_test:
        check_test_unused(out_dir)   # fail before training, not after
    model = fit_final_model(dev, name)
    metadata = build_metadata(model, name, dev, new_version())
    test_results = None
    if test is not None:
        test_results = score_final_test(model, dev, test, out_dir, force_test, name)
        metadata["final_test"] = test_results
    return save_model(model, metadata, out_dir), metadata, test_results


def print_test_results(results: dict) -> None:
    rows = [{"model": key, **results[key]} for key in ("model", "prior", BASELINE)]
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=200):
        print(f"final test: {results['first_time']} to {results['last_time']}, {results['rows']} rows")
        print(pl.DataFrame(rows))
        print(f"beats both baselines: {results['beats_baselines']}")
        if "backtest" in results:
            print(pl.DataFrame(results["backtest"]).select(
                "threshold", "return_before_fees", "total_return", "hold_return",
                "sharpe", "max_drawdown", "trades",
            ))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and save the final model.")
    parser.add_argument("--model", default=FINAL_MODEL, choices=list(MODELS))
    parser.add_argument("--score-test", action="store_true", help="score the held-out test period (once)")
    parser.add_argument("--force-test", action="store_true", help="score the test period again (not a clean test)")
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging and registration")
    args = parser.parse_args(argv)

    dev = load_development_data()
    test = load_final_test() if args.score_test else None
    version_dir, metadata, test_results = train_and_save(
        dev, test, args.model, force_test=args.force_test
    )
    log.info("saved %s version %s to %s", args.model, metadata["version"], version_dir)
    if test_results:
        print_test_results(test_results)

    if not args.no_mlflow:
        from src.models import tracking

        model, _ = load_model(version_dir)
        tracking.log_final_model(model, metadata, version_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()
