"""
this will be like examhall for our models ,every model is trained
and tested on every walk-forward fold, for both training windows.

writes two files to data/results/:
- walk_forward_scores.csv: one row of scores per (window, fold, model)
- walk_forward_predictions.parquet: every test-hour probability, used by the backtest

"""

import logging
import time

import numpy as np
import polars as pl
from sklearn.metrics import accuracy_score, log_loss

from src.features.dataset import FEATURES_DIR
from src.models.data import CLASS_NAMES, load_development_data, to_xy
from src.models.models import MODELS, make_model
from src.models.splits import split_fold, walk_forward_folds

log = logging.getLogger("evaluate")

RESULTS_DIR = FEATURES_DIR.parent / "results"
WINDOWS = {"expanding": None, "rolling_3y": 3}
BASELINE = "last_hour"
N_CLASSES = len(CLASS_NAMES)


def brier_score(y, proba):
    actual = np.eye(N_CLASSES)[y]
    return float(np.mean(np.sum((proba - actual) ** 2, axis=1)))


def score(y, proba):
    return {
        "log_loss": log_loss(y, proba, labels=list(range(N_CLASSES))),
        "brier": brier_score(y, proba),
        "accuracy": accuracy_score(y, proba.argmax(axis=1)),
    }

def run_walk_forward(df, model_names=tuple(MODELS), windows=WINDOWS):
    scores, predictions = [], []
    for window, train_years in windows.items():
        for fold in walk_forward_folds(df, train_years=train_years):
            train, test = split_fold(df, fold)
            X_train, y_train = to_xy(train)
            X_test, y_test = to_xy(test)
            for name in model_names:
                started = time.perf_counter()
                model = make_model(name).fit(X_train, y_train)
                proba = np.asarray(model.predict_proba(X_test), dtype=np.float64)
                proba = proba / proba.sum(axis=1, keepdims=True)
                scores.append({
                    "window": window,
                    "fold": fold.number,
                    "model": name,
                    "test_start": fold.test_start,
                    "train_rows": len(y_train),
                    "test_rows": len(y_test),
                    **score(y_test, proba),
                    "trees": getattr(model, "best_trees_", None),
                    "seconds": round(time.perf_counter() - started, 1),
                })
                predictions.append(
                    test.select("symbol", "time", "future_return", "trade_label").with_columns(
                        pl.lit(window).alias("window"),
                        pl.lit(fold.number).alias("fold"),
                        pl.lit(name).alias("model"),
                        *[pl.Series(f"p_{c}", proba[:, i]) for i, c in enumerate(CLASS_NAMES)],
                    )
                )
            log.info("%s fold %d done (%d train / %d test rows)", window, fold.number, len(y_train), len(y_test))
    return pl.DataFrame(scores), pl.concat(predictions)

def summarize(scores):
    baseline = scores.filter(pl.col("model") == BASELINE).select(
        "window", "fold", pl.col("log_loss").alias("baseline_log_loss")
    )
    return (
        scores.join(baseline, on=["window", "fold"])
        .group_by("window", "model")
        .agg(
            pl.col("log_loss").mean(),
            pl.col("log_loss").std().alias("log_loss_std"),
            pl.col("brier").mean(),
            pl.col("accuracy").mean(),
            (pl.col("log_loss") < pl.col("baseline_log_loss")).sum().alias("folds_beating_baseline"),
            pl.len().alias("folds"),
        )
        .sort("window", "log_loss")
    )


def save_results(scores, predictions, out_dir=RESULTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.write_csv(out_dir / "walk_forward_scores.csv")
    predictions.write_parquet(out_dir / "walk_forward_predictions.parquet")
    log.info("saved scores and %d predictions to %s", predictions.height, out_dir)


def main():
    scores, predictions = run_walk_forward(load_development_data())
    save_results(scores, predictions)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=200):
        print(summarize(scores))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()

