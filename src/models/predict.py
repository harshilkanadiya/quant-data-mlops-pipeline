"""
This file gives predictions from the trained model on the historical dataset,
and shows next to each one what actually happened in that hour.

It is the last step of the workflow:
    backfill -> dataset -> evaluate (compare models) -> train (best model) -> predict

By default it predicts the newest hours of the test period (data/features/test.parquet),
the data the model never trained on.

Run it with:
    python -m src.models.predict                   # the newest 5 hours for each coin
    python -m src.models.predict --hours 24        # the newest 24 hours
    python -m src.models.predict --json            # a request body to paste into the API (/docs)
"""

import argparse
import json
from pathlib import Path

import polars as pl

from src.features.dataset import FEATURES_DIR
from src.features.features import FEATURE_COLUMNS
from src.models.data import CLASS_NAMES, TARGET, to_xy
from src.models.train import MODELS_DIR, latest_version_dir, load_model, predict_proba

THRESHOLD = 0.5
OUTCOMES = {-1: "down", 0: "no_trade", 1: "up"}   # trade_label: moved more than the fees, or not


def newest_rows(df: pl.DataFrame, hours: int) -> pl.DataFrame:
    """The newest `hours` rows for each coin."""
    return df.sort("time").group_by("symbol", maintain_order=True).tail(hours).sort("time", "symbol")


def predict_rows(model, rows: pl.DataFrame, threshold: float = THRESHOLD) -> pl.DataFrame:
    X, _ = to_xy(rows)
    proba = predict_proba(model, X)
    result = rows.select("symbol", "time").with_columns(
        *[pl.Series(f"p_{c}", proba[:, i]) for i, c in enumerate(CLASS_NAMES)]
    )
    result = result.with_columns(
        pl.when(pl.col("p_up") > threshold).then(pl.lit("long")).otherwise(pl.lit("cash")).alias("signal")
    )
    if TARGET == "trade_label" and "trade_label" in rows.columns:
        result = result.with_columns(
            rows["trade_label"].replace_strict(OUTCOMES, return_dtype=pl.String).alias("actual"),
            (rows["future_return"].exp() - 1).alias("actual_return"),
        )
    return result


def api_request(rows: pl.DataFrame) -> dict:
    """The same rows as a POST /predict body for the API."""
    records = rows.select("symbol", *FEATURE_COLUMNS).to_dicts()
    for record in records:
        record["hour"], record["weekday"] = int(record["hour"]), int(record["weekday"])
    return {"rows": records}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict with the trained model on historical data.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--hours", type=int, default=5, help="newest hours per coin")
    parser.add_argument("--model-dir", type=Path, help="a version folder under data/models (default: newest)")
    parser.add_argument("--json", action="store_true", help="print a request body for the API instead")
    args = parser.parse_args(argv)

    rows = newest_rows(pl.read_parquet(FEATURES_DIR / f"{args.split}.parquet"), args.hours)
    if args.json:
        print(json.dumps(api_request(rows), indent=2))
        return

    model, metadata = load_model(args.model_dir or latest_version_dir(MODELS_DIR))
    print(f"model {metadata['model_name']} version {metadata['version']}, "
          f"trained up to {metadata['trained_on']['last_time']}")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_width_chars=200):
        print(predict_rows(model, rows))


if __name__ == "__main__":
    main()
