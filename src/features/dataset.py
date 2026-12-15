"""
for this file we will build the dataset like we will add 
lbels to the features and then we will keep one sample per hour
we will also split the data into train/validation/test
and save the result to data/features
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from src.features.features import FEATURE_COLUMNS, build_features, load_candles
from src.ingest.collector import PROJECT_ROOT

log = logging.getLogger("dataset")

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
HORIZON_MINUTES = 60
VAL_START = datetime(2026, 5, 1, tzinfo=timezone.utc)
TEST_START = datetime(2026, 9, 1, tzinfo=timezone.utc)
EMBARGO = timedelta(minutes=HORIZON_MINUTES)
OUTPUT_COLUMNS = ["symbol", "time", "close", *FEATURE_COLUMNS, "future_return", "label"]

def add_label(df: pl.DataFrame) -> pl.DataFrame:
    future_close = pl.col("close").shift(-HORIZON_MINUTES)
    return (
        df.with_columns((future_close / pl.col("close")).log().over("symbol").alias("future_return"))
        .drop_nulls("future_return")
        .with_columns((pl.col("future_return") > 0).cast(pl.Int8).alias("label"))
    )

def sample_hourly(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("time").dt.minute() == 0)

def split_by_time(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    time = pl.col("time")
    return {
        "train": df.filter(time < VAL_START - EMBARGO),
        "val": df.filter((time >= VAL_START) & (time < TEST_START - EMBARGO)),
        "test": df.filter(time >= TEST_START),
    }

def save_dataset(splits: dict[str, pl.DataFrame], out_dir: Path = FEATURES_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, rows in splits.items():
        path = out_dir / f"{name}.parquet"
        tmp = path.with_suffix(".parquet.tmp")
        rows.select(OUTPUT_COLUMNS).write_parquet(tmp)
        tmp.replace(path)
        summary[name] = {
            "rows": rows.height,
            "first": str(rows["time"].min()),
            "last": str(rows["time"].max()),
            "up_share": round(rows["label"].mean(), 4),
        }
        log.info("wrote %d %s rows to %s", rows.height, name, path)
    metadata = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "horizon_minutes": HORIZON_MINUTES,
        "val_start": VAL_START.isoformat(),
        "test_start": TEST_START.isoformat(),
        "splits": summary,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    features = build_features(load_candles())
    labelled = add_label(features)
    samples = sample_hourly(labelled)
    save_dataset(split_by_time(samples))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()

    

