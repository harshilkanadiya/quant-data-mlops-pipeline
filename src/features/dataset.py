"""
This file turns the feature table into a training dataset.

It is the ONLY place that looks into the future: it adds the answer (did the
price go up over the next 60 minutes?) and splits the data by date into
train / validation / test. The live system never imports this file.

Steps:
1. add_label      : attach the answer for each row
2. sample_hourly  : keep one row per hour (minute rows share almost all of their answer)
3. split_by_time  : train on the past, validate and test on later periods,
                    with a gap so no answer reaches across a boundary
4. save_dataset   : write train/val/test parquet files plus metadata.json

Run it with:  python -m src.features.dataset
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from src.features.features import FEATURE_COLUMNS, RAW_KLINE_DIR, build_features, load_candles

log = logging.getLogger("dataset")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "features"

HORIZON_MINUTES = 60
VAL_START = datetime(2026, 5, 1, tzinfo=timezone.utc)
TEST_START = datetime(2026, 9, 1, tzinfo=timezone.utc)

TARGET_COLUMNS = ["future_return_60m", "label"]
DATASET_COLUMNS = ["symbol", "time", *FEATURE_COLUMNS, *TARGET_COLUMNS]
SPLIT_NAMES = ("train", "val", "test")


def add_label(df: pl.DataFrame, horizon: int = HORIZON_MINUTES) -> pl.DataFrame:
    """Add the answer for each row.

    future_return_60m : log(close 60 minutes later / close now)
    label             : 1 if that return is above 0 (price went up), else 0

    Rows with no price 60 minutes ahead (the last hour of data) are dropped.
    The future price must be exactly `horizon` minutes ahead; if minutes are
    missing the row is dropped instead of using a wrong price.
    """
    step = timedelta(minutes=horizon)
    df = df.sort("symbol", "time")
    future_close = pl.col("close").shift(-horizon).over("symbol")
    future_time = pl.col("time").shift(-horizon).over("symbol")
    return (
        df.with_columns(
            pl.when(future_time - pl.col("time") == step)
            .then((future_close / pl.col("close")).log())
            .otherwise(None)
            .alias("future_return_60m")
        )
        .drop_nulls("future_return_60m")
        .with_columns((pl.col("future_return_60m") > 0).cast(pl.Int8).alias("label"))
    )


def sample_hourly(df: pl.DataFrame) -> pl.DataFrame:
    """Keep only rows on the hour.

    Neighbouring minute rows share 59 of their 60 answer minutes, so they are
    nearly copies of each other. One row per hour keeps the examples independent.
    """
    return df.filter((pl.col("time").dt.minute() == 0) & (pl.col("time").dt.second() == 0))


def split_by_time(
    df: pl.DataFrame,
    val_start: datetime = VAL_START,
    test_start: datetime = TEST_START,
    horizon: int = HORIZON_MINUTES,
) -> dict[str, pl.DataFrame]:
    """Split by date, never at random.

    train : before val_start
    val   : val_start up to test_start
    test  : test_start onwards

    The last rows before a boundary are dropped (the embargo): their answer
    looks 60 minutes ahead, and that must not reach into the next period.
    """
    embargo = timedelta(minutes=horizon)
    time = pl.col("time")
    splits = {
        "train": df.filter(time < val_start - embargo),
        "val": df.filter((time >= val_start) & (time < test_start - embargo)),
        "test": df.filter(time >= test_start),
    }
    return {name: frame.sort("time", "symbol") for name, frame in splits.items()}


def validate_splits(splits: dict[str, pl.DataFrame], horizon: int = HORIZON_MINUTES) -> None:
    """Stop with an error if the splits could leak information."""
    embargo = timedelta(minutes=horizon)
    for name, frame in splits.items():
        if frame.is_empty():
            raise ValueError(f"{name} split is empty")
        if frame.select(FEATURE_COLUMNS + TARGET_COLUMNS).null_count().sum_horizontal().item() > 0:
            raise ValueError(f"{name} split contains missing values")
        if not set(frame["label"].unique()) <= {0, 1}:
            raise ValueError(f"{name} split has labels other than 0 and 1")

    for earlier, later in zip(SPLIT_NAMES, SPLIT_NAMES[1:]):
        last_before = splits[earlier]["time"].max()
        first_after = splits[later]["time"].min()
        if last_before + embargo >= first_after:
            raise ValueError(
                f"{earlier} answers reach into {later}: {last_before} + {embargo} >= {first_after}"
            )


def _write_atomic(path: Path, write) -> None:
    """Write to a temporary file, then rename, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


def save_dataset(
    splits: dict[str, pl.DataFrame],
    out_dir: Path = OUTPUT_DIR,
    val_start: datetime = VAL_START,
    test_start: datetime = TEST_START,
    horizon: int = HORIZON_MINUTES,
) -> dict:
    """Write train.parquet, val.parquet, test.parquet and metadata.json."""
    for name, frame in splits.items():
        _write_atomic(out_dir / f"{name}.parquet", frame.select(DATASET_COLUMNS).write_parquet)

    metadata = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "horizon_minutes": horizon,
        "val_start": val_start.isoformat(),
        "test_start": test_start.isoformat(),
        "embargo_minutes": horizon,
        "splits": {
            name: {
                "rows": frame.height,
                "first_time": frame["time"].min().isoformat(),
                "last_time": frame["time"].max().isoformat(),
                "up_share": round(frame["label"].mean(), 4),
            }
            for name, frame in splits.items()
        },
    }
    _write_atomic(
        out_dir / "metadata.json",
        lambda tmp: tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8"),
    )
    return metadata


def run(
    raw_dir: Path = RAW_KLINE_DIR,
    out_dir: Path = OUTPUT_DIR,
    val_start: datetime = VAL_START,
    test_start: datetime = TEST_START,
    horizon: int = HORIZON_MINUTES,
) -> dict:
    """The whole pipeline: candles -> features -> label -> hourly -> split -> files."""
    candles = load_candles(raw_dir)
    log.info("loaded %d candles", candles.height)
    dataset = sample_hourly(add_label(build_features(candles), horizon))
    splits = split_by_time(dataset, val_start, test_start, horizon)
    validate_splits(splits, horizon)
    metadata = save_dataset(splits, out_dir, val_start, test_start, horizon)
    for name, info in metadata["splits"].items():
        log.info("%-5s %6d rows  %s -> %s  up share %.1f%%", name, info["rows"],
                 info["first_time"], info["last_time"], info["up_share"] * 100)
    return metadata


def main() -> None:
    run()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()