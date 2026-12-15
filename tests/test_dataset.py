"""
Tests for dataset.py: the label, hourly sampling and the date split.
Small hand-made data, no network, temporary folders.
"""

import json
import math
from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from src.features.dataset import (
    DATASET_COLUMNS,
    add_label,
    run,
    sample_hourly,
    save_dataset,
    split_by_time,
    validate_splits,
)
from src.features.features import FEATURE_COLUMNS, WARMUP_MINUTES

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def frame(closes: list[float], symbol: str = "BTCUSDT", start: datetime = T0) -> pl.DataFrame:
    n = len(closes)
    return pl.DataFrame({
        "symbol": [symbol] * n,
        "time": pl.datetime_range(start, start + timedelta(minutes=n - 1), "1m", time_unit="ms", eager=True),
        "close": closes,
    })


# ---------- add_label ----------

def test_rising_series_is_labelled_1_and_falling_series_0():
    rising = add_label(frame([100.0 + i for i in range(100)]))
    falling = add_label(frame([200.0 - i for i in range(100)]))
    assert set(rising["label"]) == {1}
    assert set(falling["label"]) == {0}


def test_label_and_return_use_the_close_60_minutes_later():
    closes = [100.0] * 61
    closes[60] = 110.0
    out = add_label(frame(closes))
    assert out.height == 1  # only the first row has a price 60 minutes ahead
    assert out["future_return_60m"][0] == pytest.approx(math.log(1.1))
    assert out["label"][0] == 1


def test_unchanged_price_is_labelled_0():
    assert add_label(frame([100.0] * 70))["label"].sum() == 0


def test_last_hour_is_dropped_for_every_symbol_separately():
    both = pl.concat([frame([1.0 + i for i in range(100)], "BTCUSDT"), frame([1.0 + i for i in range(100)], "ETHUSDT")])
    out = add_label(both)
    assert out.filter(pl.col("symbol") == "BTCUSDT").height == 40
    assert out.filter(pl.col("symbol") == "ETHUSDT").height == 40


def test_rows_with_missing_minutes_ahead_are_dropped_not_guessed():
    df = frame([float(i + 1) for i in range(100)]).filter(pl.col("time") != T0 + timedelta(minutes=30))
    out = add_label(df)
    # a row whose "60 rows ahead" is not really 60 minutes ahead must not get a label
    assert (out["time"] + timedelta(minutes=60)).is_in(df["time"].implode()).all()


# ---------- sample_hourly ----------

def test_sample_hourly_keeps_one_row_per_hour():
    out = sample_hourly(frame([1.0] * 181))
    assert out["time"].to_list() == [T0, T0 + timedelta(hours=1), T0 + timedelta(hours=2), T0 + timedelta(hours=3)]


# ---------- split_by_time ----------

VAL = datetime(2026, 3, 1, tzinfo=UTC)
TEST = datetime(2026, 5, 1, tzinfo=UTC)


def hourly(first: datetime, last: datetime, symbols=("BTCUSDT", "ETHUSDT")) -> pl.DataFrame:
    times = pl.datetime_range(first, last, "1h", time_unit="ms", eager=True)
    return pl.concat([
        pl.DataFrame({"symbol": [s] * times.len(), "time": times, "label": [1] * times.len()})
        for s in symbols
    ])


def test_split_boundaries_and_embargo():
    df = hourly(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC))
    splits = split_by_time(df, VAL, TEST, horizon=60)

    # the sample one hour before a boundary has its answer ending exactly at the boundary: dropped
    assert splits["train"]["time"].max() == VAL - timedelta(hours=2)
    assert splits["val"]["time"].min() == VAL
    assert splits["val"]["time"].max() == TEST - timedelta(hours=2)
    assert splits["test"]["time"].min() == TEST
    assert splits["test"]["time"].max() == datetime(2026, 6, 1, tzinfo=UTC)


def test_splits_do_not_overlap_and_lose_only_the_embargo_rows():
    df = hourly(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC))
    splits = split_by_time(df, VAL, TEST, horizon=60)
    assert sum(s.height for s in splits.values()) == df.height - 2 * 2  # 2 boundaries x 2 symbols
    assert splits["train"]["time"].max() < splits["val"]["time"].min()
    assert splits["val"]["time"].max() < splits["test"]["time"].min()


def test_split_is_by_date_not_random():
    df = hourly(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC))
    train = split_by_time(df, VAL, TEST)["train"]
    assert train["time"].to_list() == sorted(train["time"].to_list())


def good_splits() -> dict[str, pl.DataFrame]:
    def part(start: datetime) -> pl.DataFrame:
        times = pl.datetime_range(start, start + timedelta(hours=3), "1h", time_unit="ms", eager=True)
        data = {"time": times, "label": [1, 0, 1, 0], "future_return_60m": [0.1, -0.1, 0.1, -0.1]}
        data.update({c: [0.5] * 4 for c in FEATURE_COLUMNS})
        return pl.DataFrame(data)

    return {"train": part(datetime(2026, 1, 1, tzinfo=UTC)),
            "val": part(datetime(2026, 2, 1, tzinfo=UTC)),
            "test": part(datetime(2026, 3, 1, tzinfo=UTC))}


def test_validate_accepts_clean_splits():
    validate_splits(good_splits())


def test_validate_rejects_answers_reaching_into_the_next_split():
    splits = good_splits()
    splits["val"] = splits["val"].with_columns(
        (pl.col("time") - timedelta(days=31) + timedelta(hours=2)).alias("time")
    )  # val now starts 1 hour before the last train row ends its answer window
    with pytest.raises(ValueError, match="reach into"):
        validate_splits(splits)


def test_validate_rejects_missing_values_and_bad_labels():
    splits = good_splits()
    splits["train"] = splits["train"].with_columns(pl.lit(None, dtype=pl.Float64).alias("return_5m"))
    with pytest.raises(ValueError, match="missing"):
        validate_splits(splits)
    splits = good_splits()
    splits["test"] = splits["test"].with_columns(pl.lit(2).alias("label"))
    with pytest.raises(ValueError, match="labels"):
        validate_splits(splits)


# ---------- saving ----------

def test_save_dataset_writes_three_files_and_metadata(tmp_path):
    splits = {
        name: frame.with_columns(pl.lit("BTCUSDT").alias("symbol"))
        for name, frame in good_splits().items()
    }
    metadata = save_dataset(splits, tmp_path, VAL, TEST)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metadata.json", "test.parquet", "train.parquet", "val.parquet"]
    assert pl.read_parquet(tmp_path / "train.parquet").columns == DATASET_COLUMNS
    saved = json.loads((tmp_path / "metadata.json").read_text())
    assert saved["feature_columns"] == FEATURE_COLUMNS
    assert saved["horizon_minutes"] == 60
    assert saved["splits"]["train"]["rows"] == 4
    assert saved["splits"]["train"]["up_share"] == 0.5
    assert metadata["splits"]["val"]["rows"] == 4


# ---------- the whole pipeline on synthetic candles ----------

def write_raw_candles(root, days: int) -> None:
    import random

    start_ms = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp() * 1000)
    for symbol, seed in (("BTCUSDT", 1), ("ETHUSDT", 2)):
        rng = random.Random(seed)
        price, rows = 100.0, []
        for i in range(days * 1440):
            price *= math.exp(rng.gauss(0, 0.001))
            rows.append({
                "event_type": "kline", "symbol": symbol,
                "event_time_ms": start_ms + (i + 1) * 60_000, "bar_start_ms": start_ms + i * 60_000,
                "bar_open": price, "bar_high": price * 1.001, "bar_low": price * 0.999,
                "bar_close": price, "bar_volume": rng.uniform(1, 10),
                "bar_trade_count": rng.randint(1, 50), "bar_is_closed": True,
            })
        folder = root / "date=2026-01-01"
        folder.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows).write_parquet(folder / f"history_{symbol}.parquet")


def test_full_pipeline_on_synthetic_candles(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_raw_candles(raw, days=8)
    val, test = datetime(2026, 1, 5, tzinfo=UTC), datetime(2026, 1, 7, tzinfo=UTC)

    metadata = run(raw, out, val, test)

    splits = {n: pl.read_parquet(out / f"{n}.parquet") for n in ("train", "val", "test")}
    validate_splits(splits)
    assert all(s.height > 0 for s in splits.values())
    assert set(splits["train"]["symbol"]) == {"BTCUSDT", "ETHUSDT"}
    assert splits["train"]["time"].min() >= datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=WARMUP_MINUTES)
    assert splits["val"]["time"].min() >= val
    assert splits["test"]["time"].min() >= test
    assert metadata["splits"]["train"]["rows"] == splits["train"].height
    # no raw prices are handed to the model
    assert not {"open", "high", "low", "close"} & set(splits["train"].columns)