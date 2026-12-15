"""
it tests every functions in features.py and datasets.py and 
test the whole pipleline
"""



import json
import math
from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

import src.features.dataset as dataset
import src.features.features as features
from src.features.features import FEATURE_COLUMNS, build_features

START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def make_candles(minutes: int, symbol: str = "BTCUSDT", step: float = 0.0, start: datetime = START,
                 volume: float = 10.0, seed: int | None = None) -> pl.DataFrame:
    if seed is None:
        log_prices = [step * i for i in range(minutes)]
    else:
        import random
        rng = random.Random(seed)
        log_prices, level = [], 0.0
        for _ in range(minutes):
            level += rng.gauss(0, 0.001)
            log_prices.append(level)
    close = [100 * math.exp(p) for p in log_prices]
    return pl.DataFrame({
        "symbol": [symbol] * minutes,
        "time": [start + timedelta(minutes=i) for i in range(minutes)],
        "open": close,
        "high": [c * 1.001 for c in close],
        "low": [c * 0.999 for c in close],
        "close": close,
        "volume": [volume] * minutes,
        "trades": [5] * minutes,
    }).with_columns(pl.col("time").dt.cast_time_unit("us"))

def test_load_candles_keeps_closed_bars_and_removes_duplicates(tmp_path):
    row = {"event_type": "kline", "event_time_ms": 1, "symbol": "BTCUSDT", "bar_start_ms": 1735689600000,
           "bar_close_ms": 1735689659999, "bar_interval": "1m", "bar_open": 100.0, "bar_high": 101.0,
           "bar_low": 99.0, "bar_close": 100.5, "bar_volume": 3.0, "bar_trade_count": 4, "bar_is_closed": True}
    forming = {**row, "bar_start_ms": 1735689660000, "bar_is_closed": False}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    pl.DataFrame([row, forming]).write_parquet(tmp_path / "a" / "history.parquet")
    pl.DataFrame([row]).write_parquet(tmp_path / "b" / "live.parquet")
    candles = features.load_candles(tmp_path)
    assert candles.height == 1
    assert candles["close"][0] == 100.5
    assert str(candles["time"][0]) == "2025-01-01 00:00:00+00:00"


def test_fill_missing_minutes_restores_gaps():
    full = make_candles(30)
    gappy = full.filter(~pl.col("time").is_between(START + timedelta(minutes=10), START + timedelta(minutes=14)))
    filled = features.fill_missing_minutes(gappy)
    assert filled.height == 30
    gap_row = filled.filter(pl.col("time") == START + timedelta(minutes=12)).row(0, named=True)
    before_gap = full.filter(pl.col("time") == START + timedelta(minutes=9)).row(0, named=True)
    assert gap_row["close"] == before_gap["close"]
    assert gap_row["volume"] == 0.0


def test_returns_match_known_values():
    df = features.add_return_features(make_candles(300, step=0.001))
    last = df.row(-1, named=True)
    for w in features.RETURN_WINDOWS:
        assert last[f"return_{w}m"] == pytest.approx(0.001 * w)


def test_steady_trend_has_zero_volatility_and_normal_volume():
    df = build_features(make_candles(2000, step=0.001)).row(-1, named=True)
    for w in features.VOLATILITY_WINDOWS:
        assert df[f"volatility_{w}m"] == pytest.approx(0.0, abs=1e-9)
    assert df["volume_ratio"] == pytest.approx(1.0)
    assert df["trades_ratio"] == pytest.approx(1.0)


def test_range_position_is_top_when_rising_and_middle_when_flat():
    rising = features.add_range_features(make_candles(100, step=0.001)).row(-1, named=True)
    flat = make_candles(100).with_columns(pl.col("high").alias("low"), pl.col("high").alias("close"))
    flat_row = features.add_range_features(flat).row(-1, named=True)
    assert rising["range_position"] > 0.9
    assert flat_row["range_position"] == 0.5


def test_time_features_use_utc():
    row = features.add_time_features(make_candles(1, start=datetime(2025, 1, 4, 14, 30, tzinfo=timezone.utc))).row(0, named=True)
    assert row["hour"] == 14
    assert row["weekday"] == 6

def test_warmup_rows_are_dropped():
    df = build_features(make_candles(2000, step=0.0001))
    assert df.height == 2000 - (features.WARMUP_MINUTES - 1)
    assert df.select(FEATURE_COLUMNS).null_count().sum_horizontal()[0] == 0


def test_symbols_do_not_affect_each_other():
    btc = make_candles(2000, "BTCUSDT", seed=1)
    eth = make_candles(2000, "ETHUSDT", seed=2)
    together = build_features(pl.concat([btc, eth])).filter(pl.col("symbol") == "ETHUSDT")
    alone = build_features(eth)
    assert together.select(FEATURE_COLUMNS).equals(alone.select(FEATURE_COLUMNS))


def test_features_never_look_ahead():
    candles = make_candles(3000, seed=7)
    cutoff = START + timedelta(minutes=2500)
    full = build_features(candles).filter(pl.col("time") == cutoff)
    past_only = build_features(candles.filter(pl.col("time") <= cutoff)).filter(pl.col("time") == cutoff)
    assert full.select(FEATURE_COLUMNS).equals(past_only.select(FEATURE_COLUMNS))

def test_label_is_one_when_price_rises_and_zero_when_it_falls():
    up = dataset.add_label(make_candles(120, step=0.001))
    down = dataset.add_label(make_candles(120, step=-0.001))
    assert up["label"].unique().to_list() == [1]
    assert down["label"].unique().to_list() == [0]
    assert up["future_return"][0] == pytest.approx(0.001 * dataset.HORIZON_MINUTES)
    assert up.height == 120 - dataset.HORIZON_MINUTES


def test_label_columns_are_never_features():
    assert "label" not in FEATURE_COLUMNS
    assert "future_return" not in FEATURE_COLUMNS


def test_sample_hourly_keeps_top_of_the_hour():
    sampled = dataset.sample_hourly(make_candles(180))
    assert sampled.height == 3
    assert sampled["time"].dt.minute().unique().to_list() == [0]


def test_splits_are_ordered_with_an_embargo_gap():
    hours = [dataset.VAL_START - timedelta(hours=3) + timedelta(hours=i) for i in range(6)]
    hours += [dataset.TEST_START - timedelta(hours=3) + timedelta(hours=i) for i in range(6)]
    splits = dataset.split_by_time(pl.DataFrame({"time": hours}))
    train, val, test = splits["train"]["time"], splits["val"]["time"], splits["test"]["time"]
    assert train.max() + timedelta(minutes=dataset.HORIZON_MINUTES) < dataset.VAL_START
    assert val.min() == dataset.VAL_START
    assert val.max() + timedelta(minutes=dataset.HORIZON_MINUTES) < dataset.TEST_START
    assert test.min() == dataset.TEST_START
    assert train.max() < val.min() < val.max() < test.min()


def test_save_dataset_writes_files_and_metadata(tmp_path):
    rows = dataset.add_label(build_features(make_candles(2000, seed=3)))
    dataset.save_dataset({"train": rows}, tmp_path)
    saved = pl.read_parquet(tmp_path / "train.parquet")
    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert saved.columns == dataset.OUTPUT_COLUMNS
    assert metadata["feature_columns"] == FEATURE_COLUMNS
    assert metadata["splits"]["train"]["rows"] == rows.height
    assert not list(tmp_path.glob("*.tmp"))