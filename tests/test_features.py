"""
Tests for features.py, using small hand-made candles whose answers can be
checked by hand. No network, no real data.
"""

import math
import random
import statistics
from datetime import datetime, timezone

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.features.features import (
    FEATURE_COLUMNS,
    WARMUP_MINUTES,
    add_range_features,
    add_return_features,
    add_time_features,
    add_volatility_features,
    add_volume_features,
    build_features,
    fill_missing_minutes,
    load_candles,
)

MINUTE_MS = 60_000
START_MS = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def to_time(ms_values: list[int]) -> pl.Series:
    return pl.Series("time", ms_values).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")


def make_candles(
    closes: list[float],
    symbol: str = "BTCUSDT",
    minutes: list[int] | None = None,
    volume: list[float] | None = None,
    trades: list[int] | None = None,
    high: list[float] | None = None,
    low: list[float] | None = None,
) -> pl.DataFrame:
    n = len(closes)
    minutes = minutes if minutes is not None else list(range(n))
    return pl.DataFrame({
        "symbol": [symbol] * n,
        "time": to_time([START_MS + m * MINUTE_MS for m in minutes]),
        "open": closes,
        "high": high if high is not None else closes,
        "low": low if low is not None else closes,
        "close": closes,
        "volume": volume if volume is not None else [1.0] * n,
        "trades": trades if trades is not None else [1] * n,
    })


def random_walk(n: int, seed: int, start: float = 100.0) -> list[float]:
    rng = random.Random(seed)
    prices = [start]
    for _ in range(n - 1):
        prices.append(prices[-1] * math.exp(rng.gauss(0, 0.001)))
    return prices


def realistic_candles(n: int, symbol: str, seed: int) -> pl.DataFrame:
    rng = random.Random(seed)
    closes = random_walk(n, seed)
    return make_candles(
        closes,
        symbol=symbol,
        high=[c * 1.001 for c in closes],
        low=[c * 0.999 for c in closes],
        volume=[rng.uniform(1, 10) for _ in range(n)],
        trades=[rng.randint(1, 100) for _ in range(n)],
    )


# ---------- loading ----------

def write_klines(root, rows: list[dict]) -> None:
    folder = root / "date=2026-01-01"
    folder.mkdir(parents=True)
    base = {
        "symbol": "BTCUSDT", "bar_open": 1.0, "bar_high": 2.0, "bar_low": 0.5,
        "bar_close": 1.5, "bar_volume": 3.0, "bar_trade_count": 4, "bar_is_closed": True,
    }
    pl.DataFrame([{**base, **row} for row in rows]).write_parquet(folder / "part.parquet")


def test_load_candles_keeps_closed_bars_removes_duplicates_and_renames(tmp_path):
    write_klines(tmp_path, [
        {"bar_start_ms": START_MS, "event_time_ms": 1, "bar_close": 9.0, "bar_is_closed": False},
        {"bar_start_ms": START_MS, "event_time_ms": 2, "bar_close": 1.5},
        {"bar_start_ms": START_MS, "event_time_ms": 3, "bar_close": 1.6},  # latest copy wins
        {"bar_start_ms": START_MS + MINUTE_MS, "event_time_ms": 4, "bar_close": 1.7},
    ])
    df = load_candles(tmp_path)
    assert df.columns == ["symbol", "time", "open", "high", "low", "close", "volume", "trades"]
    assert df["close"].to_list() == [1.6, 1.7]
    assert df["trades"].to_list() == [4, 4]


def test_time_is_the_moment_the_candle_finished(tmp_path):
    write_klines(tmp_path, [{"bar_start_ms": START_MS, "event_time_ms": 1}])
    df = load_candles(tmp_path)
    assert df["time"][0] == datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc)  # start 00:00 + 1 minute


def test_load_candles_fails_clearly_when_there_is_no_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_candles(tmp_path)


# ---------- gap filling ----------

def test_missing_minutes_are_filled_with_flat_candles():
    df = make_candles(
        [100.0, 101.0, 102.0, 105.0],
        minutes=[0, 1, 2, 5],  # minutes 3 and 4 are missing
        volume=[1.0, 2.0, 3.0, 4.0],
        trades=[1, 2, 3, 4],
    )
    filled = fill_missing_minutes(df)
    assert filled.height == 6
    gap = filled.filter(pl.col("volume") == 0)  # the two minutes that were missing
    assert gap.height == 2
    assert gap["close"].to_list() == [102.0, 102.0]  # previous close carried forward
    assert gap["open"].to_list() == [102.0, 102.0]
    assert gap["high"].to_list() == [102.0, 102.0]
    assert gap["low"].to_list() == [102.0, 102.0]
    assert gap["volume"].to_list() == [0.0, 0.0]
    assert gap["trades"].to_list() == [0, 0]
    assert filled["symbol"].unique().to_list() == ["BTCUSDT"]


def test_filling_a_complete_series_changes_nothing():
    df = make_candles(random_walk(50, seed=1))
    assert_frame_equal(fill_missing_minutes(df), df)


# ---------- known values ----------

def test_returns_match_hand_calculation():
    df = add_return_features(make_candles([100.0, 110.0, 121.0, 100.0]), windows=(1, 2))
    assert df["return_1m"].to_list()[0] is None
    assert df["return_1m"][1] == pytest.approx(math.log(1.1))
    assert df["return_2m"][2] == pytest.approx(math.log(1.21))
    assert df["return_2m"][3] == pytest.approx(math.log(100 / 110))


def test_volatility_is_the_std_of_one_minute_log_returns():
    closes = [100.0, 101.0, 99.0, 102.0, 103.0]
    df = add_volatility_features(make_candles(closes), windows=(3,))
    returns = [math.log(b / a) for a, b in zip(closes, closes[1:])]
    assert df["volatility_3m"].to_list()[:3] == [None, None, None]
    assert df["volatility_3m"][3] == pytest.approx(statistics.stdev(returns[0:3]))
    assert df["volatility_3m"][4] == pytest.approx(statistics.stdev(returns[1:4]))


def test_volume_ratio_compares_last_window_with_the_usual_window():
    df = add_volume_features(
        make_candles([1.0] * 6, volume=[2.0, 2.0, 2.0, 2.0, 6.0, 6.0], trades=[1, 1, 1, 1, 3, 3]),
        window=2, baseline=4,
    )
    # at the end: last 2 minutes = 12, last 4 minutes = 16, so 12 * (4/2) / 16 = 1.5
    assert df["volume_ratio"].to_list()[:3] == [None, None, None]
    assert df["volume_ratio"][3] == pytest.approx(1.0)  # 4 * 2 / 8
    assert df["volume_ratio"][5] == pytest.approx(1.5)
    assert df["trades_ratio"][5] == pytest.approx(1.5)


def test_volume_ratio_is_empty_when_there_was_no_activity():
    df = add_volume_features(make_candles([1.0] * 4, volume=[0.0] * 4, trades=[0] * 4), window=2, baseline=4)
    assert df["volume_ratio"][3] is None


def test_range_position_is_where_the_price_sits_in_the_recent_range():
    df = add_range_features(
        make_candles([10.0, 12.0, 14.0, 11.0], high=[10.0, 12.0, 15.0, 13.0], low=[10.0, 9.0, 12.0, 10.0]),
        window=3,
    )
    # last 3 minutes: low = 9, high = 15; close 11 -> (11 - 9) / (15 - 9)
    assert df["range_position"].to_list()[:2] == [None, None]
    assert df["range_position"][3] == pytest.approx(2 / 6)
    assert df["range_position"][2] == pytest.approx((14 - 9) / 6)


def test_range_position_is_one_half_when_the_price_is_flat():
    df = add_range_features(make_candles([5.0] * 4), window=3)
    assert df["range_position"][3] == 0.5


def test_time_features_use_utc_hour_and_monday_is_one():
    df = make_candles([1.0, 1.0]).with_columns(
        to_time([
            int(datetime(2026, 1, 5, 13, 30, tzinfo=timezone.utc).timestamp() * 1000),  # a Monday
            int(datetime(2026, 1, 11, 23, 59, tzinfo=timezone.utc).timestamp() * 1000),  # a Sunday
        ]).alias("time")
    )
    out = add_time_features(df)
    assert out["hour"].to_list() == [13, 23]
    assert out["weekday"].to_list() == [1, 7]


# ---------- the important guarantees ----------

N = WARMUP_MINUTES + 600


def two_symbols() -> pl.DataFrame:
    return pl.concat([realistic_candles(N, "BTCUSDT", seed=1), realistic_candles(N, "ETHUSDT", seed=2)])


def test_build_features_gives_the_12_features_without_missing_values():
    out = build_features(two_symbols())
    assert len(FEATURE_COLUMNS) == 12
    assert set(FEATURE_COLUMNS) <= set(out.columns)
    assert out.select(FEATURE_COLUMNS).null_count().sum_horizontal().item() == 0
    float_features = [c for c in FEATURE_COLUMNS if c not in ("hour", "weekday")]
    assert out.select(float_features).select(pl.all().is_finite().all()).row(0) == (True,) * 10
    # warm-up rows are dropped: the first row needs a full day of history
    assert out.filter(pl.col("symbol") == "BTCUSDT").height == N - (WARMUP_MINUTES - 1)


def test_no_look_ahead_features_do_not_change_when_the_future_is_removed():
    full = two_symbols()
    cutoff = START_MS + (WARMUP_MINUTES + 300) * MINUTE_MS + MINUTE_MS  # candle finish time
    cut_time = datetime.fromtimestamp(cutoff / 1000, tz=timezone.utc)

    truncated = full.filter(pl.col("time") <= cut_time)
    assert truncated.height < full.height

    from_full = build_features(full).filter(pl.col("time") <= cut_time)
    from_truncated = build_features(truncated)
    assert from_truncated.height > 0
    assert_frame_equal(from_full, from_truncated)


def test_symbols_do_not_affect_each_other():
    btc = realistic_candles(N, "BTCUSDT", seed=1)
    alone = build_features(btc)
    together = build_features(two_symbols()).filter(pl.col("symbol") == "BTCUSDT")
    assert_frame_equal(alone, together)


def test_features_with_a_gap_still_use_real_minutes():
    candles = realistic_candles(N, "BTCUSDT", seed=3)
    with_gap = candles.filter(~pl.col("time").is_between(
        to_time([START_MS + 700 * MINUTE_MS])[0], to_time([START_MS + 710 * MINUTE_MS])[0]
    ))
    assert with_gap.height < candles.height
    out = build_features(with_gap)
    assert out.height == N - (WARMUP_MINUTES - 1)  # the gap was filled, nothing was lost