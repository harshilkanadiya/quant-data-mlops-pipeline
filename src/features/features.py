"""
for this file we are turning our raw data from injest tnto model features. 
Every features will use our current and past candel to predict the future
so the code will also work for paper trading 
"""

from pathlib import Path

import polars as pl

from src.ingest.collector import DATA_DIR

KLINE_DIR = DATA_DIR / "kline"

RETURN_WINDOWS = [5, 15, 60, 240]
VOLATILITY_WINDOWS = [15, 60, 240]
VOLUME_WINDOW = 60
VOLUME_BASELINE = 1440
RANGE_WINDOW = 60
WARMUP_MINUTES = VOLUME_BASELINE

FEATURE_COLUMNS = (
    [f"return_{w}m" for w in RETURN_WINDOWS]
    + [f"volatility_{w}m" for w in VOLATILITY_WINDOWS]
    + ["volume_ratio", "trades_ratio", "range_position", "hour", "weekday"]
)
# whole-number features and their possible values (polars weekday: Monday = 1 ... Sunday = 7)
INTEGER_FEATURE_RANGES = {"hour": (0, 23), "weekday": (1, 7)}

def load_candles(path: Path = KLINE_DIR) -> pl.DataFrame:
    return to_candles(pl.read_parquet(str(path / "**" / "*.parquet")))


def to_candles(kline_rows: pl.DataFrame) -> pl.DataFrame:
    """Stored kline rows (collector / backfill columns) to one clean candle per symbol and minute.

    Used for both the training data (load_candles) and live serving (src/features/live.py),
    so the two can never be prepared differently.
    """
    return (
        kline_rows
        .filter(pl.col("bar_is_closed"))
        .sort("symbol", "bar_start_ms")
        .unique(subset=["symbol", "bar_start_ms"], keep="first", maintain_order=True)
        .select(
            "symbol",
            pl.from_epoch("bar_start_ms", time_unit="ms").dt.replace_time_zone("UTC").alias("time"),
            pl.col("bar_open").alias("open"),
            pl.col("bar_high").alias("high"),
            pl.col("bar_low").alias("low"),
            pl.col("bar_close").alias("close"),
            pl.col("bar_volume").alias("volume"),
            pl.col("bar_trade_count").alias("trades"),
        )
    )

def fill_missing_minutes(candles: pl.DataFrame) -> pl.DataFrame:
    filled = (
        candles.with_columns(pl.lit(False).alias("is_filled"))
        .upsample(time_column="time", every="1m", group_by="symbol")
        .with_columns(pl.col("symbol").forward_fill())
        .with_columns(pl.col("close").forward_fill().over("symbol"))
    )
    return filled.with_columns(
        pl.col("is_filled").fill_null(True),
        pl.col("open").fill_null(pl.col("close")),
        pl.col("high").fill_null(pl.col("close")),
        pl.col("low").fill_null(pl.col("close")),
        pl.col("volume").fill_null(0.0),
        pl.col("trades").fill_null(0),
    )

def add_return_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        (pl.col("close") / pl.col("close").shift(w)).log().over("symbol").alias(f"return_{w}m")
        for w in RETURN_WINDOWS
    )

def add_volatility_features(df: pl.DataFrame) -> pl.DataFrame:
    one_minute = (pl.col("close") / pl.col("close").shift(1)).log()
    return df.with_columns(
        one_minute.rolling_std(w).over("symbol").alias(f"volatility_{w}m")
        for w in VOLATILITY_WINDOWS
    )

def add_volume_features(df: pl.DataFrame) -> pl.DataFrame:
    scale = VOLUME_BASELINE / VOLUME_WINDOW
    return df.with_columns(
        (pl.col("volume").rolling_sum(VOLUME_WINDOW) * scale
         / pl.col("volume").rolling_sum(VOLUME_BASELINE)).over("symbol").alias("volume_ratio"),
        (pl.col("trades").rolling_sum(VOLUME_WINDOW) * scale
         / pl.col("trades").rolling_sum(VOLUME_BASELINE)).over("symbol").alias("trades_ratio"),
    )

def add_range_features(df: pl.DataFrame) -> pl.DataFrame:
    low = pl.col("low").rolling_min(RANGE_WINDOW)
    high = pl.col("high").rolling_max(RANGE_WINDOW)
    return df.with_columns(
        ((pl.col("close") - low) / (high - low)).over("symbol").fill_nan(0.5).alias("range_position")
    )

def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col("time").dt.hour().alias("hour"),
        pl.col("time").dt.weekday().alias("weekday"),
    )

def drop_invalid_rows(df: pl.DataFrame) -> pl.DataFrame:
    """
    Keep only rows whose whole look-back window (WARMUP_MINUTES, the longest
    window any feature uses) is real Binance data. A row is dropped if:
    - any minute in its window was invented by fill_missing_minutes (an outage),
    - it is in the warm-up at the start of the data (window not full yet),
    - any feature is NaN (e.g. 0/0 volume ratio) - NaN is not null in polars.
    """
    touches_gap = pl.col("is_filled").cast(pl.Int8).rolling_max(WARMUP_MINUTES).over("symbol")
    float_features = [name for name in FEATURE_COLUMNS if df.schema[name].is_float()]
    return (
        df.filter(touches_gap == 0)
        .with_columns(pl.col(float_features).fill_nan(None))
        .drop_nulls(FEATURE_COLUMNS)
        .drop("is_filled")
    )

def build_features(candles: pl.DataFrame) -> pl.DataFrame:
    df = fill_missing_minutes(candles)
    df = add_return_features(df)
    df = add_volatility_features(df)
    df = add_volume_features(df)
    df = add_range_features(df)
    df = add_time_features(df)
    return drop_invalid_rows(df)










