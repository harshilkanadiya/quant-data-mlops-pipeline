"""
This file turns the 1-minute candles saved by backfill.py into the 12 numbers
(features) the model learns from.

Golden rule: a feature at time t may only use candles that were finished at or
before t. Nothing here ever looks forward, so the same file can later be used
for live predictions without training and serving drifting apart.

Every feature is relative (a return, a ratio or a position), never a raw price,
so it means the same thing at $40,000 and at $120,000.

About time: each row's `time` is the moment its candle FINISHED (candle start
+ 1 minute). That is the moment the information became known, so it is the
earliest moment a prediction can be made from that row.
"""

import logging
from pathlib import Path

import polars as pl

log = logging.getLogger("features")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_KLINE_DIR = PROJECT_ROOT / "data" / "raw" / "kline"

INTERVAL_MS = 60_000  # one candle = one minute

RETURN_WINDOWS = (5, 15, 60, 240)  # minutes
VOLATILITY_WINDOWS = (15, 60, 240)  # minutes
VOLUME_WINDOW = 60  # "last hour" ...
VOLUME_BASELINE = 1440  # ... compared with the average hour of the last day
RANGE_WINDOW = 60

# Rows needed before every feature has a value (the longest look-back).
WARMUP_MINUTES = max(
    max(RETURN_WINDOWS), max(VOLATILITY_WINDOWS) + 1, VOLUME_BASELINE, RANGE_WINDOW
)

# The single list of model inputs. Everything else reads it from here.
FEATURE_COLUMNS = (
    [f"return_{w}m" for w in RETURN_WINDOWS]
    + [f"volatility_{w}m" for w in VOLATILITY_WINDOWS]
    + ["volume_ratio", "trades_ratio", "range_position", "hour", "weekday"]
)

# Columns as saved by backfill.py and collector.py (same names in both).
SAVED_COLUMNS = [
    "symbol", "event_time_ms", "bar_start_ms", "bar_open", "bar_high", "bar_low",
    "bar_close", "bar_volume", "bar_trade_count", "bar_is_closed",
]
CANDLE_COLUMNS = ["symbol", "time", "open", "high", "low", "close", "volume", "trades"]


def load_candles(root: Path = RAW_KLINE_DIR) -> pl.DataFrame:
    """Read every saved candle and return one tidy table, oldest first.

    - keeps only finished candles (the live stream also sends unfinished ones)
    - if a minute appears twice (history + live), keeps the latest copy
    - renames columns to open/high/low/close/volume/trades
    - adds `time` (UTC): the moment the candle finished
    """
    files = sorted(root.glob("date=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no candle files under {root}; run backfill.py first")

    raw = pl.concat(
        [pl.read_parquet(path, columns=SAVED_COLUMNS) for path in files],
        how="vertical_relaxed",
    )
    return (
        raw.filter(pl.col("bar_is_closed"))
        .sort("event_time_ms")
        .unique(subset=["symbol", "bar_start_ms"], keep="last", maintain_order=True)
        .select(
            "symbol",
            (pl.col("bar_start_ms") + INTERVAL_MS)
            .cast(pl.Datetime("ms"))
            .dt.replace_time_zone("UTC")
            .alias("time"),
            pl.col("bar_open").alias("open"),
            pl.col("bar_high").alias("high"),
            pl.col("bar_low").alias("low"),
            pl.col("bar_close").alias("close"),
            pl.col("bar_volume").alias("volume"),
            pl.col("bar_trade_count").alias("trades"),
        )
        .sort("symbol", "time")
    )


def fill_missing_minutes(df: pl.DataFrame) -> pl.DataFrame:
    """Make sure every symbol has one row for every minute.

    A missing minute becomes a flat candle: the previous close is carried
    forward and the volume and trade count are 0. This way "60 rows" always
    means "60 real minutes", even after downtime in the live collector.
    """
    parts = []
    for part in df.sort("symbol", "time").partition_by("symbol", maintain_order=True):
        symbol = part["symbol"][0]
        grid = pl.datetime_range(
            part["time"].min(), part["time"].max(), interval="1m", time_unit="ms", eager=True
        ).alias("time")
        full = grid.to_frame().join(part.drop("symbol"), on="time", how="left")
        full = full.with_columns(
            pl.col("close").forward_fill(), pl.lit(symbol).alias("symbol")
        ).with_columns(
            pl.col("open", "high", "low").fill_null(pl.col("close")),
            pl.col("volume", "trades").fill_null(0),
        )
        parts.append(full.select(df.columns))
    return pl.concat(parts)


def add_return_features(df: pl.DataFrame, windows: tuple[int, ...] = RETURN_WINDOWS) -> pl.DataFrame:
    """return_<w>m: how much the price changed over the last w minutes (log ratio)."""
    return df.with_columns(
        (pl.col("close") / pl.col("close").shift(w)).log().over("symbol").alias(f"return_{w}m")
        for w in windows
    )


def add_volatility_features(
    df: pl.DataFrame, windows: tuple[int, ...] = VOLATILITY_WINDOWS
) -> pl.DataFrame:
    """volatility_<w>m: how jumpy the price was (std of 1-minute log returns over w minutes)."""
    one_minute_return = pl.col("close").log().diff()
    return df.with_columns(
        one_minute_return.rolling_std(window_size=w).over("symbol").alias(f"volatility_{w}m")
        for w in windows
    )


def _activity_ratio(column: str, window: int, baseline: int) -> pl.Expr:
    """Last `window` minutes of `column`, compared with the average window of the last `baseline`."""
    recent = pl.col(column).rolling_sum(window_size=window).over("symbol")
    usual = pl.col(column).rolling_sum(window_size=baseline).over("symbol")
    return pl.when(usual > 0).then(recent * (baseline / window) / usual).otherwise(None)


def add_volume_features(
    df: pl.DataFrame, window: int = VOLUME_WINDOW, baseline: int = VOLUME_BASELINE
) -> pl.DataFrame:
    """volume_ratio / trades_ratio: is activity above (>1) or below (<1) normal?"""
    return df.with_columns(
        _activity_ratio("volume", window, baseline).alias("volume_ratio"),
        _activity_ratio("trades", window, baseline).alias("trades_ratio"),
    )


def add_range_features(df: pl.DataFrame, window: int = RANGE_WINDOW) -> pl.DataFrame:
    """range_position: 0 = price at the lowest point of the last hour, 1 = at the highest."""
    low = pl.col("low").rolling_min(window_size=window).over("symbol")
    high = pl.col("high").rolling_max(window_size=window).over("symbol")
    return df.with_columns(
        pl.when(high > low)
        .then((pl.col("close") - low) / (high - low))
        .when(high == low)
        .then(0.5)  # flat hour: the price is neither high nor low
        .otherwise(None)
        .alias("range_position")
    )


def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    """hour (UTC, 0-23) and weekday (1 = Monday ... 7 = Sunday): trading sessions and weekends."""
    return df.with_columns(
        pl.col("time").dt.hour().alias("hour"),
        pl.col("time").dt.weekday().alias("weekday"),
    )


def build_features(candles: pl.DataFrame) -> pl.DataFrame:
    """Candles in, candles plus the 12 features out. Rows without a full look-back are dropped."""
    df = fill_missing_minutes(candles)
    df = add_return_features(df)
    df = add_volatility_features(df)
    df = add_volume_features(df)
    df = add_range_features(df)
    df = add_time_features(df)
    out = df.drop_nulls(FEATURE_COLUMNS).sort("symbol", "time")
    log.info("built %d feature rows from %d candles", out.height, candles.height)
    return out