"""
This file builds the model's features from the LATEST Binance candles, so the
API can make a prediction right now.

It reuses the training code at every step, so a live row is prepared exactly
like a training row (no train/serve skew):

    Binance REST klines -> format_klines + split_valid (same as backfill.py)
                        -> to_candles                  (same as load_candles)
                        -> build_features              (same as dataset.py)

Binance's REST klines have the same 12 columns as the daily history files, and
leave out outage minutes the same way.

The newest row is only served if it is as clean as a training row:
- its whole 24-hour look-back is real data (no outage minutes), and
- it is the newest closed candle, at most MAX_FEATURE_AGE old.
Otherwise FeaturesUnavailable is raised and the API answers "no prediction"
rather than a prediction from bad inputs.

Run it with:
    python -m src.features.live        # print the newest features for BTC and ETH
"""

import logging
from datetime import datetime, timedelta, timezone

import httpx
import polars as pl

from src.features.features import FEATURE_COLUMNS, WARMUP_MINUTES, build_features, to_candles
from src.ingest.backfill import HISTORY_SYMBOLS, KLINE_COLUMNS, KLINE_INTERVAL, format_klines, split_valid

log = logging.getLogger("live")

# data-api.binance.vision is Binance's public, market-data-only REST host
# (the collector's WebSocket uses the matching data-stream.binance.vision).
KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
PAGE_LIMIT = 1000                          # Binance's maximum candles per request
MINUTE_MS = 60_000
LOOKBACK_MINUTES = WARMUP_MINUTES + 60     # a full 24-hour look-back for the newest row, plus spare
MAX_FEATURE_AGE = timedelta(minutes=5)     # older than this and the data feed is treated as stale
LIVE_COLUMNS = ["symbol", "time", "close", *FEATURE_COLUMNS]


class FeaturesUnavailable(RuntimeError):
    """No clean, fresh feature row can be built right now."""


def floor_to_minute(moment: datetime) -> datetime:
    return moment.replace(second=0, microsecond=0)


def to_ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def fetch_kline_rows(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> list[list]:
    """Every 1-minute candle that opens in [start_ms, end_ms), page by page."""
    rows: list[list] = []
    start = start_ms
    while start < end_ms:
        response = client.get(KLINES_URL, params={
            "symbol": symbol,
            "interval": KLINE_INTERVAL,
            "startTime": start,
            "endTime": end_ms - 1,
            "limit": PAGE_LIMIT,
        })
        response.raise_for_status()
        page = response.json()
        if not page:
            break
        rows.extend(page)
        start = int(page[-1][0]) + MINUTE_MS
        if len(page) < PAGE_LIMIT:
            break
    return rows


def rest_to_candles(rows: list[list], symbol: str, now: datetime) -> pl.DataFrame:
    """Binance REST kline arrays to candles, through the same steps as the history download.

    The candle that is still forming (it closes after `now`) is dropped, as in training.
    Candles that fail the range check are dropped too, so they look like an outage.
    """
    if not rows:
        raise FeaturesUnavailable(f"{symbol}: Binance returned no candles")
    raw = pl.DataFrame(
        {name: [row[i] for row in rows] for i, name in enumerate(KLINE_COLUMNS)},
        strict=False,
    )
    formatted = format_klines(raw, symbol).with_columns(
        (pl.col("bar_close_ms") < to_ms(now)).alias("bar_is_closed")
    )
    good, bad = split_valid(formatted, "kline")
    if bad.height:
        log.warning("%s: %d live candles failed the range check and were dropped", symbol, bad.height)
    return to_candles(good)


def latest_features(
    candles: pl.DataFrame,
    now: datetime,
    symbols: list[str] = HISTORY_SYMBOLS,
    max_age: timedelta = MAX_FEATURE_AGE,
) -> pl.DataFrame:
    """The newest feature row per symbol, or FeaturesUnavailable if any symbol has no clean, fresh row."""
    features = build_features(candles)
    newest = features.sort("time").group_by("symbol", maintain_order=True).last()
    newest_candle = dict(candles.group_by("symbol").agg(pl.col("time").max()).iter_rows())

    problems = []
    for symbol in symbols:
        row = newest.filter(pl.col("symbol") == symbol)
        if symbol not in newest_candle:
            problems.append(f"{symbol}: no closed candles")
        elif row.is_empty():
            problems.append(f"{symbol}: no row with a clean 24-hour look-back (outage or too little history)")
        elif row["time"][0] != newest_candle[symbol]:
            problems.append(f"{symbol}: the newest candle's look-back touches an outage")
        elif now - (row["time"][0] + timedelta(minutes=1)) > max_age:
            problems.append(f"{symbol}: newest candle {row['time'][0]} is older than {max_age}")
    if problems:
        raise FeaturesUnavailable("; ".join(problems))

    return newest.filter(pl.col("symbol").is_in(symbols)).select(LIVE_COLUMNS).sort("symbol")


def fetch_recent_candles(
    client: httpx.Client,
    now: datetime,
    symbols: list[str] = HISTORY_SYMBOLS,
    minutes: int = LOOKBACK_MINUTES,
) -> pl.DataFrame:
    end = floor_to_minute(now) + timedelta(minutes=1)   # includes the forming candle; it is dropped later
    start = end - timedelta(minutes=minutes + 1)
    return pl.concat([
        rest_to_candles(fetch_kline_rows(client, symbol, to_ms(start), to_ms(end)), symbol, now)
        for symbol in symbols
    ])


def get_live_features(
    client: httpx.Client | None = None,
    now: datetime | None = None,
    symbols: list[str] = HISTORY_SYMBOLS,
) -> pl.DataFrame:
    """Fetch the latest candles from Binance and return one feature row per symbol."""
    now = now or datetime.now(timezone.utc)
    if client is None:
        with httpx.Client(timeout=10, transport=httpx.HTTPTransport(retries=2)) as own_client:
            candles = fetch_recent_candles(own_client, now, symbols)
    else:
        candles = fetch_recent_candles(client, now, symbols)
    return latest_features(candles, now, symbols)


def main() -> None:
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=5):
        print(get_live_features())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
