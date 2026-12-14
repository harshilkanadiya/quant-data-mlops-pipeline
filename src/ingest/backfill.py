"""
For this file we will downlaoded historical data from binance and we
are trying to format it in such a way that it will be same 
as the live data we are pulling from binance
"""

import hashlib
import io
import json
import logging
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl

from src.ingest.collector import DATA_DIR, SYMBOLS, write_dead_letter
from src.ingest.schemas import Rejection, RejectReason

log = logging.getLogger("backfill")
BASE_URL = "https://data.binance.vision/data/spot/daily"
HISTORY_SYMBOLS = [symbol.upper() for symbol in SYMBOLS]
KINDS = ["kline"]
KLINE_INTERVAL = "1m"

DAYS_BACK = 730
END_DATE = datetime.now(timezone.utc).date() - timedelta(days=1)
START_DATE = END_DATE - timedelta(days=DAYS_BACK - 1)

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_base", "taker_buy_quote", "ignore",
]
TRADE_COLUMNS = [
    "id", "price", "qty", "quote_qty", "time", "is_buyer_maker", "is_best_match",
]

def file_url(kind: str, symbol: str, day: date) -> str:
    if kind == "kline":
        return f"{BASE_URL}/klines/{symbol}/{KLINE_INTERVAL}/{symbol}-{KLINE_INTERVAL}-{day}.zip"
    return f"{BASE_URL}/trades/{symbol}/{symbol}-trades-{day}.zip"

def download(client: httpx.Client, url: str) -> bytes | None:
    response = client.get(url)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    checksum = client.get(url + ".CHECKSUM")
    checksum.raise_for_status()
    expected = checksum.text.split()[0]
    actual = hashlib.sha256(response.content).hexdigest()
    if actual != expected:
        raise ValueError(f"checksum mismatch for {url}")
    return response.content

def read_csv(zip_bytes: bytes, columns: list[str]) -> pl.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        csv_bytes = archive.read(archive.namelist()[0])
    return pl.read_csv(csv_bytes, has_header=False, new_columns=columns)

def to_ms(column: str) -> pl.Expr:
    value = pl.col(column)
    return pl.when(value >= 10**14).then(value // 1000).otherwise(value)

def format_klines(raw: pl.DataFrame, symbol: str) -> pl.DataFrame:
    return raw.select(
        pl.lit("kline").alias("event_type"),
        to_ms("close_time").alias("event_time_ms"),
        pl.lit(symbol).alias("symbol"),
        to_ms("open_time").alias("bar_start_ms"),
        to_ms("close_time").alias("bar_close_ms"),
        pl.lit(KLINE_INTERVAL).alias("bar_interval"),
        pl.col("open").cast(pl.Float64).alias("bar_open"),
        pl.col("high").cast(pl.Float64).alias("bar_high"),
        pl.col("low").cast(pl.Float64).alias("bar_low"),
        pl.col("close").cast(pl.Float64).alias("bar_close"),
        pl.col("volume").cast(pl.Float64).alias("bar_volume"),
        pl.col("count").cast(pl.Int64).alias("bar_trade_count"),
        pl.lit(True).alias("bar_is_closed"),
        pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("received_at"),
    )

def format_trades(raw: pl.DataFrame, symbol: str) -> pl.DataFrame:
    return raw.select(
        pl.lit("trade").alias("event_type"),
        to_ms("time").alias("event_time_ms"),
        pl.lit(symbol).alias("symbol"),
        pl.col("id").cast(pl.Int64).alias("trade_id"),
        pl.col("price").cast(pl.Float64).alias("price"),
        pl.col("qty").cast(pl.Float64).alias("quantity"),
        to_ms("time").alias("trade_time_ms"),
        pl.col("is_buyer_maker").cast(pl.String).str.to_lowercase().eq("true").alias("buyer_is_maker"),
        pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("received_at"),
    )

def split_valid(rows: pl.DataFrame, kind: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    if kind == "kline":
        ok = (
            (pl.col("bar_low") > 0)
            & (pl.col("bar_volume") >= 0)
            & (pl.col("bar_trade_count") >= 0)
            & (pl.col("bar_low") <= pl.min_horizontal("bar_open", "bar_close"))
            & (pl.max_horizontal("bar_open", "bar_close") <= pl.col("bar_high"))
        )
    else:
        ok = (pl.col("price") > 0) & (pl.col("quantity") > 0)
    ok = ok.fill_null(False)
    return rows.filter(ok), rows.filter(~ok)

def output_path(kind: str, symbol: str, day: date) -> Path:
    return DATA_DIR / kind / f"date={day}" / f"history_{symbol}.parquet"

def write_day(rows: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    rows.write_parquet(tmp)
    tmp.replace(path)

def backfill_day(client: httpx.Client, kind: str, symbol: str, day: date) -> str:
    path = output_path(kind, symbol, day)
    if path.exists():
        return "skipped"
    zip_bytes = download(client, file_url(kind, symbol, day))
    if zip_bytes is None:
        log.warning("no file yet for %s %s %s", kind, symbol, day)
        return "missing"
    if kind == "kline":
        rows = format_klines(read_csv(zip_bytes, KLINE_COLUMNS), symbol)
    else:
        rows = format_trades(read_csv(zip_bytes, TRADE_COLUMNS), symbol)
    good, bad = split_valid(rows, kind)
    for row in bad.iter_rows(named=True):
        write_dead_letter(
            json.dumps(row, default=str),
            Rejection(RejectReason.SCHEMA_ERROR, f"backfill {kind} {symbol} {day}: failed range check"),
        )
    write_day(good, path)
    log.info("wrote %d %s rows for %s %s (%d rejected)", good.height, kind, symbol, day, bad.height)
    return "written"

def main() -> None:
    days = [START_DATE + timedelta(days=i) for i in range((END_DATE - START_DATE).days + 1)]
    transport = httpx.HTTPTransport(retries=3)
    with httpx.Client(timeout=60, follow_redirects=True, transport=transport) as client:
        for kind in KINDS:
            for symbol in HISTORY_SYMBOLS:
                results = Counter()
                for day in days:
                    try:
                        results[backfill_day(client, kind, symbol, day)] += 1
                    except (httpx.HTTPError, ValueError) as exc:
                        log.error("failed %s %s %s: %s", kind, symbol, day, exc)
                        results["failed"] += 1
                log.info("%s %s finished: %s", kind, symbol, dict(results))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()






