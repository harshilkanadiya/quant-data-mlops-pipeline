"""
Tests for the live feature pipeline (src/features/live.py). A fake Binance
REST server stands in for the real one, so nothing is downloaded.

The key test: a live feature row must equal the training feature row for the
same minute (no train/serve skew).
"""

import math
import random
from datetime import datetime, timedelta, timezone

import httpx
import polars as pl
import pytest

from src.features import live
from src.features.features import FEATURE_COLUMNS, WARMUP_MINUTES, build_features, load_candles
from src.ingest.backfill import KLINE_COLUMNS, format_klines

UTC = timezone.utc
MINUTE_MS = 60_000
NOW = datetime(2026, 12, 20, 12, 30, 20, tzinfo=UTC)     # 20 seconds into the 12:30 candle
HISTORY_START = datetime(2026, 12, 17, 0, 0, tzinfo=UTC)
SYMBOLS = ["BTCUSDT", "ETHUSDT"]


def kline(open_ms: int, close: float, seed: int) -> list:
    """One Binance REST kline: numbers come back as strings, like the real API."""
    rng = random.Random(seed)
    open_ = close * math.exp(rng.gauss(0, 0.0005))
    return [
        open_ms, f"{open_:.4f}", f"{max(open_, close) * 1.0005:.4f}", f"{min(open_, close) * 0.9995:.4f}",
        f"{close:.4f}", f"{rng.uniform(5, 15):.5f}", open_ms + MINUTE_MS - 1, "0", rng.randint(50, 150),
        "0", "0", "0",
    ]


def make_klines(symbol: str, start: datetime, end: datetime, skip: set[datetime] = frozenset()) -> list[list]:
    """A random walk of candles from start up to and including the one open at `end`."""
    rng = random.Random(symbol)
    rows, price, moment = [], 100.0 if symbol == "BTCUSDT" else 50.0, start
    while moment <= end:
        price *= math.exp(rng.gauss(0, 0.001))
        if moment not in skip:
            rows.append(kline(live.to_ms(moment), price, hash((symbol, moment))))
        moment += timedelta(minutes=1)
    return rows


class FakeBinance:
    """Answers /api/v3/klines like Binance: startTime/endTime filter on open time, at most `limit` rows."""

    def __init__(self, klines: dict[str, list[list]]):
        self.klines = klines
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.requests.append(params)
        start, end, limit = int(params["startTime"]), int(params["endTime"]), int(params["limit"])
        rows = [r for r in self.klines.get(params["symbol"], []) if start <= r[0] <= end][:limit]
        return httpx.Response(200, json=rows)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def fake_binance(skip: dict[str, set[datetime]] | None = None) -> FakeBinance:
    skip = skip or {}
    forming = live.floor_to_minute(NOW)
    return FakeBinance({s: make_klines(s, HISTORY_START, forming, skip.get(s, set())) for s in SYMBOLS})


# ---------- fetching ----------

def test_fetch_pages_through_more_than_one_request_without_gaps_or_repeats():
    binance = fake_binance()
    with binance.client() as client:
        candles = live.fetch_recent_candles(client, NOW, ["BTCUSDT"])

    assert len(binance.requests) == 2                       # 1,500 candles at 1,000 per page
    times = candles["time"]
    assert times.is_sorted() and times.n_unique() == candles.height
    assert (times.diff().drop_nulls() == timedelta(minutes=1)).all()


def test_the_candle_that_is_still_forming_is_dropped():
    with fake_binance().client() as client:
        candles = live.fetch_recent_candles(client, NOW, ["BTCUSDT"])
    assert candles["time"].max() == datetime(2026, 12, 20, 12, 29, tzinfo=UTC)
    assert candles.height == live.LOOKBACK_MINUTES


def test_an_empty_answer_is_reported_as_unavailable():
    with FakeBinance({}).client() as client, pytest.raises(live.FeaturesUnavailable, match="no candles"):
        live.fetch_recent_candles(client, NOW, ["BTCUSDT"])


def test_http_errors_are_not_hidden():
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(429)))
    with client, pytest.raises(httpx.HTTPStatusError):
        live.fetch_recent_candles(client, NOW, ["BTCUSDT"])


# ---------- same features as training ----------

def test_live_features_equal_the_training_features_for_the_same_minute(tmp_path):
    binance = fake_binance()
    with binance.client() as client:
        served = live.get_live_features(client, NOW, SYMBOLS)

    # the training path: history file columns -> parquet -> load_candles -> build_features
    newest_closed = live.floor_to_minute(NOW) - timedelta(minutes=1)
    for symbol in SYMBOLS:
        rows = [r for r in binance.klines[symbol] if r[0] <= live.to_ms(newest_closed)]
        raw = pl.DataFrame({name: [r[i] for r in rows] for i, name in enumerate(KLINE_COLUMNS)}, strict=False)
        (tmp_path / symbol).mkdir()
        format_klines(raw, symbol).write_parquet(tmp_path / symbol / "history.parquet")
    trained = build_features(load_candles(tmp_path)).filter(pl.col("time") == newest_closed).sort("symbol")

    assert served["symbol"].to_list() == SYMBOLS
    assert served["time"].to_list() == [newest_closed, newest_closed]
    for column in ["close", *FEATURE_COLUMNS]:
        assert served[column].to_list() == pytest.approx(trained[column].to_list(), rel=1e-9, abs=1e-12), column


def test_live_rows_have_the_model_columns_and_no_missing_values():
    with fake_binance().client() as client:
        served = live.get_live_features(client, NOW, SYMBOLS)
    assert served.columns == live.LIVE_COLUMNS
    assert served.height == 2
    assert served.select(FEATURE_COLUMNS).null_count().sum_horizontal().item() == 0


# ---------- refusing bad inputs ----------

def test_an_outage_in_the_look_back_makes_features_unavailable():
    outage = {datetime(2026, 12, 20, 3, 0, tzinfo=UTC)}          # one missing ETH minute, 9.5 hours ago
    with fake_binance({"ETHUSDT": outage}).client() as client:
        with pytest.raises(live.FeaturesUnavailable, match="ETHUSDT"):
            live.get_live_features(client, NOW, SYMBOLS)


def test_an_outage_older_than_the_look_back_does_not_matter():
    outage = {NOW.replace(second=0) - timedelta(minutes=WARMUP_MINUTES + 30)}
    with fake_binance({"ETHUSDT": outage}).client() as client:
        assert live.get_live_features(client, NOW, SYMBOLS).height == 2


def test_a_candle_that_fails_the_range_check_counts_as_an_outage():
    binance = fake_binance()
    bad = binance.klines["BTCUSDT"][-10]
    bad[3] = str(float(bad[4]) * 1.5)                              # low above the close
    with binance.client() as client, pytest.raises(live.FeaturesUnavailable, match="BTCUSDT"):
        live.get_live_features(client, NOW, SYMBOLS)


def test_stale_data_is_refused():
    with fake_binance().client() as client:
        candles = live.fetch_recent_candles(client, NOW, SYMBOLS)
    later = NOW + live.MAX_FEATURE_AGE + timedelta(minutes=1)
    with pytest.raises(live.FeaturesUnavailable, match="older than"):
        live.latest_features(candles, later, SYMBOLS)


def test_too_little_history_is_refused():
    with fake_binance().client() as client:
        candles = live.fetch_recent_candles(client, NOW, SYMBOLS)
    short = candles.filter(pl.col("time") > NOW - timedelta(minutes=WARMUP_MINUTES - 10))
    with pytest.raises(live.FeaturesUnavailable, match="clean 24-hour look-back"):
        live.latest_features(short, NOW, SYMBOLS)


def test_a_missing_symbol_is_refused():
    with fake_binance().client() as client:
        candles = live.fetch_recent_candles(client, NOW, ["BTCUSDT"])
    with pytest.raises(live.FeaturesUnavailable, match="ETHUSDT: no closed candles"):
        live.latest_features(candles, NOW, SYMBOLS)
