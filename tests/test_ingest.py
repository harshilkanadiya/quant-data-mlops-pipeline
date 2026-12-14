"""
basically this file tests all the code of injest and 
checks if historical data and live data are in same format 
or not 
"""

import io
import json
import zipfile
from datetime import date, datetime, timezone

import polars as pl
import pytest

import src.ingest.backfill as backfill
import src.ingest.collector as collector
from src.ingest.schemas import DepthUpdate, Rejection, RejectReason, Trade, parse_message

NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)

TRADE = {"e": "trade", "E": 1, "s": "BTCUSDT", "t": 7, "p": "100.5", "q": "2", "T": 1, "m": True}
KLINE = {"e": "kline", "E": 1, "s": "BTCUSDT", "k": {
    "t": 1735689600000, "T": 1735689659999, "i": "1m",
    "o": "100", "h": "110", "l": "90", "c": "105", "v": "3", "n": 4, "x": True}}
DEPTH = {"e": "depthUpdate", "E": 1, "s": "BTCUSDT", "U": 10, "u": 12,
         "b": [["100", "1.5"]], "a": [["101", "2"]]}


def make(base: dict, **changes) -> str:
    message = json.loads(json.dumps(base))
    for key, value in changes.items():
        if key in message:
            message[key] = value
        else:
            message["k"][key] = value
    return json.dumps(message)


@pytest.fixture(autouse=True)
def temp_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "DATA_DIR", tmp_path / "raw")
    monkeypatch.setattr(backfill, "DATA_DIR", tmp_path / "raw")
    monkeypatch.setattr(collector, "DEAD_LETTER_PATH", tmp_path / "dead_letter.jsonl")
    return tmp_path

def test_valid_trade_is_parsed_with_readable_names():
    result = parse_message(make(TRADE))
    assert isinstance(result, Trade)
    assert result.price == 100.5
    assert result.buyer_is_maker is True


def test_combined_stream_wrapper_is_removed():
    wrapped = json.dumps({"stream": "btcusdt@trade", "data": TRADE})
    assert isinstance(parse_message(wrapped), Trade)


@pytest.mark.parametrize("raw, reason", [
    ("not json", RejectReason.INVALID_JSON),
    (make(TRADE, e="aggTrade"), RejectReason.UNKNOWN_EVENT),
    (make(TRADE, p="0"), RejectReason.SCHEMA_ERROR),
    (make(TRADE, q="-1"), RejectReason.SCHEMA_ERROR),
    (make(KLINE, o="120"), RejectReason.SCHEMA_ERROR),
    (make(DEPTH, U=20), RejectReason.SCHEMA_ERROR),
])
def test_bad_messages_are_rejected_with_reason(raw, reason):
    result = parse_message(raw)
    assert isinstance(result, Rejection)
    assert result.reason == reason

def test_to_row_flattens_kline_bar():
    row = collector.to_row(parse_message(make(KLINE)), NOW)
    assert "bar" not in row
    assert row["bar_open"] == 100.0
    assert row["bar_is_closed"] is True
    assert row["received_at"] == NOW


def test_to_row_turns_depth_levels_into_lists():
    row = collector.to_row(parse_message(make(DEPTH)), NOW)
    assert row["bids"] == [[100.0, 1.5]]
    assert row["asks"] == [[101.0, 2.0]]


def depth(symbol: str, first: int, final: int) -> DepthUpdate:
    return parse_message(make(DEPTH, s=symbol, U=first, u=final))


def test_continuous_depth_updates_pass():
    tracker = collector.SequenceTracker()
    assert tracker.check(depth("BTCUSDT", 100, 105)) is None
    assert tracker.check(depth("BTCUSDT", 106, 110)) is None


def test_missing_depth_updates_are_flagged():
    tracker = collector.SequenceTracker()
    tracker.check(depth("BTCUSDT", 100, 105))
    gap = tracker.check(depth("BTCUSDT", 120, 125))
    assert gap.reason == RejectReason.SEQUENCE_GAP
    assert "expected U=106" in gap.detail


def test_symbols_are_tracked_separately():
    tracker = collector.SequenceTracker()
    tracker.check(depth("BTCUSDT", 100, 105))
    assert tracker.check(depth("ETHUSDT", 5000, 5005)) is None


def test_flush_writes_one_file_per_type_and_empties_buffer(temp_storage):
    buffer = collector.ParquetBuffer(temp_storage / "raw")
    buffer.add(parse_message(make(TRADE)), NOW)
    buffer.add(parse_message(make(TRADE)), NOW)
    buffer.add(parse_message(make(KLINE)), NOW)
    buffer.flush()
    trades = pl.read_parquet(temp_storage / "raw" / "trade" / "**" / "*.parquet")
    klines = pl.read_parquet(temp_storage / "raw" / "kline" / "**" / "*.parquet")
    assert trades.height == 2
    assert klines.height == 1
    assert buffer.count == 0
    assert not list((temp_storage / "raw").rglob("*.tmp"))


def test_should_flush_after_enough_messages(monkeypatch):
    monkeypatch.setattr(collector, "FLUSH_EVERY_N", 2)
    buffer = collector.ParquetBuffer()
    buffer.add(parse_message(make(TRADE)), NOW)
    assert not buffer.should_flush()
    buffer.add(parse_message(make(TRADE)), NOW)
    assert buffer.should_flush()


def test_failed_flush_does_not_duplicate_rows(temp_storage, monkeypatch):
    buffer = collector.ParquetBuffer(temp_storage / "raw")
    buffer.add(parse_message(make(TRADE)), NOW)
    buffer.add(parse_message(make(DEPTH)), NOW)

    real_write = pl.DataFrame.write_parquet
    calls = []

    def fail_second_write(self, path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return real_write(self, path, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", fail_second_write)
    with pytest.raises(OSError):
        buffer.flush()
    monkeypatch.setattr(pl.DataFrame, "write_parquet", real_write)
    buffer.flush()

    all_rows = sum(pl.read_parquet(f).height for f in (temp_storage / "raw").rglob("*.parquet"))
    assert all_rows == 2


def test_rejected_message_goes_to_dead_letter(temp_storage):
    buffer = collector.ParquetBuffer(temp_storage / "raw")
    collector.handle_message("not json", NOW, buffer, collector.SequenceTracker())
    lines = (temp_storage / "dead_letter.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    assert record["reason"] == "invalid_json"
    assert record["raw"] == "not json"
    assert buffer.count == 0


def test_depth_gap_is_dead_lettered_but_still_stored(temp_storage):
    buffer = collector.ParquetBuffer(temp_storage / "raw")
    tracker = collector.SequenceTracker()
    collector.handle_message(make(DEPTH, U=100, u=105), NOW, buffer, tracker)
    collector.handle_message(make(DEPTH, U=120, u=125), NOW, buffer, tracker)
    record = json.loads((temp_storage / "dead_letter.jsonl").read_text(encoding="utf-8"))
    assert record["reason"] == "sequence_gap"
    assert buffer.count == 2

KLINE_CSV_ROW = "1735689600000000,100,110,90,105,3,1735689659999999,300,4,1,100,0"


def history_klines(csv_text: str = KLINE_CSV_ROW) -> pl.DataFrame:
    raw = pl.read_csv(io.BytesIO(csv_text.encode()), has_header=False,
                      new_columns=backfill.KLINE_COLUMNS)
    return backfill.format_klines(raw, "BTCUSDT")


def test_to_ms_converts_microseconds_and_keeps_milliseconds():
    df = pl.DataFrame({"t": [1735603200000, 1735689600000000]})
    assert df.select(backfill.to_ms("t"))["t"].to_list() == [1735603200000, 1735689600000]


def test_history_klines_match_live_columns_and_types():
    live = pl.DataFrame([collector.to_row(parse_message(make(KLINE)), NOW)])
    history = history_klines()
    assert history.schema == live.schema


def test_history_kline_values_are_converted():
    row = history_klines().row(0, named=True)
    assert row["bar_start_ms"] == 1735689600000
    assert row["bar_close_ms"] == 1735689659999
    assert row["bar_open"] == 100.0
    assert row["bar_is_closed"] is True
    assert row["received_at"] is None


def test_split_valid_rejects_same_candle_as_schema():
    assert isinstance(parse_message(make(KLINE, o="120")), Rejection)
    bad_csv = "1735689600000000,120,110,90,105,3,1735689659999999,300,4,1,100,0"
    good, bad = backfill.split_valid(history_klines(bad_csv), "kline")
    assert good.height == 0
    assert bad.height == 1


def test_split_valid_does_not_lose_rows_with_missing_values():
    rows = history_klines(KLINE_CSV_ROW + "\n" + "1735689660000000,100,110,,105,3,1735689719999999,300,4,1,100,0")
    good, bad = backfill.split_valid(rows, "kline")
    assert good.height == 1
    assert bad.height == 1


def fake_zip(csv_text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("BTCUSDT-1m-2025-01-01.csv", csv_text)
    return buffer.getvalue()


def test_backfill_day_writes_then_skips(monkeypatch):
    downloads = []

    def fake_download(client, url):
        downloads.append(url)
        return fake_zip(KLINE_CSV_ROW)

    monkeypatch.setattr(backfill, "download", fake_download)
    day = date(2025, 1, 1)
    assert backfill.backfill_day(None, "kline", "BTCUSDT", day) == "written"
    assert backfill.backfill_day(None, "kline", "BTCUSDT", day) == "skipped"
    assert len(downloads) == 1
    assert pl.read_parquet(backfill.output_path("kline", "BTCUSDT", day)).height == 1


def test_backfill_day_reports_missing_file(monkeypatch):
    monkeypatch.setattr(backfill, "download", lambda client, url: None)
    assert backfill.backfill_day(None, "kline", "BTCUSDT", date(2025, 1, 1)) == "missing"

