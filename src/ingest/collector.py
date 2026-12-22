"""
REFERENCE ONLY: the pipeline trains on historical data (backfill.py) and never runs
this file. It is kept for anyone who wants to extend the project to live data or
paper trading.

basically this file is on top of schemas such that it constantly 
stays in connection with binance and parses message according to
the schemas wejust defined and stores it safely, also if the message is invalid it keeps it the dead letter file 
with a reason code we defined in schemas
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path


import polars as pl
import websockets

# paths and coins are shared with the rest of the pipeline
from src.config import DATA_DIR, DEAD_LETTER_PATH, SYMBOLS
from src.ingest.schemas import (
    DepthUpdate,
    Kline,
    Message,
    Rejection,
    RejectReason,
    Trade,
    parse_message,
)

log = logging.getLogger("collector")

BINANCE_WS_BASE = "wss://data-stream.binance.vision/stream"

STREAM_KINDS = ["trade", "kline_1m", "depth@100ms"]
STREAMS = [f"{symbol}@{kind}" for symbol in SYMBOLS for kind in STREAM_KINDS]

FLUSH_EVERY_N = 1_000
FLUSH_EVERY_S = 30.0

RECONNECT_MIN_S = 1.0
RECONNECT_MAX_S = 60.0

def write_dead_letter(raw: str, rejection: Rejection) -> None:
    DEAD_LETTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "received_at": datetime.now(timezone.utc).isoformat(),
        "reason": rejection.reason.value,
        "detail": rejection.detail,
        "raw": raw,
    }
    with DEAD_LETTER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    log.warning("dead-lettered %s: %s", rejection.reason.value, rejection.detail)

def to_row(msg: Message, received_at: datetime) -> dict:
    row = msg.model_dump()
    if isinstance(msg, Kline):
        bar = row.pop("bar")
        row.update({f"bar_{key}": value for key, value in bar.items()})
    if isinstance(msg, DepthUpdate):
        row["bids"] = [list(level) for level in msg.bids]
        row["asks"] = [list(level) for level in msg.asks]
    row["received_at"] = received_at
    return row



LIST_COLUMNS = {
    "bids": pl.List(pl.List(pl.Float64)),
    "asks": pl.List(pl.List(pl.Float64)),
}


class ParquetBuffer:
    def __init__(self, root: Path = DATA_DIR) -> None:
        self.root = root
        self.rows: dict[str, list[dict]] = {}
        self.count = 0
        self.last_flush = time.monotonic()

    def add(self, msg: Message, received_at: datetime) -> None:
        self.rows.setdefault(msg.event_type, []).append(to_row(msg, received_at))
        self.count += 1

    def should_flush(self) -> bool:
        too_many = self.count >= FLUSH_EVERY_N
        too_old = time.monotonic() - self.last_flush >= FLUSH_EVERY_S
        return too_many or too_old

    def flush(self) -> None:
        now = datetime.now(timezone.utc)
        for event_type in list(self.rows):
            rows = self.rows[event_type]
            if not rows:
                continue
            folder = self.root / event_type / f"date={now:%Y-%m-%d}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{now:%H%M%S_%f}.parquet"
            tmp = path.with_suffix(".parquet.tmp")
            df = pl.DataFrame(rows, schema_overrides=LIST_COLUMNS, infer_schema_length=None)
            df.write_parquet(tmp)
            tmp.replace(path)
            log.info("wrote %d %s rows to %s", len(rows), event_type, path)
            self.rows[event_type] = []
        self.rows.clear()
        self.count = 0
        self.last_flush = time.monotonic()


class SequenceTracker:
    def __init__(self) -> None:
        self.last_update_id: dict[str, int] = {}

    def check(self, msg: DepthUpdate) -> Rejection | None:
        previous = self.last_update_id.get(msg.symbol)
        self.last_update_id[msg.symbol] = msg.final_update_id
        if previous is None:
            return None
        expected = previous + 1
        if msg.first_update_id != expected:
            return Rejection(
                RejectReason.SEQUENCE_GAP,
                f"{msg.symbol}: expected U={expected}, got U={msg.first_update_id}",
            )
        return None


def handle_message(
    raw: str, received_at: datetime, buffer: ParquetBuffer, tracker: SequenceTracker
) -> None:
    result = parse_message(raw)
    if isinstance(result, Rejection):
        write_dead_letter(raw, result)
        return
    if isinstance(result, DepthUpdate):
        gap = tracker.check(result)
        if gap is not None:
            write_dead_letter(raw, gap)
    buffer.add(result, received_at)
    if buffer.should_flush():
        buffer.flush()


async def collect(buffer: ParquetBuffer, tracker: SequenceTracker) -> None:
    url = f"{BINANCE_WS_BASE}?streams={'/'.join(STREAMS)}"
    delay = RECONNECT_MIN_S
    while True:
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                log.info("connected to %d streams", len(STREAMS))
                delay = RECONNECT_MIN_S
                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=FLUSH_EVERY_S)
                    except TimeoutError:
                        buffer.flush()
                        continue
                    handle_message(raw, datetime.now(timezone.utc), buffer, tracker)
        except (websockets.WebSocketException, OSError) as exc:
            log.warning("connection lost (%s); reconnecting in %.0fs", exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, RECONNECT_MAX_S)


async def main() -> None:
    buffer = ParquetBuffer()
    tracker = SequenceTracker()
    try:
        await collect(buffer, tracker)
    finally:
        buffer.flush()
        log.info("final flush done, collector stopped")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
