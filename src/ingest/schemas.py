"""
For this file it will take the data from binance for example and look wether its valid or not

If it is valid it will return the object with readable name if not then it will give us a rejection message and why it happened 

"""

import json
from enum import StrEnum
from typing import Literal, NamedTuple
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

class RejectReason(StrEnum):
    INVALID_JSON = "invalid_json"
    UNKNOWN_EVENT = "unknown_event"
    SCHEMA_ERROR = "schema_error"
    SEQUENCE_GAP = "sequence_gap"
    CROSSED_BOOK = "crossed_book"

class Message(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

class Trade(Message):
    event_type: Literal["trade"] = Field(alias="e")
    event_time_ms: int = Field(alias="E")
    symbol: str = Field(alias="s")
    trade_id: int = Field(alias="t")
    price: float = Field(alias="p", gt=0)
    quantity: float = Field(alias="q", gt=0)
    trade_time_ms: int = Field(alias="T")
    buyer_is_maker: bool = Field(alias="m")

class KlineBar(Message):
    start_ms: int = Field(alias="t")
    close_ms: int = Field(alias="T")
    interval: str = Field(alias="i")
    open: float = Field(alias="o", gt=0)
    high: float = Field(alias="h", gt=0)
    low: float = Field(alias="l", gt=0)
    close: float = Field(alias="c", gt=0)
    volume: float = Field(alias="v", ge=0)
    trade_count: int = Field(alias="n", ge=0)
    is_closed: bool = Field(alias="x")

    @model_validator(mode="after")
    def check_ohlc(self):
        if not (self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high):
            raise ValueError("open/close outside the low-high range")
        return self

class Kline(Message):
    event_type: Literal["kline"] = Field(alias="e")
    event_time_ms: int = Field(alias="E")
    symbol: str = Field(alias="s")
    bar: KlineBar = Field(alias="k")

class DepthUpdate(Message):
    event_type: Literal["depthUpdate"] = Field(alias="e")
    event_time_ms: int = Field(alias="E")
    symbol: str = Field(alias="s")
    first_update_id: int = Field(alias="U")
    final_update_id: int = Field(alias="u")
    bids: list[tuple[float, float]] = Field(alias="b")
    asks: list[tuple[float, float]] = Field(alias="a")

    @model_validator(mode="after")
    def check_levels(self):
        if self.first_update_id > self.final_update_id:
            raise ValueError("first_update_id is after final_update_id")
        for price, qty in self.bids + self.asks:
            if price <= 0 or qty < 0:
                raise ValueError(f"bad level price={price} qty={qty}")
        return self

SCHEMAS: dict[str, type[Message]] = {
    "trade": Trade,
    "kline": Kline,
    "depthUpdate": DepthUpdate,
}

class Rejection(NamedTuple):
    reason: RejectReason
    detail: str

def parse_message(raw: str) -> Message | Rejection:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return Rejection(RejectReason.INVALID_JSON, str(exc))

    # The combined-stream endpoint wraps messages as {"stream": ..., "data": {...}}.
    if isinstance(data, dict) and "data" in data and "stream" in data:
        data = data["data"]

    schema = SCHEMAS.get(data.get("e")) if isinstance(data, dict) else None
    if schema is None:
        return Rejection(RejectReason.UNKNOWN_EVENT, f"event type {data.get('e') if isinstance(data, dict) else None!r}")

    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(p) for p in first["loc"])
        return Rejection(RejectReason.SCHEMA_ERROR, f"{field}: {first['msg']}")