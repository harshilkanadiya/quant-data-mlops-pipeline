"""
This file makes a small DEMO model from made-up data, so the Docker image can
be tested where the real Binance data is not available (CI, a fresh laptop).

It is saved exactly like a real model (src.models.train.save_model), so the API
loads it the same way, but its metadata says "demo": true. It has learned
nothing about real markets: never serve or promote it.

Run it with:
    python -m src.api.demo_model --out data/models
"""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from src.features.features import FEATURE_COLUMNS
from src.models import models, train

DEMO_HOURS = 24 * 60
DEMO_VERSION = "demo"


def make_demo_rows(hours: int = DEMO_HOURS, seed: int = 0) -> pl.DataFrame:
    """Hourly rows for BTC and ETH with plausible feature ranges and a learnable label."""
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(hours=h) for h in range(hours)]
    frames = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        features = {name: rng.normal(scale=0.002, size=hours) for name in FEATURE_COLUMNS}
        features["volume_ratio"] = rng.lognormal(sigma=0.3, size=hours)
        features["trades_ratio"] = rng.lognormal(sigma=0.3, size=hours)
        features["range_position"] = rng.uniform(size=hours)
        features["hour"] = np.array([t.hour for t in times], dtype=np.int8)
        features["weekday"] = np.array([t.isoweekday() for t in times], dtype=np.int8)
        busy = features["volatility_60m"] > 0.001
        trade_label = np.where(busy, np.sign(features["return_5m"]), 0).astype(np.int8)
        frames.append(pl.DataFrame({
            "symbol": symbol, "time": times, **features,
            "future_return": trade_label * 0.004, "label": (trade_label > 0).astype(np.int8),
            "trade_label": trade_label,
        }))
    return pl.concat(frames).sort("time", "symbol")


def make_demo_model(out_dir: Path) -> Path:
    rows = make_demo_rows()
    saved = models.MAX_TREES, models.STOP_ROUNDS
    models.MAX_TREES, models.STOP_ROUNDS = 50, 10     # small and fast; this is not a real model
    try:
        model = train.fit_final_model(rows)
    finally:
        models.MAX_TREES, models.STOP_ROUNDS = saved
    metadata = train.build_metadata(model, train.FINAL_MODEL, rows, DEMO_VERSION, results_dir=out_dir)
    metadata["demo"] = True
    metadata["note"] = "trained on made-up data for testing the image; never serve or promote"
    return train.save_model(model, metadata, out_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Save a small demo model for testing the API image.")
    parser.add_argument("--out", type=Path, default=train.MODELS_DIR)
    args = parser.parse_args(argv)
    version_dir = make_demo_model(args.out)
    print(json.dumps({"saved": str(version_dir)}))


if __name__ == "__main__":
    main()
