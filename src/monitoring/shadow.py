"""
This file runs SHADOW MODE: the model makes a real prediction every hour from
live Binance data, nothing is traded, and an hour later the prediction is
checked against what actually happened.

Each run (once an hour, a few minutes after the hour) does three steps:
1. predict  for the hour that just started (the candle at HH:00, as in training),
            and append it to predictions.csv
2. resolve  earlier predictions whose hour is over: future_return and trade_label
3. report   write report.md: accuracy and log loss on resolved predictions, the
            long-only backtest after fees, and the drift checks (drift.py)

Everything lives in one folder (in CI: the shadow-log branch):
    model/<version>/          the model being watched (copied by `init`)
    reference_profile.json    the training window, for the drift checks
    predictions.csv           one row per coin per hour, resolved later
    report.md                 the latest summary

Run it with:
    python -m src.monitoring.shadow init --model-dir data/models/<version> --out ../shadow-data
    python -m src.monitoring.shadow run --dir ../shadow-data
"""

import argparse
import logging
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from src.api.loader import LoadedModel, load_from_dir
from src.backtest.backtest import run_backtest
from src.features.dataset import FEATURES_DIR, ROUND_TRIP_COST
from src.features.features import FEATURE_COLUMNS
from src.features.live import FeaturesUnavailable, fetch_recent_candles, latest_features
from src.models.data import load_development_data
from src.models.evaluate import score
from src.models.train import METADATA_FILE, MODEL_FILE, latest_version_dir
from src.monitoring import drift

log = logging.getLogger("shadow")

MODEL_SUBDIR = "model"
PROFILE_FILE = "reference_profile.json"
LOG_FILE = "predictions.csv"
REPORT_FILE = "report.md"
SIGNAL_THRESHOLD = 0.5
MAX_DELAY = timedelta(minutes=45)   # scheduled CI runs can start late; the features still end at HH:00
DRIFT_WINDOW = timedelta(days=30)   # drift is checked on the last 30 days of predictions
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
TIME_COLUMNS = ["time", "predicted_at", "resolved_at"]


# ---------- the prediction log ----------

def log_schema(class_names: list[str]) -> dict:
    return {
        "symbol": pl.String,
        "time": pl.Datetime("ms", "UTC"),
        "predicted_at": pl.Datetime("ms", "UTC"),
        "model_version": pl.String,
        **{f"p_{c}": pl.Float64 for c in class_names},
        "signal": pl.String,
        "close": pl.Float64,
        **{name: pl.Float64 for name in FEATURE_COLUMNS},
        "future_return": pl.Float64,
        "trade_label": pl.Int8,
        "resolved_at": pl.Datetime("ms", "UTC"),
    }


def read_log(path: Path, class_names: list[str]) -> pl.DataFrame:
    schema = log_schema(class_names)
    if not path.exists():
        return pl.DataFrame(schema=schema)
    raw = pl.read_csv(path, schema_overrides={c: pl.String for c in TIME_COLUMNS})
    return raw.with_columns(
        pl.col(c).str.to_datetime(TIME_FORMAT, time_zone="UTC", time_unit="ms") for c in TIME_COLUMNS
    ).select([pl.col(name).cast(dtype) for name, dtype in schema.items()])


def write_log(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.sort("time", "symbol").with_columns(
        pl.col(c).dt.strftime(TIME_FORMAT) for c in TIME_COLUMNS
    ).write_csv(tmp)
    tmp.replace(path)


def append_new(existing: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
    """Add predictions for (symbol, hour) pairs not logged yet; a rerun never duplicates or overwrites."""
    fresh = new.join(existing.select("symbol", "time"), on=["symbol", "time"], how="anti")
    return pl.concat([existing, fresh.select(existing.columns)], how="vertical_relaxed")


# ---------- 1. predict ----------

def target_hour(now: datetime) -> datetime:
    return now.replace(minute=0, second=0, microsecond=0)


def shadow_features(candles: pl.DataFrame, now: datetime, max_delay: timedelta = MAX_DELAY) -> pl.DataFrame:
    """Feature rows for the candle at the top of the current hour, exactly like a training row."""
    target = target_hour(now)
    if now < target + timedelta(minutes=1):
        raise FeaturesUnavailable(f"the {target:%H:%M} candle has not closed yet")
    rows = latest_features(candles.filter(pl.col("time") <= target), now, max_age=max_delay)
    late = rows.filter(pl.col("time") != target)
    if late.height:
        raise FeaturesUnavailable(f"no clean row at {target} for {late['symbol'].to_list()}")
    return rows


def make_predictions(loaded: LoadedModel, rows: pl.DataFrame, now: datetime,
                     threshold: float = SIGNAL_THRESHOLD) -> pl.DataFrame:
    proba = loaded.predict_proba(rows.select(FEATURE_COLUMNS).to_numpy().astype(np.float64))
    p_up = proba[:, loaded.class_names.index("up")]
    return rows.with_columns(
        pl.col("time").dt.cast_time_unit("ms"),
        pl.lit(now).dt.cast_time_unit("ms").alias("predicted_at"),
        pl.lit(loaded.version).alias("model_version"),
        *[pl.Series(f"p_{c}", proba[:, i]) for i, c in enumerate(loaded.class_names)],
        pl.Series("signal", np.where(p_up > threshold, "long", "cash")),
        pl.lit(None, pl.Float64).alias("future_return"),
        pl.lit(None, pl.Int8).alias("trade_label"),
        pl.lit(None, pl.Datetime("ms", "UTC")).alias("resolved_at"),
    ).with_columns(pl.col(FEATURE_COLUMNS).cast(pl.Float64))


# ---------- 2. resolve ----------

def resolve(predictions: pl.DataFrame, candles: pl.DataFrame, now: datetime,
            horizon: timedelta = timedelta(minutes=60)) -> tuple[pl.DataFrame, int]:
    """Fill in what happened for predictions whose candle `horizon` later is now known.

    Same rule as the training labels (dataset.add_label): the real candle exactly
    60 minutes later must exist, otherwise the row stays unresolved.
    """
    future = candles.select(
        "symbol",
        (pl.col("time").dt.cast_time_unit("ms") - horizon).alias("time"),
        pl.col("close").alias("future_close"),
    )
    joined = predictions.join(future, on=["symbol", "time"], how="left")
    newly = pl.col("future_return").is_null() & pl.col("future_close").is_not_null()
    future_return = (pl.col("future_close") / pl.col("close")).log()
    resolved = joined.with_columns(
        pl.when(newly).then(future_return).otherwise(pl.col("future_return")).alias("future_return"),
        pl.when(newly).then(
            pl.when(future_return > ROUND_TRIP_COST).then(1)
            .when(future_return < -ROUND_TRIP_COST).then(-1)
            .otherwise(0)
        ).otherwise(pl.col("trade_label")).cast(pl.Int8).alias("trade_label"),
        pl.when(newly).then(pl.lit(now).dt.cast_time_unit("ms")).otherwise(pl.col("resolved_at"))
        .alias("resolved_at"),
    )
    count = joined.select(newly.sum()).item()
    return resolved.select(predictions.columns), int(count)


# ---------- 3. report ----------

def shadow_scores(resolved: pl.DataFrame, class_names: list[str]) -> dict | None:
    if resolved.is_empty():
        return None
    y = resolved["trade_label"].to_numpy().astype(np.int64)
    if class_names == ["down", "no_trade", "up"]:
        y = y + 1
    else:
        y = (y > 0).astype(np.int64)   # two-class model: up vs not up (by more than the fees)
    proba = resolved.select(f"p_{c}" for c in class_names).to_numpy()
    return score(y, proba)


def shadow_backtest(resolved: pl.DataFrame, threshold: float) -> dict | None:
    if resolved.height < 2:
        return None
    rows = resolved.with_columns(pl.lit("shadow").alias("window"), pl.lit("model").alias("model"))
    after = run_backtest(rows, thresholds=[threshold]).row(0, named=True)
    before = run_backtest(rows, thresholds=[threshold], fee_rate=0.0).row(0, named=True)
    return {**after, "return_before_fees": before["total_return"]}


def markdown_table(df: pl.DataFrame) -> str:
    def cell(value):
        if value is None:
            return "-"
        if isinstance(value, float):
            return "-" if math.isnan(value) else f"{value:.4f}"
        return str(value)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.iter_rows()]
    return "\n".join(lines)


def build_report(predictions: pl.DataFrame, loaded: LoadedModel, profile: dict, now: datetime,
                 threshold: float = SIGNAL_THRESHOLD) -> str:
    current = predictions.filter(pl.col("model_version") == loaded.version)
    resolved = current.filter(pl.col("future_return").is_not_null())
    recent = current.filter(pl.col("time") > now - DRIFT_WINDOW)
    scores = shadow_scores(resolved, loaded.class_names)
    backtest = shadow_backtest(resolved, threshold)
    final_test = (loaded.metadata.get("final_test") or {}).get("model", {})

    lines = [
        "# Shadow mode report",
        "",
        f"Updated {now:%Y-%m-%d %H:%M} UTC. Model `{loaded.name}` version `{loaded.version}`.",
        "",
        f"- Predictions: {current.height} ({resolved.height} resolved, "
        f"{current.height - resolved.height} waiting or unresolvable)",
    ]
    if current.height:
        lines.append(f"- First and last hour: {current['time'].min():%Y-%m-%d %H:%M} to "
                     f"{current['time'].max():%Y-%m-%d %H:%M}")
    lines += ["", "## Prediction quality (resolved hours)", ""]
    if scores:
        table = pl.DataFrame([
            {"where": "shadow (live)", **scores},
            {"where": "final test", **{k: final_test.get(k) for k in scores}},
        ])
        lines.append(markdown_table(table))
    else:
        lines.append("No resolved predictions yet.")
    lines += ["", f"## Long-only backtest after fees (threshold {threshold:.2f})", ""]
    if backtest:
        lines.append(markdown_table(pl.DataFrame([{
            "return_before_fees": backtest["return_before_fees"],
            "return_after_fees": backtest["total_return"],
            "buy_and_hold": backtest["hold_return"],
            "trades": backtest["trades"],
            "time_in_market": backtest["time_in_market"],
        }])))
    else:
        lines.append("Not enough resolved hours yet.")
    lines += [
        "",
        f"## Drift: last {DRIFT_WINDOW.days} days vs the training window "
        f"({profile['first_time'][:10]} to {profile['last_time'][:10]})",
        "",
        "PSI < 0.10 ok, 0.10 to 0.25 watch, > 0.25 drift.",
        "",
        markdown_table(drift.drift_report(profile, recent)),
        "",
    ]
    return "\n".join(lines)


# ---------- the hourly run ----------

def run(data_dir: Path, client: httpx.Client | None = None, now: datetime | None = None,
        threshold: float = SIGNAL_THRESHOLD) -> dict:
    now = now or datetime.now(timezone.utc)
    loaded = load_from_dir(latest_version_dir(data_dir / MODEL_SUBDIR))
    profile = drift.load_profile(data_dir / PROFILE_FILE)
    predictions = read_log(data_dir / LOG_FILE, loaded.class_names)

    if client is None:
        with httpx.Client(timeout=15, transport=httpx.HTTPTransport(retries=2)) as own_client:
            candles = fetch_recent_candles(own_client, now)
    else:
        candles = fetch_recent_candles(client, now)

    outcome = {"model_version": loaded.version, "predicted": 0}
    try:
        new = make_predictions(loaded, shadow_features(candles, now), now, threshold)
        before = predictions.height
        predictions = append_new(predictions, new)
        outcome["predicted"] = predictions.height - before
    except FeaturesUnavailable as exc:
        outcome["skipped"] = str(exc)
        log.warning("no prediction this hour: %s", exc)

    predictions, outcome["resolved"] = resolve(predictions, candles, now)
    write_log(predictions, data_dir / LOG_FILE)
    (data_dir / REPORT_FILE).write_text(build_report(predictions, loaded, profile, now, threshold), encoding="utf-8")
    log.info("shadow run: %s", outcome)
    return outcome


# ---------- one-time set-up ----------

class DemoModelRefused(ValueError):
    """The demo model learned nothing about real markets; watching it would mean nothing."""


def init(model_dir: Path, out_dir: Path, features_dir: Path = FEATURES_DIR,
         reference_days: int = drift.REFERENCE_DAYS) -> Path:
    """Fill a shadow folder: the model, the reference profile and an empty log."""
    loaded = load_from_dir(model_dir)
    if loaded.metadata.get("demo"):
        raise DemoModelRefused("this is the demo model from src.api.demo_model; train a real one first")
    target = out_dir / MODEL_SUBDIR / loaded.version
    target.mkdir(parents=True, exist_ok=True)
    for name in (MODEL_FILE, METADATA_FILE):
        shutil.copy2(Path(model_dir) / name, target / name)

    reference = drift.recent_reference(load_development_data(features_dir), reference_days)
    drift.save_profile(drift.build_profile(reference), out_dir / PROFILE_FILE)
    if not (out_dir / LOG_FILE).exists():
        write_log(pl.DataFrame(schema=log_schema(loaded.class_names)), out_dir / LOG_FILE)
    log.info("shadow folder ready at %s (model %s, reference %d rows)", out_dir, loaded.version, reference.height)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shadow mode: hourly live predictions, checked an hour later.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("init", help="set up a shadow folder (once)")
    setup.add_argument("--model-dir", type=Path, required=True, help="a version folder under data/models")
    setup.add_argument("--out", type=Path, required=True)
    setup.add_argument("--reference-days", type=int, default=drift.REFERENCE_DAYS)
    hourly = commands.add_parser("run", help="predict, resolve and report (once an hour)")
    hourly.add_argument("--dir", type=Path, required=True)
    hourly.add_argument("--threshold", type=float, default=SIGNAL_THRESHOLD)
    args = parser.parse_args(argv)

    if args.command == "init":
        init(args.model_dir, args.out, reference_days=args.reference_days)
    else:
        run(args.dir, threshold=args.threshold)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    raise SystemExit(main())
