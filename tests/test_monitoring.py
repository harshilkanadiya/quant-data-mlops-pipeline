"""
Tests for monitoring: the drift checks (src/monitoring/drift.py) and shadow mode
(src/monitoring/shadow.py). Binance is replaced by the fake server from
tests/test_live.py, and the model by the small one from tests/test_api.py.
"""

import math
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import polars as pl
import pytest

from src.api import demo_model
from src.features.features import FEATURE_COLUMNS
from src.features.live import FeaturesUnavailable, floor_to_minute
from src.models import train
from src.monitoring import drift, shadow
from tests.test_api import dev, saved_model  # noqa: F401  (shared fixtures)
from tests.test_live import HISTORY_START, SYMBOLS, FakeBinance, make_klines
from tests.test_models import make_rows

UTC = timezone.utc
FIRST_RUN = datetime(2026, 12, 20, 12, 3, 10, tzinfo=UTC)    # 3 minutes after the hour, like the CI schedule
NEXT_RUN = FIRST_RUN + timedelta(hours=1)


def binance_at(now: datetime, skip: dict | None = None) -> FakeBinance:
    """Candles from HISTORY_START up to the one forming at `now`; the same prices whatever `now` is."""
    skip = skip or {}
    return FakeBinance({s: make_klines(s, HISTORY_START, floor_to_minute(now), skip.get(s, set())) for s in SYMBOLS})


def close_at(binance: FakeBinance, symbol: str, moment: datetime) -> float:
    ms = int(moment.timestamp() * 1000)
    return float(next(row[4] for row in binance.klines[symbol] if row[0] == ms))


@pytest.fixture
def shadow_dir(saved_model, dev, tmp_path):
    """A shadow folder as `init` makes it, with a profile from the made-up data."""
    out = tmp_path / "shadow"
    (out / shadow.MODEL_SUBDIR).mkdir(parents=True)
    import shutil
    shutil.copytree(saved_model, out / shadow.MODEL_SUBDIR / saved_model.name)
    drift.save_profile(drift.build_profile(dev), out / shadow.PROFILE_FILE)
    return out


def run_at(folder, now, binance=None):
    binance = binance or binance_at(now)
    with binance.client() as client:
        return shadow.run(folder, client=client, now=now)


# ---------- drift: PSI and KS ----------

def test_psi_is_zero_for_the_same_distribution_and_matches_a_hand_value():
    assert drift.psi([0.25, 0.25, 0.5], [0.25, 0.25, 0.5]) == pytest.approx(0.0)
    expected = 0.4 * math.log(0.9 / 0.5) + (-0.4) * math.log(0.1 / 0.5)
    assert drift.psi([0.5, 0.5], [0.9, 0.1]) == pytest.approx(expected)


def test_psi_stays_finite_when_a_bin_is_empty():
    assert math.isfinite(drift.psi([0.5, 0.5], [1.0, 0.0]))


def test_hour_and_weekday_get_one_bin_per_value():
    assert len(drift.inner_edges("hour", np.arange(24))) == 23
    assert len(drift.inner_edges("weekday", np.arange(1, 8))) == 6
    assert len(drift.inner_edges("return_5m", np.random.default_rng(0).normal(size=1000))) == 9


def frame(values: dict, n: int) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    columns = {name: rng.normal(size=n) for name in FEATURE_COLUMNS}
    columns["hour"] = rng.integers(0, 24, n)
    columns["weekday"] = rng.integers(1, 8, n)
    columns.update(values)
    return pl.DataFrame({"time": [datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)],
                         **columns})


def test_the_same_distribution_is_ok_and_a_shifted_feature_is_drift():
    profile = drift.build_profile(frame({}, 5000))
    rng = np.random.default_rng(7)
    same = frame({name: rng.normal(size=1000) for name in FEATURE_COLUMNS if name not in ("hour", "weekday")}, 1000)
    report = drift.drift_report(profile, same)
    assert set(report["status"]) == {"ok"}

    shifted = same.with_columns((pl.col("volatility_60m") + 1.0).alias("volatility_60m"))
    report = drift.drift_report(profile, shifted)
    row = report.filter(pl.col("feature") == "volatility_60m").row(0, named=True)
    assert row["status"] == "drift" and row["psi"] > drift.PSI_DRIFT and row["ks_pvalue"] < 0.001
    assert report.filter(pl.col("status") == "drift").height == 1


def test_too_few_rows_are_reported_not_judged():
    profile = drift.build_profile(frame({}, 500))
    report = drift.drift_report(profile, frame({}, 10))
    assert set(report["status"]) == {"too_few_rows"}
    assert report["psi"].null_count() == len(FEATURE_COLUMNS)


def test_the_reference_is_the_last_twelve_months_and_survives_a_round_trip(tmp_path):
    rows = frame({}, 24 * 500)
    reference = drift.recent_reference(rows, days=365)
    assert reference["time"].max() == rows["time"].max()
    assert reference["time"].min() > rows["time"].max() - timedelta(days=365)

    drift.save_profile(drift.build_profile(reference), tmp_path / "profile.json")
    loaded = drift.load_profile(tmp_path / "profile.json")
    assert loaded["rows"] == reference.height
    assert set(loaded["features"]) == set(FEATURE_COLUMNS)
    assert len(loaded["features"]["return_5m"]["sample"]) == drift.SAMPLE_SIZE


# ---------- shadow mode: predict ----------

def test_shadow_predicts_for_the_candle_at_the_top_of_the_hour():
    with binance_at(FIRST_RUN).client() as client:
        candles = shadow.fetch_recent_candles(client, FIRST_RUN)
    rows = shadow.shadow_features(candles, FIRST_RUN)
    assert rows["symbol"].to_list() == SYMBOLS
    assert set(rows["time"]) == {datetime(2026, 12, 20, 12, 0, tzinfo=UTC)}


def test_shadow_waits_until_the_hourly_candle_has_closed():
    early = FIRST_RUN.replace(minute=0, second=30)
    with binance_at(early).client() as client:
        candles = shadow.fetch_recent_candles(client, early)
    with pytest.raises(FeaturesUnavailable, match="not closed"):
        shadow.shadow_features(candles, early)


def test_a_run_that_starts_too_late_is_skipped():
    late = FIRST_RUN.replace(minute=50)
    with binance_at(late).client() as client:
        candles = shadow.fetch_recent_candles(client, late)
    with pytest.raises(FeaturesUnavailable):
        shadow.shadow_features(candles, late)


def test_a_missing_top_of_hour_candle_is_not_replaced_by_an_earlier_one():
    missing = {"BTCUSDT": {datetime(2026, 12, 20, 12, 0, tzinfo=UTC)}}
    with binance_at(FIRST_RUN, missing).client() as client:
        candles = shadow.fetch_recent_candles(client, FIRST_RUN)
    with pytest.raises(FeaturesUnavailable, match="BTCUSDT"):
        shadow.shadow_features(candles, FIRST_RUN)


# ---------- shadow mode: the hourly run ----------

def test_first_run_logs_one_prediction_per_coin_and_writes_a_report(shadow_dir, saved_model):
    outcome = run_at(shadow_dir, FIRST_RUN)
    assert outcome == {"model_version": saved_model.name, "predicted": 2, "resolved": 0}

    log = shadow.read_log(shadow_dir / shadow.LOG_FILE, ["down", "no_trade", "up"])
    assert log.height == 2
    assert log["future_return"].null_count() == 2
    assert np.allclose(log.select("p_down", "p_no_trade", "p_up").to_numpy().sum(axis=1), 1.0)
    assert set(log["signal"]) <= {"long", "cash"}
    report = (shadow_dir / shadow.REPORT_FILE).read_text()
    assert "No resolved predictions yet" in report and "## Drift" in report


def test_a_rerun_in_the_same_hour_adds_nothing(shadow_dir):
    run_at(shadow_dir, FIRST_RUN)
    again = run_at(shadow_dir, FIRST_RUN + timedelta(minutes=5))
    assert again["predicted"] == 0
    assert shadow.read_log(shadow_dir / shadow.LOG_FILE, ["down", "no_trade", "up"]).height == 2


def test_the_next_run_resolves_the_previous_hour_with_the_true_outcome(shadow_dir):
    run_at(shadow_dir, FIRST_RUN)
    binance = binance_at(NEXT_RUN)
    outcome = run_at(shadow_dir, NEXT_RUN, binance)
    assert outcome["predicted"] == 2 and outcome["resolved"] == 2

    log = shadow.read_log(shadow_dir / shadow.LOG_FILE, ["down", "no_trade", "up"])
    noon = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    for symbol in SYMBOLS:
        row = log.filter((pl.col("symbol") == symbol) & (pl.col("time") == noon)).row(0, named=True)
        expected = math.log(close_at(binance, symbol, noon + timedelta(hours=1)) / close_at(binance, symbol, noon))
        assert row["future_return"] == pytest.approx(expected)
        assert row["trade_label"] == (1 if expected > 0.002 else -1 if expected < -0.002 else 0)
        assert row["resolved_at"] is not None
    assert log.filter(pl.col("time") == noon + timedelta(hours=1))["future_return"].null_count() == 2
    assert "| shadow (live) |" in (shadow_dir / shadow.REPORT_FILE).read_text()


def test_a_prediction_stays_unresolved_if_the_candle_an_hour_later_is_missing(shadow_dir):
    run_at(shadow_dir, FIRST_RUN)
    gap = {"ETHUSDT": {datetime(2026, 12, 20, 13, 0, tzinfo=UTC)}}
    outcome = run_at(shadow_dir, NEXT_RUN, binance_at(NEXT_RUN, gap))
    assert outcome["resolved"] == 1                       # BTC only
    assert outcome["predicted"] == 0                      # and no new hour: ETH's 13:00 candle is missing
    assert "skipped" in outcome


def test_binance_errors_fail_the_run_so_ci_reports_it(shadow_dir):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(451)))
    with client, pytest.raises(httpx.HTTPStatusError):
        shadow.run(shadow_dir, client=client, now=FIRST_RUN)
    assert not (shadow_dir / shadow.LOG_FILE).exists()


def test_the_log_survives_a_csv_round_trip(shadow_dir):
    run_at(shadow_dir, FIRST_RUN)
    path = shadow_dir / shadow.LOG_FILE
    first = shadow.read_log(path, ["down", "no_trade", "up"])
    shadow.write_log(first, path)
    second = shadow.read_log(path, ["down", "no_trade", "up"])
    assert second.equals(first)
    assert second.schema == shadow.log_schema(["down", "no_trade", "up"])


def test_the_report_backtest_runs_once_hours_are_resolved(saved_model, shadow_dir):
    run_at(shadow_dir, FIRST_RUN)
    run_at(shadow_dir, NEXT_RUN)
    run_at(shadow_dir, NEXT_RUN + timedelta(hours=1))
    report = (shadow_dir / shadow.REPORT_FILE).read_text()
    assert "return_after_fees" in report and "buy_and_hold" in report


# ---------- set-up ----------

def write_features(folder, dev):
    folder.mkdir(parents=True, exist_ok=True)
    half = dev.height // 2
    dev.head(half).write_parquet(folder / "train.parquet")
    dev.tail(dev.height - half).write_parquet(folder / "val.parquet")


def test_init_prepares_a_folder_that_the_hourly_run_can_use(saved_model, dev, tmp_path):
    write_features(tmp_path / "features", dev)
    out = tmp_path / "shadow"
    target = shadow.init(saved_model, out, tmp_path / "features", reference_days=30)

    assert (target / train.MODEL_FILE).exists() and (target / train.METADATA_FILE).exists()
    profile = drift.load_profile(out / shadow.PROFILE_FILE)
    assert profile["last_time"] == str(dev["time"].max())
    assert profile["rows"] < dev.height                          # only the last 30 days
    assert shadow.read_log(out / shadow.LOG_FILE, ["down", "no_trade", "up"]).is_empty()
    assert run_at(out, FIRST_RUN)["predicted"] == 2


def test_init_refuses_the_demo_model(dev, tmp_path):
    demo_dir = demo_model.make_demo_model(tmp_path / "models")
    write_features(tmp_path / "features", make_rows(datetime(2024, 1, 1, tzinfo=UTC), 24 * 10))
    with pytest.raises(shadow.DemoModelRefused):
        shadow.init(demo_dir, tmp_path / "shadow", tmp_path / "features")
