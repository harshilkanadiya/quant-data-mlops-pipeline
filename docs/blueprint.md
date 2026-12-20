# market-pipeline-mlops: project blueprint v3

_Living document, last updated 20 Dec 2026. Replaces the v2 PDF (`market-pipeline-mlops_Blueprint_v2.pdf`, kept for reference). Update this file as decisions change._

## Summary

A single repository that turns Binance market data into a clean, tested dataset, compares direction models
under walk-forward validation, checks whether their signals make money after trading fees, and serves the
chosen model behind a versioned API with drift monitoring. The project shows data engineering, data science,
MLOps and quant skills in one system.

## What changed from v2

| Topic | v2 plan | v3 decision | Why |
|---|---|---|---|
| Data source | Live order-book feed collected from week 1 | **Historical Binance 1-minute candles** (2017 to now) for training; live collector parked | Years of history are available right away; live data would take months to build up |
| Live collector | Running continuously | **Built and tested, not running.** Used later for shadow-mode predictions | Not needed to train; keeps scope small |
| Paper trading | Implied | **Dropped.** Optional shadow mode during monitoring instead | A few weeks of live trades proves little; the backtest on held-out data is stronger evidence |
| Storage naming | bronze / silver / gold | `data/raw` (bronze), `data/features` (gold) | Plain names are easier to follow |
| Features | Microstructure (spread, depth imbalance, microprice) | **Candle-based** (returns, volatility, volume, range, time) | Binance has no downloadable order-book history |
| Target | Volatility first, direction second | **Fee-aware direction** (`trade_label`); volatility kept as a possible later target | The strategy needs a buy / don't-buy decision |
| Strategy | Long and short, fractional Kelly for binary contracts | **Long-only Binance spot**, no margin or futures, 0.2% round-trip fees | Simple and realistic |
| Backtest | Replay recorded order book | Replay hourly candles with fees and a buy-and-hold benchmark | No order-book history |
| Validation | Chronological split with purge and embargo | **Walk-forward** (expanding and rolling) with a purge; final test period held out | Matches how the model would be retrained live |

## Progress

| Stage | Status | Notes |
|---|---|---|
| Ingestion: schemas, collector, backfill | Done | Collector parked until shadow mode |
| Data download | Done | Complete and checksum-verified |
| Features, labels, dataset | Done | Outage-safe, fee-aware labels |
| Models: data, splits, baselines | Done | `data.py`, `splits.py`, `baseline.py` |
| Models: LogReg, LightGBM, XGBoost, evaluation | Done | `models.py`, `evaluate.py`; 25 tests in `tests/test_models.py` |
| Backtest (long-only, fees) | Done | `src/backtest/backtest.py`; tests in `tests/test_backtest.py` |
| Final model and test scoring | Built | `src/models/train.py`; not yet run on the real data |
| MLflow tracking and registry | Built | `src/models/tracking.py`; 18 tests in `tests/test_train.py` |
| Live features for serving | Built | `src/features/live.py`; 12 tests in `tests/test_live.py`; not yet run against Binance |
| FastAPI | Built | `src/api/`; 19 tests in `tests/test_api.py` |
| Docker | Built | `Dockerfile`, `requirements-serve.txt`, smoke test `src/api/smoke_test.py`; 6 tests in `tests/test_serving.py` |
| CI (GitHub Actions) | Built | `.github/workflows/ci.yml`: tests, then Docker build + demo model + smoke test; not yet run on GitHub |
| Cloud deploy | Skipped for now | The image is deploy-ready (`$PORT`, health check); may be added later on a free tier |
| Drift monitoring and shadow mode | Built | `src/monitoring/`, `.github/workflows/shadow.yml`; 19 tests in `tests/test_monitoring.py`; needs the real model and a first run |
| Orchestration (Airflow) and dbt | Dropped | A few batch commands; GitHub Actions already schedules the hourly job |
| README, docs, results | Done | `README.md`: overview, results, architecture, how to run every stage |

Overall: all stages built. Left: run the final steps on the real data, and the first CI and shadow runs on GitHub.

## 1. Data (done)

- **Source:** `data.binance.vision`, daily 1-minute kline files, SHA-256 checksum verified.
- **Coins:** BTCUSDT, ETHUSDT.
- **Range:** 2017-08-17 to 2026-12-14, 3,407 days and 4,897,208 candles per coin.
- **Validation:** price range checks; failures go to `data/dead_letter/` with a reason code. **0 rows rejected.**
- **Outages:** 35 real Binance outages (8,632 missing minutes), identical for both coins, mostly 2017 to 2021.
  None were filled into the training data.
- **Storage:** `data/raw/kline/date=YYYY-MM-DD/history_<SYMBOL>.parquet`. Reruns skip existing days, so they
  never create duplicates.
- **Run:** `python -m src.ingest.backfill`

## 2. Features and labels (done)

**Features (12, past data only):**

- returns over 5, 15, 60 and 240 min
- volatility over 15, 60 and 240 min
- volume ratio and trades ratio (last hour vs last 24 h)
- range position
- hour and weekday

**Outage handling:**

- Missing minutes are filled only to keep minute-based windows aligned, and are marked `is_filled`.
- Any row whose 24-hour look-back touches a filled minute is dropped.
- A label is only kept if the row exactly 60 minutes ahead exists.

**Labels (60-minute horizon):**

| Column | Values | Meaning |
|---|---|---|
| `future_return` | number | log return over the next 60 min |
| `label` | 1 / 0 | price went up / did not |
| `trade_label` | 1 / 0 / -1 | up by more than 0.2% fees / within fees / down by more than fees |

**Sampling:** one row per hour, so neighbouring labels don't overlap.

**Dataset** (`data/features/`, built with `python -m src.features.dataset`):

| File | Period | Rows | Long / no trade / short |
|---|---|---|---|
| train.parquet | 2017-08 to 2026-04 | 150,608 | 32% / 37% / 31% |
| val.parquet | 2026-05 to 2026-08 | 5,902 | 24% / 51% / 25% |
| test.parquet | 2026-09 to 2026-12 | 5,038 | 25% / 47% / 27% |

The markets have calmed: no-trade hours rose from 37% in training to about 50% recently.

**Guarantees, each covered by a test:**

- features never look ahead
- labels are never used as features
- no feature or label is built from outage minutes
- no NaN or infinite values

## 3. Modelling (done)

**Target:** `trade_label`, encoded as 0 = down, 1 = no_trade, 2 = up.

**Data use:**

- **Development data:** train + val (2017-08 to 2026-08), used for all model comparison.
- **Final test:** `test.parquet` (2026-09 to 2026-12). Scored **once**, at the very end, with the chosen model.

**Validation, walk-forward** (`src/models/splits.py`):

- Six-month test blocks from 2022-01 onwards: 10 folds, back to back, never overlapping.
- **Expanding window:** train on all history before each block.
- **Rolling window:** train on only the last 3 years before each block.
- **Purge:** training ends 60 min (the label horizon) before each test block.
- **No embargo:** walk-forward never trains on data after the test block.
- A fresh model is trained in every fold.

**Models compared:**

| Role | Model | Why |
|---|---|---|
| Baseline | Prior (training class shares) | "Knows nothing" benchmark |
| Baseline | Last hour (what followed the last hour's move) | Momentum / reversal benchmark |
| Model 1 | Logistic regression | Standard linear model, easy to explain |
| Model 2 | LightGBM | Industry workhorse; the top 3 in G-Research's crypto competition all used it |
| Model 3 | XGBoost | Second boosting library, as a robustness check |
| Skipped | Neural networks | Too little data for 2 coins; overfit noisy markets |

**Settings:**

- Tree models: shallow trees (depth about 4), row and feature subsampling, early stopping.
- Logistic regression: features scaled inside each fold.

**Metrics:**

- log loss, Brier score and accuracy for every fold
- profit after fees in the backtest
- the number of configurations tried is kept small and recorded

**First baseline numbers** (fold 1, test on 2022-H1):

| Baseline | Log loss | Accuracy |
|---|---|---|
| Prior | 1.0962 | 34.6% |
| Last hour | 1.0889 | 39.1% |

The last-hour baseline shows short-term mean reversion: after a down hour, up is the most likely next class.

**Files** (`src/models/`):

| File | Contents | Status |
|---|---|---|
| `data.py` | loading, X / y | Done |
| `splits.py` | walk-forward folds | Done |
| `baseline.py` | the two baselines | Done |
| `models.py` | LogReg, LightGBM, XGBoost, early stopping | Done |
| `evaluate.py` | run every model on every fold | Done |

**Targets:** the models work with either target. `TARGET_CLASSES` in `data.py` maps `trade_label` to 3 classes
(down / no_trade / up) and `label` to 2 (not_up / up); switching `TARGET` is a one-word change.

**Early-stopping purge:** `PURGE_ROWS` = number of coins x label horizon in hours (2 today), so a longer horizon or an
extra coin cannot silently leak.

**Run:** `python -m src.models.evaluate` (about 7 minutes). It writes `data/results/walk_forward_scores.csv` (100 rows)
and `data/results/walk_forward_predictions.parquet` (817,360 out-of-sample probabilities for the backtest).

**Walk-forward results** (10 folds, 2022-01 to 2026-08, mean log loss; lower is better):

| Model | Expanding | Rolling 3y | Accuracy | Folds beating `last_hour` |
|---|---|---|---|---|
| LightGBM | 0.9998 | 0.9998 | 49% | 10 / 10 |
| XGBoost | 0.9998 | 0.9998 | 49% | 10 / 10 |
| LogReg | 1.0285 | 1.0218 | 49% | 10 / 10 |
| last_hour (baseline) | 1.0755 | 1.0700 | 43% | - |
| prior (baseline) | 1.0950 | 1.0867 | 39% | - |

**What the results show:**

- Every model beats both baselines in every fold.
- Tree models beat logistic regression.
- LightGBM and XGBoost are tied.
- The training window barely matters for the trees; logistic regression gains slightly from the rolling window.
- **Where the edge comes from:** the models predict *whether* the price will move more than the fees well (AUC 0.71), but
  *direction* only weakly (AUC 0.55). A long-only strategy profits from direction, so better log loss does not by
  itself mean profit after fees. The backtest has to show that.

**Configurations tried:** 5 models x 2 windows = 10. All settings were fixed in advance; no tuning on fold scores.

## 4. Backtest (done)

**Rule** (`src/backtest/backtest.py`, long-only spot):

- Each hour, hold the coin for the next hour if P(up) > threshold; otherwise hold cash.
- Thresholds tested: 0.40, 0.45, 0.50, 0.55.
- **Fees:** 0.1% on every buy and every sell, charged only when the position changes. Holding several hours in a
  row pays one round trip.
- **Portfolio:** half the money on BTC, half on ETH, rebalanced every hour.
- **Benchmark:** buy-and-hold both coins over exactly the same hours.
- **Input:** the out-of-sample predictions from `evaluate.py`, so there is no retraining and no look-ahead.
- **Run:** `python -m src.backtest.backtest` (about 5 seconds). It writes `data/results/backtest_summary.csv`
  (40 strategies: 2 windows x 5 models x 4 thresholds).

**Results** (2022-01 to 2026-08, expanding window):

| Model | Threshold | Before fees | After fees | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|---|---|
| LightGBM | 0.40 | +145% | -99% | -3.3 | -99% | 6,043 |
| LightGBM | 0.50 | +62% | -54% | -1.0 | -56% | 1,250 |
| LightGBM | 0.55 | +28% | -7% | -0.1 | -17% | 311 |
| LogReg | 0.55 | +33% | +10% | 0.25 | -11% | 188 |
| **Buy-and-hold** | - | +17% | +17% | 0.34 | **-70%** | - |

**What the results show:**

- **The signal is real:** every model makes money before fees (+22% to +145%).
- **At a 1-hour horizon it is not tradable:**
  - 20 of 24 model strategies lose money after the 0.2% round-trip fee.
  - The more a strategy trades, the worse it does.
  - The 4 slightly positive strategies are all at the strictest threshold, chosen from 24 tries (likely luck),
    and none beats buy-and-hold.
- This matches published research on hourly crypto: signals profitable before costs fail after costs.

**Parked improvements** (after the full architecture is built):

- a 4-hour horizon (bigger moves per fee paid)
- holding longer / trading less
- cross-asset and taker-buy-volume features

**Configurations tried in total:** 10 (models x windows) x 4 thresholds = 40.

## 5. Final model and MLflow (built, not yet run on the real data)

**Model:** LightGBM. It tied XGBoost on walk-forward log loss and is the simpler and faster of the two.

**Training** (`src/models/train.py`):

- Trains once on all development data (train + val).
- Saves `data/models/<version>/model.joblib` and `metadata.json`. The metadata holds the version, features,
  class names, training dates, tree count, settings and the walk-forward scores.
- `--score-test` scores the final test period **once**:
  - log loss, Brier, accuracy and move / direction AUC, for the model and both baselines
  - the long-only backtest after and before fees at every threshold, against buy-and-hold
  - test predictions saved to `data/models/final_test_predictions.parquet`
- A marker file (`data/models/final_test_scored.json`) refuses a second scoring. The check runs before training.
  `--force-test` overrides it, and the test is no longer clean after that.

**MLflow** (`src/models/tracking.py`, local SQLite store `mlflow.db`):

- `log-comparison`: one run per model and window, with every fold's scores.
- The final run logs parameters, walk-forward and test metrics, the metadata file and the model.
- The model is registered as `trade-signal` and labelled `staging`.
- `promote` gives it the `production` alias only if the CI smoke test passed **and** it beat both baselines on
  the final test. The API will serve the `production` model.

**Run:**

```
python -m src.models.tracking log-comparison
python -m src.models.train --score-test
python -m src.models.tracking promote <version> --smoke-test-passed
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # then open http://localhost:5001
```

## 6. Live features (built, not yet run against Binance)

`src/features/live.py` builds the newest feature row for each coin, for the API.

- **Source:** Binance REST `GET /api/v3/klines` on `data-api.binance.vision` (public, market data only).
  The last 1,500 one-minute candles per coin, fetched in pages of 1,000.
- **Same code as training:** the REST candles have the same 12 columns as the daily history files, so they go through
  `format_klines` and `split_valid` (backfill), `to_candles` (shared with `load_candles`) and `build_features`.
  A test checks that a live row equals the training row for the same minute.
- **Refuses bad inputs** (raises `FeaturesUnavailable`, so the API answers "no prediction"):
  - an outage or a candle that fails the range check anywhere in the 24-hour look-back
  - too little history, or a coin with no candles
  - a newest candle more than 5 minutes old
- The candle that is still forming is dropped, as in training.
- **Run:** `python -m src.features.live`

**Note:** training rows are sampled on the hour (minute 0), but live rows exist every minute. The API should
predict on the hour, or accept that off-hour rows were never seen in training.

## 7. Prediction API (built)

`src/api/app.py` (FastAPI). Start it with `uvicorn src.api.app:app --port 8000`.

| Endpoint | What it does |
|---|---|
| `GET /health` | Model name, version, registry version, where it was loaded from, training end date, whether it beat the baselines on the final test, newest live feature time |
| `POST /predict` | Probabilities for feature rows sent in the request (up to 1,000). Needs no network, so CI can smoke-test it |
| `GET /predict/latest` | Fetches the newest Binance candles (`src/features/live.py`) and predicts for BTC and ETH |
| `GET /docs` | Interactive documentation |

- Every prediction carries the model name and version.
- `signal` is `long` if P(up) > `SIGNAL_THRESHOLD` (default 0.50), else `cash`. It is for research and shadow mode:
  the backtest found no threshold that beats buy-and-hold after fees.
- Live rows carry `on_the_hour`, because the model was trained only on rows at minute 0.
- **Errors:** bad or non-finite feature values give 422 (naming the field), unclean or stale live features 503,
  Binance unreachable 502.
- **Which model** (`src/api/loader.py`, environment variables):
  - `MODEL_SOURCE=dir` (default): `MODEL_DIR`, or the newest folder under `data/models`
  - `MODEL_SOURCE=registry`: `MODEL_ALIAS` (default `production`) from `MLFLOW_TRACKING_URI`
- A model trained on different features or classes is refused at start-up, so a stale model is never served.

## 8. Docker (built)

```
docker build -t market-pipeline-api .
docker run -p 8000:8000 -v "$(pwd)/data/models:/app/data/models:ro" market-pipeline-api
python -m src.api.smoke_test --url http://localhost:8000 --retries 15
```

- **Image:** `python:3.13-slim` plus `libgomp1` (needed by LightGBM), about 820 MB. Runs as a non-root user,
  has a Docker `HEALTHCHECK` on `/health`, and listens on `$PORT` (default 8000) for cloud platforms.
- **Packages:** `requirements-serve.txt`, pinned. A saved model must be loaded with the scikit-learn and LightGBM
  versions it was trained with, so train with these versions too. pytest, MLflow and XGBoost are left out
  (XGBoost is now imported only when an XGBoost model is built).
- **Model:** not baked in. Mount `data/models` and the newest version is served, or set `MODEL_DIR`. With no model,
  the container stops at start-up with a clear message.
- **Smoke test** (`src/api/smoke_test.py`): `/health` is ok, `/predict` returns valid probabilities with the same
  model version, and a bad row gets 422. Exit code 0 or 1, for CI and for
  `python -m src.models.tracking promote <version> --smoke-test-passed`.

## 9. CI (built, not yet run on GitHub)

`.github/workflows/ci.yml`, on every push and pull request:

1. **Tests:** Python 3.13, `pip install -r requirements.txt`, the whole pytest suite.
2. **Docker** (after the tests pass):
   - build the image
   - make a demo model (`python -m src.api.demo_model`) with the image's pinned `requirements-serve.txt`
   - run the container with the demo model mounted
   - `python -m src.api.smoke_test` and wait for Docker's health check to report `healthy`
   - print the container logs

The demo model is trained on made-up data, because CI has no Binance data. Its metadata and `/health` say
`"demo": true`, and it cannot be promoted, because it was never scored on the final test.

A green run is what `promote <version> --smoke-test-passed` stands for.

## 10. Cloud deploy (skipped for now)

Skipped on 20 Dec 2026 to keep the scope small. The image already reads `$PORT` and has a health check, so it can
be deployed later on a free tier (for example Cloud Run or Render) without code changes. Shadow mode can run as a
scheduled GitHub Actions job in place of an always-on service.

## 11. Monitoring and shadow mode (built, not yet run against Binance)

**Drift checks** (`src/monitoring/drift.py`):

- PSI and KS for each feature: recent rows vs a reference profile built from the **last 12 months** of development
  data. The whole history would always look like drift, because markets have calmed since 2017 to 2021.
- PSI < 0.10 ok, 0.10 to 0.25 watch, > 0.25 drift. Fewer than 50 recent rows gives `too_few_rows`.
- The profile is a small JSON file (decile edges, bin shares and a 5,000-value sample per feature).

**Shadow mode** (`src/monitoring/shadow.py`), once an hour, nothing traded:

1. **Predict** for the candle at HH:00 (like every training row), from live Binance data, and append to
   `predictions.csv`. A rerun in the same hour adds nothing. An outage, a missing HH:00 candle or a run more
   than 45 minutes late skips the hour.
2. **Resolve** earlier predictions once the real candle 60 minutes later exists (the training label rule).
3. **Report** to `report.md`: log loss, Brier and accuracy on resolved hours next to the final-test scores, the
   long-only backtest after fees vs buy-and-hold, and the drift table for the last 30 days.

**Where it runs:** `.github/workflows/shadow.yml`, every hour at minute 3. The model, profile, log and report live
on a separate `shadow-log` branch, and each run commits to it. If Binance refuses GitHub's servers, the run fails
(GitHub emails you); the same command then runs on a laptop.

**One-time set-up** (after training the real model, from the repository folder):

```
git worktree add --orphan -b shadow-log ../shadow-data
python -m src.monitoring.shadow init --model-dir data/models/<version> --out ../shadow-data
cd ../shadow-data && git add -A && git commit -m "Start shadow mode" && git push -u origin shadow-log
```

Then enable the "Shadow mode" workflow in the GitHub Actions tab and click "Run workflow" once to test it.
The model must be trained with the pinned `requirements-serve.txt` versions. The demo model is refused.

**Laptop fallback:** run `python -m src.monitoring.shadow run --dir ../shadow-data` a few minutes after every hour
(cron on Mac / Linux, Task Scheduler on Windows), then commit and push `../shadow-data`.

## Decision log

| Date | Decision |
|---|---|
| 15 Dec 2026 | Train only on historical data; live collector parked |
| 15 Dec 2026 | Keep data in `data/raw`; re-download the full history from 2017 |
| 15 Dec 2026 | Never build features or labels from outage minutes |
| 15 Dec 2026 | Add the fee-aware `trade_label` (0.2% round trip) |
| 15 Dec 2026 | Long-only spot; no margin or futures |
| 15 Dec 2026 | Compare LogReg, LightGBM and XGBoost against baselines |
| 15 Dec 2026 | Full paper trading dropped; shadow mode optional |
| 16 Dec 2026 | Walk-forward validation, expanding and rolling, with a 60-minute purge; final test held out |
| 16 Dec 2026 | Model settings fixed from research (depth 4, learning rate 0.03, subsampling 0.8, early stopping on the latest 10% of each training fold) |
| 16 Dec 2026 | First walk-forward run: LightGBM = XGBoost > LogReg > baselines in 10/10 folds |
| 16 Dec 2026 | Models support 2- and 3-class targets; early-stopping purge derived from coins x horizon; 25 model tests |
| 16 Dec 2026 | Teammate's commit 8e16486 (final training, MLflow) kept in history only; `main` uses our own code |
| 16 Dec 2026 | Backtest: profitable before fees, loses after fees at a 1-hour horizon; result reported as is |
| 16 Dec 2026 | Build the full architecture first; profitability improvements parked until afterwards |
| 20 Dec 2026 | Final model: LightGBM. Teammate's `train.py` / `tracking.py` from 8e16486 brought onto `main`; the final test also reports the backtest after fees |
| 20 Dec 2026 | Production promotion requires a passing smoke test and beating both baselines on the final test |
| 20 Dec 2026 | Live features from Binance REST klines, through the same code path as training; refuse rather than serve unclean rows |
| 20 Dec 2026 | API: `POST /predict` for given features, `GET /predict/latest` for live; model from a folder or the MLflow registry |
| 20 Dec 2026 | Docker: model mounted, not baked in; pinned serving requirements without MLflow or XGBoost |
| 20 Dec 2026 | CI: tests, then Docker build and smoke test with a demo model |
| 20 Dec 2026 | Cloud deploy skipped for now; may be added later |
| 20 Dec 2026 | Shadow mode runs hourly in GitHub Actions; model and logs on a separate `shadow-log` branch; drift reference = last 12 months |
| 20 Dec 2026 | Airflow and dbt dropped: the pipeline is a few batch commands and GitHub Actions already schedules the hourly job |

## Risks

- **Fees vs edge:** studies of hourly BTC show signals that are profitable before costs failing after 0.1%
  costs. Ours are 0.2%.
- **Market change:** today's market is calmer than 2017 to 2021, so older patterns may not hold. That is why
  expanding and rolling windows are compared.
- **Selection bias:** every extra configuration tried raises the chance of a lucky winner. Keep tries few, log
  all of them, and touch the final test once.
- **Execution:** trades are assumed to fill at the candle close; real fills can be worse (slippage).
