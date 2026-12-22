# market-pipeline-mlops: project blueprint v3

_Living document, last updated 22 Dec 2026. Replaces the v2 PDF (`market-pipeline-mlops_Blueprint_v2.pdf`, kept for reference). Update this file as decisions change._

## Summary

A single repository that turns **historical** Binance market data into a clean, tested dataset, compares
direction models under walk-forward validation, checks whether their signals make money after trading fees, and
serves the chosen model behind a versioned API, with MLflow tracking and Docker. The project shows data
engineering, data science, MLOps and quant skills in one system.

**Workflow:** collect historical data -> clean it and build features -> train and compare models -> pick the best
-> predict.

## What changed from v2

| Topic | v2 plan | v3 decision | Why |
|---|---|---|---|
| Data source | Live order-book feed collected from week 1 | **Historical Binance 1-minute candles** (2017 to now) for training; live collector parked | Years of history are available right away; live data would take months to build up |
| Live collector | Running continuously | **Reference only.** Built and tested, never run by the pipeline | The project uses historical data only; kept for anyone extending it to live data |
| Paper trading | Implied | **Dropped**, along with any live predictions | A few weeks of live trades proves little; the backtest on held-out data is stronger evidence |
| Storage naming | bronze / silver / gold | `data/raw` (bronze), `data/features` (gold) | Plain names are easier to follow |
| Features | Microstructure (spread, depth imbalance, microprice) | **Candle-based** (returns, volatility, volume, range, time) | Binance has no downloadable order-book history |
| Target | Volatility first, direction second | **Fee-aware direction** (`trade_label`); volatility kept as a possible later target | The strategy needs a buy / don't-buy decision |
| Strategy | Long and short, fractional Kelly for binary contracts | **Long-only Binance spot**, no margin or futures, 0.2% round-trip fees | Simple and realistic |
| Backtest | Replay recorded order book | Replay hourly candles with fees and a buy-and-hold benchmark | No order-book history |
| Validation | Chronological split with purge and embargo | **Walk-forward** (expanding and rolling) with a purge; final test period held out | Matches how the model would be retrained live |

## Progress

| Stage | Status | Notes |
|---|---|---|
| Ingestion: schemas, backfill | Done | `collector.py` kept as a reference only |
| Data download | Done | Complete and checksum-verified |
| Features, labels, dataset | Done | Outage-safe, fee-aware labels |
| Models: data, splits, baselines | Done | `data.py`, `splits.py`, `baseline.py` |
| Models: LogReg, LightGBM, XGBoost, evaluation | Done | `models.py`, `evaluate.py`; tests in `tests/test_models.py` |
| Backtest (long-only, fees) | Done | `src/backtest/backtest.py`; tests in `tests/test_backtest.py` |
| Final model, test scoring, MLflow | Done | `src/models/train.py`, `tracking.py`; tests in `tests/test_train.py` |
| Predictions on historical data | Done | `src/models/predict.py` |
| FastAPI | Done | `src/api/`; tests in `tests/test_api.py` |
| Docker | Done | `Dockerfile`, `requirements-serve.txt`, smoke test; tests in `tests/test_serving.py` |
| CI (GitHub Actions) | Done | `.github/workflows/ci.yml`: the test suite on every push |
| README, docs, results | Done | `README.md`, `RUNNING.md` |
| Live features, shadow mode, drift monitoring, cloud deploy, Airflow, dbt | Dropped | Outside the scope: historical data only (see "Dropped from scope") |

Overall: done. The whole pipeline has been run end to end on the real data, including the one-time final test (section 5).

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

## 5. Final model and MLflow (done)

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
- `promote` gives it the `production` alias only if the smoke test passed **and** it beat both baselines on
  the final test. The API will serve the `production` model.

**Final test result** (scored once on 20 Dec 2026; 2026-09-01 to 2026-12-15, 2,543 rows):

| | Log loss | Brier | Accuracy | Move AUC | Direction AUC |
|---|---|---|---|---|---|
| LightGBM | 0.9532 | 0.5643 | 53.6% | 0.720 | 0.524 |
| `last_hour` | 1.0436 | 0.6274 | 45.3% | 0.588 | 0.530 |
| `prior` | 1.0689 | 0.6462 | 51.0% | 0.500 | 0.500 |

| Threshold | After fees | Before fees | Sharpe | Max drawdown | Trades | Time in market |
|---|---|---|---|---|---|---|
| 0.40 | -33.9% | -13.5% | -4.03 | -36.2% | 135 | 10.5% |
| 0.45 | -20.1% | -4.5% | -2.57 | -21.7% | 90 | 5.3% |
| 0.50 | -20.0% | -13.9% | -3.73 | -22.3% | 37 | 1.9% |
| 0.55 | -6.5% | -3.9% | -1.79 | -8.8% | 14 | 0.6% |
| Buy-and-hold | -42.7% | -42.7% | -3.38 | -52.5% | - | 100% |

- Beats both baselines on log loss (`beats_baselines: true`), so it may be promoted to `production`.
- Same pattern as walk-forward: good at whether a fee-sized move happens (AUC 0.72), not at its direction (0.52).
- In a falling market every threshold lost less than buy-and-hold, mostly by staying in cash; all still lost
  money before and after fees. The conclusion stands: no profitable long-only signal at a 1-hour horizon.

**Run:**

```
python -m src.models.tracking log-comparison
python -m src.models.train --score-test
python -m src.models.tracking promote <version> --smoke-test-passed
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # then open http://localhost:5001
```

## 6. Predictions (done)

`src/models/predict.py`: the trained model's predictions on the historical dataset, next to what actually happened.

- By default, the newest 5 hours of each coin in the **test period**, data the model never trained on.
- Columns: P(down), P(no trade), P(up), the `long` / `cash` signal, the actual outcome (up / no trade / down by
  more than the fees) and the actual return.
- `--json` prints the same rows as a request body for the API's `POST /predict`.
- **Run:** `python -m src.models.predict` (`--hours 24`, `--split val`, `--model-dir ...`)

## 7. Prediction API (done)

`src/api/app.py` (FastAPI). Start it with `uvicorn src.api.app:app --port 8000`.

| Endpoint | What it does |
|---|---|
| `GET /health` | Model name, version, registry version, where it was loaded from, training end date, whether it beat the baselines on the test period |
| `POST /predict` | Probabilities for feature rows sent in the request (up to 1,000) |
| `GET /docs` | Interactive documentation; `POST /predict` is pre-filled with an example row |
| `GET /` | Opens `/docs` |

- Every prediction carries the model name and version.
- `signal` is `long` if P(up) > `SIGNAL_THRESHOLD` (default 0.50), else `cash`. It is for research only: the
  backtest found no threshold that beats buy-and-hold after fees.
- **Errors:** bad or non-finite feature values give 422, naming the field.
- **Which model** (`src/api/loader.py`, environment variables):
  - `MODEL_SOURCE=dir` (default): `MODEL_DIR`, or the newest folder under `data/models`
  - `MODEL_SOURCE=registry`: `MODEL_ALIAS` (default `production`) from `MLFLOW_TRACKING_URI`
- A model trained on different features or classes is refused at start-up, so a stale model is never served.

## 8. Docker (done)

```
docker build -t market-pipeline-api .
docker run -p 8000:8000 -v "$(pwd)/data/models:/app/data/models:ro" market-pipeline-api
python -m src.api.smoke_test --url http://localhost:8000 --retries 15
```

- **Image:** `python:3.13-slim` plus `libgomp1` (needed by LightGBM). Runs as a non-root user, has a Docker
  `HEALTHCHECK` on `/health`, and listens on `$PORT` (default 8000).
- **Packages:** `requirements-serve.txt`, pinned. A saved model must be loaded with the scikit-learn and LightGBM
  versions it was trained with, so train with these versions too. pytest, MLflow, XGBoost and websockets are
  left out.
- **Model:** not baked in. Mount `data/models` and the newest version is served, or set `MODEL_DIR`. With no model,
  the container stops at start-up with a clear message.
- **Smoke test** (`src/api/smoke_test.py`): `/health` is ok, `/predict` returns valid probabilities with the same
  model version, and a bad row gets 422. Exit code 0 or 1.

## 9. CI (done)

`.github/workflows/ci.yml` runs the whole test suite (Python 3.13) on every push and pull request. The tests use
made-up data only, so CI needs no Binance data.

## Dropped from scope

The project predicts from historical data only. These were built or planned at some point and then removed
(22 Dec 2026) to keep the repository focused:

| Item | Why dropped |
|---|---|
| Live features and `GET /predict/latest` | Needs live Binance data; the project uses historical data only |
| Shadow mode and drift monitoring | Need hourly live data; the scheduled job also failed without a `shadow-log` branch |
| CI Docker job and demo model | Only needed to test Docker without real data; the image is checked by hand with the smoke test |
| Cloud deploy | Not needed for the project; the image is ready for it (`$PORT`, health check) |
| Airflow and dbt | The pipeline is a few batch commands run in order |

`src/ingest/collector.py` stays as a reference for anyone who wants to extend the project to live data or paper
trading; nothing in the pipeline imports it except the backfill's dead-letter helper.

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
| 20 Dec 2026 | Airflow and dbt dropped: the pipeline is a few batch commands |
| 22 Dec 2026 | Scope cut to historical data only: live features, `/predict/latest`, shadow mode, drift monitoring, the CI Docker job and the demo model removed; `predict.py` added for predictions on historical data; shared settings moved to `src/config.py` so the pipeline no longer depends on the collector |
| 23 Dec 2026 | Final test scored once: LightGBM beats both baselines (log loss 0.953 vs 1.044 and 1.069) but loses money at every threshold; results recorded as is |

## Risks

- **Fees vs edge:** studies of hourly BTC show signals that are profitable before costs failing after 0.1%
  costs. Ours are 0.2%.
- **Market change:** today's market is calmer than 2017 to 2021, so older patterns may not hold. That is why
  expanding and rolling windows are compared.
- **Selection bias:** every extra configuration tried raises the chance of a lucky winner. Keep tries few, log
  all of them, and touch the final test once.
- **Execution:** trades are assumed to fill at the candle close; real fills can be worse (slippage).
