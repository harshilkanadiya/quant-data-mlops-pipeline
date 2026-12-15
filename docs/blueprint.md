# market-pipeline-mlops: project blueprint v3

_Living document, last updated 16 Dec 2026. Replaces the v2 PDF (`market-pipeline-mlops_Blueprint_v2.pdf`, kept for reference). Update this file as decisions change._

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
| Models: LogReg, LightGBM, XGBoost, evaluation | Done | `models.py`, `evaluate.py`; results in `data/results/` |
| Backtest (long-only, fees) | Next | |
| MLflow tracking and registry | Planned | |
| FastAPI and Docker | Planned | |
| CI (GitHub Actions) | Planned | |
| Cloud deploy | Planned | |
| Drift monitoring (+ optional shadow mode) | Planned | |
| Orchestration (Airflow) and dbt | To revisit | Kept from v2, not yet decided for v3 |
| README, docs, results | Planned | |

Overall: about 40% done.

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

## 4. Backtest (planned)

- Long-only Binance spot: buy only when the model's expected gain beats the fees; otherwise stay out or sell.
- 0.2% charged on every round trip, plus optional slippage.
- Trades happen at the candle close after the signal (the 10:00 candle closes at 10:01).
- **Reports:** total return, Sharpe ratio, max drawdown, number of trades and win rate, compared against
  **buy-and-hold**.
- The strategy is only promoted if it beats the baselines and buy-and-hold **after fees**. A negative result is
  reported honestly.

## 5. MLOps (planned, unchanged from v2)

- **MLflow:** parameters, data window, fold scores and artifacts for every run; a model registry with stages.
- **FastAPI:** `/predict` (with the model version) and `/health` (loaded version, timestamp of the newest feature row).
- **Docker** image.
- **CI:** GitHub Actions running pytest and an API smoke test on every push.
- **Cloud deploy:** one service, with its cost logged in `docs/cost_log.md`.
- **Monitoring:**
  - PSI and KS drift checks on live features vs the training window.
  - Optional shadow mode: the collector feeds live candles, predictions are logged and later compared with
    what actually happened.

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

## Risks

- **Fees vs edge:** studies of hourly BTC show signals that are profitable before costs failing after 0.1%
  costs. Ours are 0.2%.
- **Market change:** today's market is calmer than 2017 to 2021, so older patterns may not hold. That is why
  expanding and rolling windows are compared.
- **Selection bias:** every extra configuration tried raises the chance of a lucky winner. Keep tries few, log
  all of them, and touch the final test once.
- **Execution:** trades are assumed to fill at the candle close; real fills can be worse (slippage).
