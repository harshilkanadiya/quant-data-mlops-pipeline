# market-pipeline-mlops

A machine-learning pipeline for crypto markets, built on **historical data**. It downloads nine years of Binance
1-minute candles for BTC and ETH, turns them into a clean, tested dataset, compares direction models under
walk-forward validation, checks whether their signals make money **after trading fees**, and serves the best model
through a versioned API, with MLflow tracking and Docker.

It covers data engineering, data science, MLOps and quant research in one repository. The full design, every
decision and the detailed results are in [`docs/blueprint.md`](docs/blueprint.md).

## Workflow

| Step | What happens | Command |
|---|---|---|
| 1. Collect | Download historical 1-minute candles from Binance (2017 to yesterday), checksum-verified | `python -m src.ingest.backfill` |
| 2. Clean and build features | 12 past-only features, a fee-aware label, train / validation / test split | `python -m src.features.dataset` |
| 3. Train and compare | 2 baselines and 3 models, walk-forward validation; backtest after fees | `python -m src.models.evaluate`<br/>`python -m src.backtest.backtest` |
| 4. Pick the best | Train the best model on all development data, score the held-out test period once, log to MLflow | `python -m src.models.train --score-test` |
| 5. Predict | Predictions on the historical test period, or through the API (FastAPI, in Docker) | `python -m src.models.predict`<br/>`uvicorn src.api.app:app` |

Every command, in order, with a quick demo and fixes for common problems: **[`RUNNING.md`](RUNNING.md)**.

```mermaid
flowchart LR
    A[Binance historical<br/>kline files] -->|1. backfill| B[(data/raw<br/>1-minute candles)]
    B -->|2. features + labels| C[(data/features<br/>train / val / test)]
    C -->|3. walk-forward| D[model comparison<br/>+ backtest after fees]
    D -->|4. best model| E[final training<br/>test scored once]
    E --> F[(MLflow<br/>runs + model registry)]
    E --> G[(data/models<br/>saved model)]
    G -->|5. predict| H[predictions on<br/>historical data]
    G --> I[FastAPI in Docker<br/>/predict]
```

## Results

The models find a **real signal**: every model beats both baselines in all 10 walk-forward folds, and every
strategy makes money before fees. But **at a 1-hour horizon the signal does not survive Binance's 0.2%
round-trip fee**: in walk-forward, 20 of 24 model strategies lose money after fees and none beats
buy-and-hold, and on the held-out final test every threshold loses money. This matches
published research on hourly crypto signals, and the project reports it as is instead of tuning until something
looks profitable.

| Model (walk-forward, 2022-01 to 2026-08) | Log loss | Accuracy | Folds beating the `last_hour` baseline |
|---|---|---|---|
| **LightGBM** (chosen) | 0.9998 | 49% | 10 / 10 |
| XGBoost | 0.9998 | 49% | 10 / 10 |
| Logistic regression | 1.0285 | 49% | 10 / 10 |
| `last_hour` baseline | 1.0755 | 43% | - |
| `prior` baseline | 1.0950 | 39% | - |

| Long-only backtest, 2022-01 to 2026-08 | Before fees | After fees | Max drawdown | Trades |
|---|---|---|---|---|
| LightGBM, P(up) > 0.50 | +62% | -54% | -56% | 1,250 |
| LightGBM, P(up) > 0.55 | +28% | -7% | -17% | 311 |
| Buy-and-hold BTC + ETH | +17% | +17% | -70% | - |

Where the edge comes from: the models predict *whether* the price will move more than the fees well (AUC 0.71),
but the *direction* only weakly (AUC 0.55), and a long-only strategy needs the direction.

### Final test (held out, scored once: 2026-09-01 to 2026-12-15)

The test period was never used for any choice and was scored a single time. It confirms the walk-forward result.

| Final test, 2,543 rows | Log loss | Accuracy | Move AUC | Direction AUC |
|---|---|---|---|---|
| **LightGBM** | **0.9532** | **53.6%** | **0.72** | 0.52 |
| `last_hour` baseline | 1.0436 | 45.3% | 0.59 | 0.53 |
| `prior` baseline | 1.0689 | 51.0% | 0.50 | 0.50 |

| Long-only backtest, final test | Before fees | After fees | Max drawdown | Trades | Time in market |
|---|---|---|---|---|---|
| LightGBM, P(up) > 0.40 | -13% | -34% | -36% | 135 | 10.5% |
| LightGBM, P(up) > 0.45 | -4% | -20% | -22% | 90 | 5.3% |
| LightGBM, P(up) > 0.50 | -14% | -20% | -22% | 37 | 1.9% |
| LightGBM, P(up) > 0.55 | -4% | -7% | -9% | 14 | 0.6% |
| Buy-and-hold BTC + ETH | -43% | -43% | -53% | - | 100% |

- **The model beats both baselines** on log loss, so it passes the promotion rule (`beats_baselines: true`).
- It again predicts **whether** the price moves more than the fees well (AUC 0.72), but the **direction** no better
  than the `last_hour` baseline (0.52), the same pattern as in walk-forward.
- The market fell 43% in this period. Every threshold lost less than buy-and-hold, but mainly because the
  strategy sat in cash 90% to 99% of the time. Every threshold still lost money, before and after fees, so this
  is not a profitable trading signal.

## Repository layout

| Path | What it does |
|---|---|
| `src/ingest/` | historical backfill (`backfill.py`) and message schemas; `collector.py` is a reference live collector, not used by the pipeline |
| `src/features/` | 12 past-only features, fee-aware labels, time splits |
| `src/models/` | baselines, LogReg / LightGBM / XGBoost, walk-forward evaluation, final training, MLflow tracking, predictions |
| `src/backtest/` | long-only hourly backtest with fees and a buy-and-hold benchmark |
| `src/api/` | FastAPI service, model loader, smoke test |
| `tests/` | 128 tests, all on made-up data (nothing is downloaded) |
| `Dockerfile` | the API image |
| `.github/workflows/ci.yml` | runs the tests on every push |
| `docs/blueprint.md` | the living design document: decisions, results, risks |

## Quick start

Python 3.13.

```bash
pip install -r requirements.txt
pip install -r requirements-serve.txt   # the pinned versions the Docker image uses
python -m pytest -q
```

Then the five workflow steps above. Each reads what the previous one wrote under `data/` (not in git).

### MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # then open http://localhost:5001
```

Every walk-forward run (5 models x 2 training windows, 10 folds each) and the final model's run, with its test
scores and the saved model. The model is registered as `trade-signal`. MLflow uses port 5001 because macOS keeps
port 5000 for AirPlay Receiver.

### The API

```bash
uvicorn src.api.app:app --port 8000   # then open http://localhost:8000
```

| Endpoint | What it does |
|---|---|
| `GET /health` | model name and version, training dates, whether it beat the baselines on the test period |
| `POST /predict` | probabilities for feature rows; `/docs` comes pre-filled with an example row |

Every answer carries the model version. To send real rows from the dataset, `python -m src.models.predict --json`
prints a request body ready to paste into `/docs`. The `long` / `cash` signal is for research only: see the results.

### Docker

```bash
docker build -t market-pipeline-api .
docker run -p 8000:8000 -v "$(pwd)/data/models:/app/data/models:ro" market-pipeline-api
python -m src.api.smoke_test --url http://localhost:8000 --retries 15
```

The image installs the pinned `requirements-serve.txt`. Train with those versions, because a saved model must be
loaded with the scikit-learn and LightGBM versions it was trained with.

## Design choices worth knowing

- **No look-ahead, tested:** features use only past candles, labels are never features, and nothing is built from
  the 35 real Binance outages (8,632 missing minutes).
- **Fee-aware target:** `trade_label` is up / no trade / down by more than the 0.2% round-trip fee.
- **Walk-forward validation** with expanding and rolling windows and a purge equal to the label horizon. The test
  period is scored once, at the very end; a marker file refuses a second look.
- **Few configurations, all logged:** 5 models x 2 windows x 4 thresholds = 40, settings fixed in advance.
- **Traceable predictions:** every API answer carries the model version, which leads back to its MLflow run.
- **Safe promotion:** a model gets the MLflow `production` alias only if it beat both baselines on the test period.

## Limitations and next steps

- At a 1-hour horizon the signal does not survive fees. Ideas: a 4-hour horizon, holding longer, and cross-asset
  and taker-buy-volume features.
- The backtest assumes fills at the candle close; real fills can be worse (slippage).
- Markets have calmed since 2017 to 2021; older patterns may not hold.
- Historical data only. `src/ingest/collector.py` is a starting point for anyone who wants to extend the project to
  live data or paper trading.
