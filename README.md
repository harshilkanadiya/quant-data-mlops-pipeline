# market-pipeline-mlops

An end-to-end machine-learning system for crypto markets. It turns nine years of Binance 1-minute candles for BTC
and ETH into a clean, tested dataset, compares direction models under walk-forward validation, checks whether
their signals make money **after trading fees**, and serves the chosen model behind a versioned API with CI and
hourly shadow-mode monitoring.

It covers data engineering, data science, MLOps and quant research in one repository. The full design, every
decision and the detailed results are in [`docs/blueprint.md`](docs/blueprint.md).

## Headline result

The models find a **real signal**: every model beats both baselines in all 10 walk-forward folds, and every
strategy makes money before fees. But **at a 1-hour horizon the signal does not survive Binance's 0.2%
round-trip fee**: 20 of 24 model strategies lose money after fees, and none beats buy-and-hold. This matches
published research on hourly crypto signals, and the project reports it as is instead of tuning until something
looks profitable.

| Model (walk-forward, 2022-01 to 2026-08) | Log loss | Accuracy | Folds beating the `last_hour` baseline |
|---|---|---|---|
| LightGBM | 0.9998 | 49% | 10 / 10 |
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

## Architecture

```mermaid
flowchart LR
    subgraph Data
        A[Binance daily kline files<br/>data.binance.vision] -->|backfill, SHA-256 checked| B[(data/raw<br/>1-minute candles)]
        B -->|features, labels,<br/>outage-safe| C[(data/features<br/>train / val / test)]
    end
    subgraph Research
        C --> D[walk-forward<br/>evaluation]
        D --> E[backtest<br/>after fees]
    end
    subgraph MLOps
        C --> F[final training<br/>test scored once]
        F --> G[(MLflow<br/>tracking + registry)]
        F --> H[(saved model)]
        H --> I[FastAPI service<br/>in Docker]
        J[Binance REST<br/>latest candles] -->|same feature code| I
        H --> K[shadow mode<br/>hourly, GitHub Actions]
        J --> K
        K --> L[(shadow-log branch<br/>predictions + drift report)]
    end
    M[GitHub Actions CI] -.->|tests, image build,<br/>smoke test| I
```

## Repository layout

| Path | What it does |
|---|---|
| `src/ingest/` | Binance message schemas, live WebSocket collector (parked), historical backfill |
| `src/features/` | 12 past-only features, fee-aware labels, time splits; `live.py` builds the same features from the latest candles |
| `src/models/` | baselines, LogReg / LightGBM / XGBoost, walk-forward evaluation, final training, MLflow tracking |
| `src/backtest/` | long-only hourly backtest with fees and a buy-and-hold benchmark |
| `src/api/` | FastAPI service, model loader, smoke test, demo model for CI |
| `src/monitoring/` | PSI / KS drift checks and hourly shadow mode |
| `tests/` | 160 tests, all on made-up data (nothing is downloaded) |
| `.github/workflows/` | `ci.yml` (tests, Docker build, smoke test) and `shadow.yml` (hourly shadow mode) |
| `docs/blueprint.md` | the living design document: decisions, results, risks |

## Quick start

Every command from a fresh computer to live predictions, with a quick demo and fixes for common problems:
**[`RUNNING.md`](RUNNING.md)**.

Python 3.13.

```bash
pip install -r requirements.txt
python -m pytest -q
```

### The full pipeline

Each step reads what the previous one wrote under `data/` (not in git).

```bash
python -m src.ingest.backfill                  # download 2017 to yesterday (checksum-verified, resumable)
python -m src.features.dataset                 # features, labels, train / val / test
python -m src.models.evaluate                  # walk-forward comparison (about 7 minutes)
python -m src.backtest.backtest                # profit after fees for every model and threshold
python -m src.models.tracking log-comparison   # record the comparison in MLflow
python -m src.models.train --score-test        # final model; scores the held-out test period ONCE
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # then open http://localhost:5001
```

MLflow uses port 5001 because macOS keeps port 5000 for AirPlay Receiver.

`--score-test` can be used only once: a marker file refuses a second look at the test period, so it cannot turn
into a tuning set.

### Serve the model

```bash
uvicorn src.api.app:app --port 8000            # then open http://localhost:8000/docs
```

| Endpoint | What it does |
|---|---|
| `GET /health` | model name and version, training dates, whether it beat the baselines, data freshness |
| `POST /predict` | probabilities for feature rows sent in the request |
| `GET /predict/latest` | fetches the newest Binance candles and predicts for BTC and ETH |

Every answer carries the model version. Live features that touch an outage or are stale get a 503 rather than a
prediction from bad inputs. The `long` / `cash` signal is for research only: see the headline result.

### Docker

```bash
docker build -t market-pipeline-api .
docker run -p 8000:8000 -v "$(pwd)/data/models:/app/data/models:ro" market-pipeline-api
python -m src.api.smoke_test --url http://localhost:8000 --retries 15
```

The image installs the pinned `requirements-serve.txt`. Train with those versions, because a saved model must be
loaded with the scikit-learn and LightGBM versions it was trained with. No model yet? `python -m
src.api.demo_model` saves a demo model trained on made-up data (`/health` then reports `"demo": true`).

### Shadow mode

Once an hour the model predicts from live data, nothing is traded, and an hour later the prediction is checked
against what happened. `report.md` shows live accuracy and log loss, the backtest after fees, and PSI / KS drift
against the last 12 months of training data. It runs in GitHub Actions and commits to a separate `shadow-log`
branch. Set-up steps are in [`docs/blueprint.md`, section 11](docs/blueprint.md).

## Design choices worth knowing

- **No look-ahead, tested:** features use only past candles, labels are never features, and nothing is built from
  the 35 real Binance outages (8,632 missing minutes).
- **Fee-aware target:** `trade_label` is up / no trade / down by more than the 0.2% round-trip fee.
- **Walk-forward validation** with expanding and rolling windows and a purge equal to the label horizon. The final
  test period is scored once, at the very end.
- **Few configurations, all logged:** 5 models x 2 windows x 4 thresholds = 40, settings fixed in advance.
- **No train / serve skew:** live serving reuses the training code for validation, candle cleaning and features;
  a test checks that a live row equals the training row for the same minute.
- **Safe promotion:** a model gets the MLflow `production` alias only if the CI smoke test passed and it beat both
  baselines on the final test.

## Limitations

- At a 1-hour horizon the signal does not survive fees. Parked ideas: a 4-hour horizon, holding longer, and
  cross-asset and taker-buy-volume features.
- The backtest assumes fills at the candle close; real fills can be worse (slippage).
- Markets have calmed since 2017 to 2021; older patterns may not hold. Shadow mode and the drift checks watch for
  that.
- Not deployed to the cloud; the image is ready for it (`$PORT`, health check).
