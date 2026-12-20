# How to run the project

Every command, in order, from a fresh computer to the live predictions. Commands are for Mac / Linux; Windows
differences are noted. Run everything from the project folder unless a step says otherwise.

- **First time?** Do parts 1 to 9 in order.
- **Showing it to someone, with everything already set up?** Jump to [Quick demo](#quick-demo).

---

## 1. Install once

- **Python 3.13** (python.org). 3.12 also works for running the pipeline.
- **Git**
- **Docker Desktop**, started (only for part 7)

## 2. Get the code

```bash
git clone https://github.com/harshilkanadiya/quant-data-mlops-pipeline.git
```
```bash
cd quant-data-mlops-pipeline
```

Already have it? Update it instead:
```bash
git checkout main
```
```bash
git pull origin main
```

## 3. Set up Python

Create and activate a virtual environment:
```bash
python3.13 -m venv .venv
```
```bash
source .venv/bin/activate
```
Windows: `py -3.13 -m venv .venv`, then `.venv\Scripts\activate`.
Activate it again every time you open a new terminal (your prompt then starts with `(.venv)`).

Install the packages, then the pinned serving versions on top, so the model you train loads in Docker:
```bash
pip install -r requirements.txt
```
```bash
pip install -r requirements-serve.txt
```

Check everything works (all tests should pass; nothing is downloaded):
```bash
python -m pytest -q
```

## 4. Get the data

The data is **not in git**. It lives in `data/` inside the project folder that downloaded it.

**Option A, download it** (2017 to yesterday, checksum-verified; takes a few hours; safe to stop and run again):
```bash
python -m src.ingest.backfill
```

**Option B, copy it** from another copy of the project (yours or your teammate's):
```bash
cp -R /path/to/other/quant-data-mlops-pipeline/data ./
```

Check it is there (should list folders like `date=2017-08-17`):
```bash
ls data/raw/kline | head -3
```

Build the features, labels and train / val / test files:
```bash
python -m src.features.dataset
```

## 5. Research: compare the models and backtest them

Walk-forward comparison of every model (about 7 minutes; prints the score table):
```bash
python -m src.models.evaluate
```

Backtest after fees (a few seconds; prints profit before and after fees):
```bash
python -m src.backtest.backtest
```

## 6. Final model and MLflow

Record the model comparison in MLflow:
```bash
python -m src.models.tracking log-comparison
```

Train the final model. **`--score-test` scores the held-out test period and works only ONCE**: agree with your
teammate first that the model choice is final. Without `--score-test` it just trains and saves.
```bash
python -m src.models.train --score-test
```

Open MLflow (port **5001**: macOS uses 5000 for AirPlay), then go to **http://localhost:5001**. Ctrl+C stops it.
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
What to look at: the `walk-forward-comparison` experiment sorted by `mean_log_loss`, the `final-model` run's test
metrics, and the **Models** tab (`trade-signal`).

## 7. The prediction API

Start it (leave this terminal open):
```bash
uvicorn src.api.app:app --port 8000
```

Open **http://localhost:8000** (it opens the interactive docs). Try:
- `GET /predict/latest`: live BTC and ETH predictions right now ("Try it out", then "Execute")
- `GET /health`: which model is served
- `POST /predict`: predictions for feature values you type in

Or from a second terminal:
```bash
curl http://localhost:8000/predict/latest
```

Ctrl+C stops it.

## 8. Run it in Docker

Stop the API from part 7 first (it uses the same port).

Build the image:
```bash
docker build -t market-pipeline-api .
```

Run it with your trained model:
```bash
docker run -p 8000:8000 -v "$(pwd)/data/models:/app/data/models:ro" market-pipeline-api
```
Windows PowerShell: `-v "${PWD}/data/models:/app/data/models:ro"`.

In a second terminal (with `.venv` activated), check it answers correctly; it should print "smoke test passed":
```bash
python -m src.api.smoke_test --url http://localhost:8000 --retries 15
```

http://localhost:8000 works here too. Ctrl+C in the first terminal stops the container.

No trained model yet? Make a demo one (made-up data, for testing only):
```bash
python -m src.api.demo_model
```

## 9. GitHub: CI and shadow mode

**CI** runs by itself on every push: open the repository on GitHub, then the **Actions** tab, and check both jobs
are green.

**Promote** the model to production (use the version number part 6 printed; refused unless it beat both
baselines on the test period):
```bash
python -m src.models.tracking promote 1 --smoke-test-passed
```

**Shadow mode** (set up once): hourly live predictions on a separate `shadow-log` branch. Replace `<version>` with
the folder name in `data/models`:
```bash
git worktree add --orphan -b shadow-log ../shadow-data
```
```bash
python -m src.monitoring.shadow init --model-dir data/models/<version> --out ../shadow-data
```
```bash
cd ../shadow-data && git add -A && git commit -m "Start shadow mode" && git push -u origin shadow-log && cd -
```
Then on GitHub: **Actions**, **Shadow mode**, **Run workflow**. Every hour it updates `report.md` on the
`shadow-log` branch: live accuracy, the backtest after fees, and drift.

---

## Quick demo

When parts 1 to 6 are already done, this is all you need to show the project working:

```bash
source .venv/bin/activate
```
```bash
python -m pytest -q
```
```bash
uvicorn src.api.app:app --port 8000
```
Open **http://localhost:8000** and run `GET /predict/latest` for live predictions.

In a second terminal, for the experiment history:
```bash
source .venv/bin/activate
```
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
Open **http://localhost:5001**.

Also worth showing: the research tables (`python -m src.backtest.backtest`, a few seconds), the green CI runs in
the GitHub **Actions** tab, and `report.md` on the `shadow-log` branch.

---

## When something goes wrong

| Problem | Fix |
|---|---|
| `expanded paths were empty ... data/raw/kline` | The data is not in this folder: part 4 (download or copy it) |
| `ModuleNotFoundError` | The virtual environment is not active: `source .venv/bin/activate` |
| `no saved model under .../data/models` | Train one first: part 6 (or `python -m src.api.demo_model` for a test) |
| http://localhost:5000 is blank | Use port 5001 for MLflow (part 6) |
| `address already in use` | Something else uses the port: stop it, or use `--port 8001` and open http://localhost:8001 |
| `final test period was already scored` | Working as designed: the test period can be used once. Train without `--score-test` |
| Docker: `Cannot connect to the Docker daemon` | Start Docker Desktop and wait until it says it is running |
| `/predict/latest` answers 503 | Binance data had an outage or is stale in the last 24 hours: try again in a few minutes |

More detail on every part: [`README.md`](README.md) and [`docs/blueprint.md`](docs/blueprint.md).
