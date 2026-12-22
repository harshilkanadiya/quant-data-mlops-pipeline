# How to run the project

Every command, in order, from a fresh computer to the predictions. Commands are for Mac / Linux; Windows
differences are noted. Run everything from the project folder.

- **First time?** Do parts 1 to 8 in order.
- **Showing it to someone, with everything already set up?** Jump to [Quick demo](#quick-demo).

---

## 1. Install once

- **Python 3.13** (python.org). 3.12 also works for running the pipeline.
- **Git**
- **Docker Desktop**, started (only for part 8)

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

Install the packages, then the pinned serving versions on top, so the model you train also loads in Docker:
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

## 4. Step 1: collect the historical data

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

## 5. Step 2: clean the data and build the features

Builds the 12 features and the labels, and splits into train / validation / test:
```bash
python -m src.features.dataset
```

## 6. Step 3: train and compare the models

Walk-forward comparison of every model (about 7 minutes; prints the score table):
```bash
python -m src.models.evaluate
```

Backtest after fees (a few seconds; prints profit before and after fees for every model):
```bash
python -m src.backtest.backtest
```

## 7. Step 4: the best model, and MLflow

Record the model comparison in MLflow:
```bash
python -m src.models.tracking log-comparison
```

Train the best model (LightGBM) on all development data and score the held-out test period. **`--score-test` works
only ONCE**: agree with your teammate first that the model choice is final. Without `--score-test` it just trains
and saves.
```bash
python -m src.models.train --score-test
```

Open MLflow (port **5001**: macOS uses 5000 for AirPlay), then go to **http://localhost:5001**. Ctrl+C stops it.
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
What to look at: the `walk-forward-comparison` experiment sorted by `mean_log_loss`, the `final-model` run's test
metrics, and the **Models** tab (`trade-signal`).

Optional: promote the model to production in the MLflow registry (use the version number the train step printed;
refused unless the model beat both baselines on the test period):
```bash
python -m src.models.tracking promote 1 --smoke-test-passed
```

## 8. Step 5: predict

**On the historical test data**, next to what actually happened:
```bash
python -m src.models.predict
```
More hours: `python -m src.models.predict --hours 24`.

**Through the API.** Start it (leave this terminal open):
```bash
uvicorn src.api.app:app --port 8000
```
Open **http://localhost:8000** (the interactive docs). Click `POST /predict`, then "Try it out", then "Execute":
it is pre-filled with an example row. `GET /health` shows which model is served. Ctrl+C stops it.

To send real rows from the dataset instead, print a request body and paste it into `/docs`:
```bash
python -m src.models.predict --hours 1 --json
```

**In Docker.** Stop the API above first (it uses the same port). Build the image:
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

**CI:** every push runs the tests on GitHub (the **Actions** tab).

---

## Quick demo

When parts 1 to 7 are already done, this is all you need to show the project working:

```bash
source .venv/bin/activate
```
```bash
python -m src.backtest.backtest
```
```bash
python -m src.models.predict
```
```bash
uvicorn src.api.app:app --port 8000
```
Open **http://localhost:8000** and run `POST /predict`.

In a second terminal, for the experiment history:
```bash
source .venv/bin/activate
```
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
Open **http://localhost:5001**.

---

## When something goes wrong

| Problem | Fix |
|---|---|
| `expanded paths were empty ... data/raw/kline` | The data is not in this folder: part 4 (download or copy it) |
| `ModuleNotFoundError` | The virtual environment is not active: `source .venv/bin/activate` |
| `no saved model under .../data/models` | Train one first: part 7 |
| `No such file ... test.parquet` | Build the dataset first: part 5 |
| http://localhost:5000 is blank | Use port 5001 for MLflow (part 7) |
| `address already in use` | Something else uses the port: stop it, or use `--port 8001` and open http://localhost:8001 |
| `final test period was already scored` | Working as designed: the test period can be used once. Train without `--score-test` |
| Docker: `Cannot connect to the Docker daemon` | Start Docker Desktop and wait until it says it is running |

More detail on every part: [`README.md`](README.md) and [`docs/blueprint.md`](docs/blueprint.md).
