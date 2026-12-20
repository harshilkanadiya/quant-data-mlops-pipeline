"""
This file is the lab notebook of the project (MLflow).

It does three things:
1. log_walk_forward      : records every walk-forward result of evaluate.py as an MLflow run
2. log_final_model       : records the final model's run and puts the model in the registry
3. promote_to_production : lets a registered model go live, but only if it beat the baselines

Registry labels ("aliases"): a new model gets `staging`. After it passes the CI
smoke test it can get `production`. The API will load whichever model has the
`production` alias, so every served prediction traces back to one registered version.

Run it with:
    python -m src.models.tracking log-comparison
    python -m src.models.tracking promote 3 --smoke-test-passed
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # browse the runs at http://localhost:5001
                                    # (not 5000: macOS AirPlay Receiver uses that port)

Based on Yuva444's commit 8e16486.
"""

import argparse
import json
import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import polars as pl
from mlflow import MlflowClient

from src.ingest.collector import PROJECT_ROOT
from src.models.evaluate import BASELINE, RESULTS_DIR
from src.models.train import METADATA_FILE, TEST_PREDICTIONS_FILE

log = logging.getLogger("tracking")

TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
ARTIFACT_ROOT = PROJECT_ROOT / "mlartifacts"

COMPARISON_EXPERIMENT = "walk-forward-comparison"
FINAL_EXPERIMENT = "final-model"
REGISTERED_MODEL = "trade-signal"
STAGING = "staging"
PRODUCTION = "production"

FOLD_METRICS = ("log_loss", "brier", "accuracy")


class PromotionRefused(RuntimeError):
    """The model is not allowed to go to production."""


def _use_experiment(name: str, tracking_uri: str, artifact_root: Path) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=artifact_root.resolve().as_uri())
    mlflow.set_experiment(name)


def log_walk_forward(
    scores: pl.DataFrame,
    tracking_uri: str = TRACKING_URI,
    artifact_root: Path = ARTIFACT_ROOT,
) -> int:
    """One MLflow run per (model, window), with every fold's scores. Returns the number of runs."""
    _use_experiment(COMPARISON_EXPERIMENT, tracking_uri, artifact_root)
    runs = 0
    for (window, model_name), group in scores.group_by(["window", "model"], maintain_order=True):
        group = group.sort("fold")
        with mlflow.start_run(run_name=f"{model_name}-{window}"):
            mlflow.log_params({
                "model": model_name,
                "window": window,
                "folds": group.height,
                "first_test_start": str(group["test_start"].min()),
            })
            for row in group.iter_rows(named=True):
                for metric in FOLD_METRICS:
                    mlflow.log_metric(metric, row[metric], step=row["fold"])
            mlflow.log_metrics({f"mean_{m}": float(group[m].mean()) for m in FOLD_METRICS})
            mlflow.set_tag("kind", "model-comparison")
        runs += 1
    log.info("logged %d walk-forward runs to %s", runs, tracking_uri)
    return runs


def beats_baselines_tag(metadata: dict) -> str:
    final = metadata.get("final_test")
    if not final:
        return "unknown"  # the final test period was not scored for this model
    return "true" if final["beats_baselines"] else "false"


def _log_final_test(final: dict) -> None:
    for key, value in final["model"].items():
        if value is not None:
            mlflow.log_metric(f"test_{key}", value)
    mlflow.log_metric("test_prior_log_loss", final["prior"]["log_loss"])
    mlflow.log_metric(f"test_{BASELINE}_log_loss", final[BASELINE]["log_loss"])
    for row in final.get("backtest", []):
        suffix = f"t{row['threshold']:.2f}"
        mlflow.log_metric(f"test_return_after_fees_{suffix}", row["total_return"])
        mlflow.log_metric(f"test_return_before_fees_{suffix}", row["return_before_fees"])
        mlflow.log_metric(f"test_sharpe_{suffix}", row["sharpe"])
        mlflow.log_metric(f"test_trades_{suffix}", row["trades"])
    if final.get("backtest"):
        mlflow.log_metric("test_hold_return", final["backtest"][0]["hold_return"])


def log_final_model(
    model,
    metadata: dict,
    version_dir: Path,
    tracking_uri: str = TRACKING_URI,
    artifact_root: Path = ARTIFACT_ROOT,
    register: bool = True,
) -> str | None:
    """Log the final model run. Registers the model and labels it `staging`.

    Returns the registered version number (a string), or None if register=False.
    """
    _use_experiment(FINAL_EXPERIMENT, tracking_uri, artifact_root)
    trained_on = metadata["trained_on"]
    final = metadata.get("final_test")

    with mlflow.start_run(run_name=f"{metadata['model_name']}-{metadata['version']}"):
        mlflow.log_params({
            "model": metadata["model_name"],
            "version": metadata["version"],
            "target": metadata["target"],
            "trees": metadata.get("trees"),
            "train_rows": trained_on["rows"],
            "train_first_time": trained_on["first_time"],
            "train_last_time": trained_on["last_time"],
            "n_features": len(metadata["feature_columns"]),
        })
        for row in metadata.get("walk_forward", []):
            mlflow.log_metric(f"walk_forward_{row['window']}_log_loss", row["log_loss"])
        if final:
            _log_final_test(final)
        mlflow.set_tag("beats_baselines", beats_baselines_tag(metadata))
        mlflow.log_artifact(str(version_dir / METADATA_FILE))
        predictions = version_dir.parent / TEST_PREDICTIONS_FILE
        if final and predictions.exists():
            mlflow.log_artifact(str(predictions))
        # cloudpickle: the default format (skops) refuses our own EarlyStopped wrapper class
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=REGISTERED_MODEL if register else None,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

    if not register:
        return None
    version = str(info.registered_model_version)
    client = MlflowClient(tracking_uri)
    client.set_model_version_tag(REGISTERED_MODEL, version, "beats_baselines", beats_baselines_tag(metadata))
    client.set_model_version_tag(REGISTERED_MODEL, version, "saved_version", metadata["version"])
    client.set_registered_model_alias(REGISTERED_MODEL, STAGING, version)
    log.info("registered %s version %s as '%s'", REGISTERED_MODEL, version, STAGING)
    return version


def promote_to_production(
    version: str | int,
    smoke_test_passed: bool = False,
    tracking_uri: str = TRACKING_URI,
) -> None:
    """Give a registered version the `production` alias.

    Two conditions, because a model that is not clearly better than a simple guess
    should never be served:
    - the CI smoke test passed (the caller says so explicitly)
    - the model beat both baselines on the held-out final test
    """
    if not smoke_test_passed:
        raise PromotionRefused("the smoke test has not passed")
    client = MlflowClient(tracking_uri)
    model_version = client.get_model_version(REGISTERED_MODEL, str(version))
    verdict = model_version.tags.get("beats_baselines", "unknown")
    if verdict != "true":
        raise PromotionRefused(
            f"version {version} did not beat the baselines on the final test (beats_baselines={verdict})"
        )
    client.set_registered_model_alias(REGISTERED_MODEL, PRODUCTION, str(version))
    log.info("version %s is now '%s'", version, PRODUCTION)


def alias_version(alias: str, tracking_uri: str = TRACKING_URI) -> str:
    """Which registered version currently has this alias."""
    client = MlflowClient(tracking_uri)
    return str(client.get_model_version_by_alias(REGISTERED_MODEL, alias).version)


def load_registered_with_metadata(alias: str = PRODUCTION, tracking_uri: str = TRACKING_URI):
    """The model that has this alias, its metadata.json and its registered version number.

    Used by the API: the metadata says which features and classes the model expects.
    """
    client = MlflowClient(tracking_uri)
    model_version = client.get_model_version_by_alias(REGISTERED_MODEL, alias)
    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}/{model_version.version}")
    path = mlflow.artifacts.download_artifacts(
        run_id=model_version.run_id, artifact_path=METADATA_FILE, tracking_uri=tracking_uri
    )
    metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    return model, metadata, str(model_version.version)


def load_registered_model(alias: str = PRODUCTION, tracking_uri: str = TRACKING_URI):
    """Load the model that has this alias (what the API will serve)."""
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}@{alias}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MLflow tracking and registry helpers.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("log-comparison", help="log walk_forward_scores.csv to MLflow")
    promote = commands.add_parser("promote", help="give a registered version the production alias")
    promote.add_argument("version")
    promote.add_argument("--smoke-test-passed", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "log-comparison":
        log_walk_forward(pl.read_csv(RESULTS_DIR / "walk_forward_scores.csv", try_parse_dates=True))
    else:
        promote_to_production(args.version, args.smoke_test_passed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()
