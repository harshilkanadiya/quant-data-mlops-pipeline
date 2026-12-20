"""
This file finds and loads the model the API serves.

Where the model comes from is set by environment variables, so the same code
works on a laptop, in Docker and in the cloud:

    MODEL_SOURCE=dir        (default) a folder saved by src.models.train
        MODEL_DIR=...       the version folder; default: the newest under data/models
    MODEL_SOURCE=registry   the MLflow registry
        MODEL_ALIAS=...     default: production
        MLFLOW_TRACKING_URI default: the project's sqlite:///mlflow.db

A model is refused at start-up if it expects different features or classes
than this code builds, so a stale model can never be served silently.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.features.features import FEATURE_COLUMNS
from src.models.train import latest_version_dir, load_model, predict_proba


class ModelMismatch(RuntimeError):
    """The saved model does not match the features or classes this code uses."""


@dataclass
class LoadedModel:
    model: Any
    metadata: dict
    source: str                          # where it was loaded from, for /health
    registered_version: str | None = None

    @property
    def name(self) -> str:
        return self.metadata["model_name"]

    @property
    def version(self) -> str:
        return self.metadata["version"]

    @property
    def class_names(self) -> list[str]:
        return self.metadata["class_names"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return predict_proba(self.model, X)


def check_compatible(metadata: dict) -> None:
    if metadata.get("feature_columns") != FEATURE_COLUMNS:
        raise ModelMismatch(
            f"model {metadata.get('version')} was trained on features {metadata.get('feature_columns')}, "
            f"but this code builds {FEATURE_COLUMNS}; retrain it"
        )
    if "up" not in metadata.get("class_names", []):
        raise ModelMismatch(f"model {metadata.get('version')} has no 'up' class: {metadata.get('class_names')}")


def load_from_dir(version_dir: Path | None = None) -> LoadedModel:
    version_dir = Path(version_dir) if version_dir else latest_version_dir()
    model, metadata = load_model(version_dir)
    check_compatible(metadata)
    return LoadedModel(model, metadata, source=str(version_dir))


def load_from_registry(alias: str, tracking_uri: str) -> LoadedModel:
    from src.models import tracking   # imports mlflow only when the registry is used

    model, metadata, version = tracking.load_registered_with_metadata(alias, tracking_uri)
    check_compatible(metadata)
    return LoadedModel(model, metadata, f"models:/{tracking.REGISTERED_MODEL}@{alias}", version)


def load_from_env(env: dict | None = None) -> LoadedModel:
    env = os.environ if env is None else env
    source = env.get("MODEL_SOURCE", "dir")
    if source == "dir":
        return load_from_dir(env.get("MODEL_DIR") or None)
    if source == "registry":
        from src.models import tracking

        return load_from_registry(
            env.get("MODEL_ALIAS", tracking.PRODUCTION),
            env.get("MLFLOW_TRACKING_URI", tracking.TRACKING_URI),
        )
    raise ValueError(f"MODEL_SOURCE must be 'dir' or 'registry', not {source!r}")
