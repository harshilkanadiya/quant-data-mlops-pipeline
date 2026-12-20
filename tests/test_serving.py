"""
Tests for what the Docker image relies on: the smoke test script
(src/api/smoke_test.py), and serving without XGBoost installed
(requirements-serve.txt leaves it out).
"""

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import loader, smoke_test
from src.api.app import Prediction, create_app
from tests.test_api import dev, saved_model  # noqa: F401  (shared fixtures)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def serve(saved_model) -> TestClient:
    return TestClient(create_app(loader=lambda: loader.load_from_dir(saved_model), threshold=0.5))


def test_the_smoke_test_passes_against_a_working_api(saved_model):
    with serve(saved_model) as client:
        health = smoke_test.run_smoke_test(client)
    assert health["model_version"] == saved_model.name


def test_the_smoke_test_catches_broken_probabilities(saved_model, monkeypatch):
    original = Prediction.__init__

    def broken(self, **data):
        data["probabilities"] = {name: 0.9 for name in data["probabilities"]}   # sums to 2.7
        original(self, **data)

    monkeypatch.setattr(Prediction, "__init__", broken)
    with serve(saved_model) as client, pytest.raises(smoke_test.SmokeTestFailed, match="sum"):
        smoke_test.run_smoke_test(client)


def test_the_smoke_test_reports_an_api_that_is_not_running():
    assert smoke_test.main(["--url", "http://127.0.0.1:9", "--retries", "1"]) == 1


def test_the_sample_row_passes_the_apis_own_validation(saved_model):
    with serve(saved_model) as client:
        assert client.post("/predict", json={"rows": [smoke_test.SAMPLE_ROW]}).status_code == 200


def test_a_lightgbm_model_is_served_without_xgboost_installed(saved_model):
    """The API image has no XGBoost. Block it and serve a prediction in a fresh Python process."""
    script = f"""
import sys
sys.modules["xgboost"] = None          # any `import xgboost` now fails, as in the image
from fastapi.testclient import TestClient
from src.api import loader, smoke_test
from src.api.app import create_app
app = create_app(loader=lambda: loader.load_from_dir({str(saved_model)!r}), threshold=0.5)
with TestClient(app) as client:
    smoke_test.run_smoke_test(client)
print("ok")
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")


def test_serve_requirements_are_pinned_and_cover_the_api():
    lines = [line.strip() for line in (PROJECT_ROOT / "requirements-serve.txt").read_text().splitlines()]
    pins = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    assert all(version for version in pins.values()), "every serving package must be pinned"
    for package in ("fastapi", "uvicorn", "scikit-learn", "scipy", "lightgbm", "polars", "httpx", "joblib"):
        assert package in pins, f"{package} is missing from requirements-serve.txt"
    assert "xgboost" not in pins and "mlflow" not in pins and "pytest" not in pins


def test_the_demo_model_is_served_and_labelled_as_a_demo(tmp_path):
    from src.api import demo_model

    version_dir = demo_model.make_demo_model(tmp_path)
    with serve(version_dir) as client:
        health = smoke_test.run_smoke_test(client)
    assert health["demo"] is True
    assert health["model_version"] == demo_model.DEMO_VERSION
