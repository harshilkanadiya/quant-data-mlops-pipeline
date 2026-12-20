"""
This file checks a RUNNING API from the outside, the way a user would.

It is used after `docker run` and in CI (GitHub Actions) before a model may be
promoted to production (src.models.tracking promote ... --smoke-test-passed).

Checks:
1. GET /health answers 200 with status "ok" and a model version
2. POST /predict with a realistic feature row answers 200, with probabilities
   that are finite, between 0 and 1 and sum to 1, and the same model version
3. POST /predict with a bad row answers 422 (input validation works)

Run it with:
    python -m src.api.smoke_test                         # http://localhost:8000
    python -m src.api.smoke_test --url http://host:port --retries 30
"""

import argparse
import math
import sys
import time

import httpx

from src.features.features import FEATURE_COLUMNS

# A typical quiet hour for BTC: small moves, normal volume, mid-range, Tuesday 13:00 UTC.
SAMPLE_ROW = {
    "symbol": "BTCUSDT",
    "return_5m": 0.0004, "return_15m": -0.0006, "return_60m": 0.0012, "return_240m": 0.0031,
    "volatility_15m": 0.0007, "volatility_60m": 0.0008, "volatility_240m": 0.0009,
    "volume_ratio": 1.1, "trades_ratio": 1.05, "range_position": 0.62,
    "hour": 13, "weekday": 2,
}
assert set(SAMPLE_ROW) - {"symbol"} == set(FEATURE_COLUMNS), "SAMPLE_ROW must have every model feature"


class SmokeTestFailed(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeTestFailed(message)


def wait_until_up(client: httpx.Client, retries: int, delay: float) -> None:
    for attempt in range(retries):
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        if attempt < retries - 1:
            time.sleep(delay)
    raise SmokeTestFailed(f"/health did not answer 200 after {retries} tries")


def run_smoke_test(client: httpx.Client) -> dict:
    """Run every check against `client` (its base URL is the API). Returns /health on success."""
    health = client.get("/health")
    check(health.status_code == 200, f"/health answered {health.status_code}")
    health = health.json()
    check(health.get("status") == "ok", f"/health status is {health.get('status')!r}")
    check(bool(health.get("model_version")), "/health has no model version")

    response = client.post("/predict", json={"rows": [SAMPLE_ROW]})
    check(response.status_code == 200, f"/predict answered {response.status_code}: {response.text[:300]}")
    body = response.json()
    check(body.get("model_version") == health["model_version"], "/predict and /health disagree on the model version")
    check(len(body.get("predictions", [])) == 1, "/predict did not return exactly one prediction")
    probabilities = body["predictions"][0]["probabilities"]
    check("up" in probabilities, f"no 'up' probability in {probabilities}")
    check(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values()), f"bad probabilities {probabilities}")
    check(abs(sum(probabilities.values()) - 1) < 1e-6, f"probabilities sum to {sum(probabilities.values())}")

    bad = client.post("/predict", json={"rows": [{**SAMPLE_ROW, "hour": 99}]})
    check(bad.status_code == 422, f"an invalid row answered {bad.status_code}, expected 422")
    return health


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a running prediction API.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--retries", type=int, default=1, help="how many times to wait for /health first")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between tries")
    args = parser.parse_args(argv)

    with httpx.Client(base_url=args.url, timeout=10) as client:
        try:
            wait_until_up(client, args.retries, args.delay)
            health = run_smoke_test(client)
        except SmokeTestFailed as exc:
            print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
            return 1
    print(f"smoke test passed: {health['model_name']} version {health['model_version']} at {args.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
