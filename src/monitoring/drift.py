"""
This file checks whether the live features still look like the training data
(data drift). A model is only trustworthy on inputs like the ones it learned from.

Two checks per feature, comparing recent rows with a REFERENCE PROFILE:
- PSI (population stability index): how much the share of rows in each bin moved.
      < 0.10 ok, 0.10 to 0.25 watch, > 0.25 drift (the usual rule of thumb)
- KS (Kolmogorov-Smirnov): the largest gap between the two distributions, with its p-value.

The reference profile is built once from the LAST 12 MONTHS of development data,
not from all history: markets have calmed since 2017-2021, so comparing with the
whole history would always report drift. It is a small JSON file (bin edges, bin
shares and a sample of values), so it can live next to the model on the
shadow-log branch without the full dataset.
"""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from src.features.features import FEATURE_COLUMNS, INTEGER_FEATURE_RANGES

N_BINS = 10
REFERENCE_DAYS = 365
SAMPLE_SIZE = 5000
PSI_WATCH = 0.10
PSI_DRIFT = 0.25
MIN_ROWS = 50          # fewer recent rows than this and the checks say "too_few_rows"
EPSILON = 1e-4         # stands in for an empty bin, so PSI stays finite


def recent_reference(development: pl.DataFrame, days: int = REFERENCE_DAYS) -> pl.DataFrame:
    """The last `days` of development data: the window live data is compared with."""
    end = development["time"].max()
    return development.filter(pl.col("time") > end - timedelta(days=days))


def inner_edges(name: str, values: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Bin edges between the bins: one bin per value for hour and weekday, deciles otherwise."""
    if name in INTEGER_FEATURE_RANGES:
        low, high = INTEGER_FEATURE_RANGES[name]
        return np.arange(low, high) + 0.5
    return np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(counts.sum(), 1)


def psi(reference_shares: np.ndarray, current_shares: np.ndarray) -> float:
    ref = np.clip(np.asarray(reference_shares, dtype=float), EPSILON, None)
    cur = np.clip(np.asarray(current_shares, dtype=float), EPSILON, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def build_profile(reference: pl.DataFrame, sample_size: int = SAMPLE_SIZE, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    features = {}
    for name in FEATURE_COLUMNS:
        values = reference[name].to_numpy().astype(np.float64)
        edges = inner_edges(name, values)
        sample = rng.choice(values, size=min(sample_size, len(values)), replace=False)
        features[name] = {
            "edges": edges.tolist(),
            "shares": bin_shares(values, edges).tolist(),
            "sample": sample.tolist(),
        }
    return {
        "rows": reference.height,
        "first_time": str(reference["time"].min()),
        "last_time": str(reference["time"].max()),
        "features": features,
    }


def save_profile(profile: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile), encoding="utf-8")


def load_profile(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def status_for(psi_value: float) -> str:
    if psi_value > PSI_DRIFT:
        return "drift"
    if psi_value > PSI_WATCH:
        return "watch"
    return "ok"


def drift_report(profile: dict, current: pl.DataFrame, min_rows: int = MIN_ROWS) -> pl.DataFrame:
    """One row per feature: PSI, KS statistic and p-value, and a status."""
    rows = []
    for name in FEATURE_COLUMNS:
        ref = profile["features"][name]
        values = current[name].drop_nulls().to_numpy().astype(np.float64)
        if len(values) < min_rows:
            rows.append({"feature": name, "rows": len(values), "psi": None, "ks_statistic": None,
                         "ks_pvalue": None, "status": "too_few_rows"})
            continue
        psi_value = psi(ref["shares"], bin_shares(values, np.asarray(ref["edges"])))
        ks = ks_2samp(np.asarray(ref["sample"]), values)
        rows.append({"feature": name, "rows": len(values), "psi": psi_value,
                     "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                     "status": status_for(psi_value)})
    return pl.DataFrame(rows, schema={"feature": pl.String, "rows": pl.Int64, "psi": pl.Float64,
                                      "ks_statistic": pl.Float64, "ks_pvalue": pl.Float64, "status": pl.String})
