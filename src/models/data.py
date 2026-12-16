"""
for this file we will focus into getting the data from dataset.py
and using that for out input(x) and target(y) for our mode

for development data (train + val files) we will use it to compare
models with walk forward validation. 
"""

import numpy as np
import polars as pl

from src.features.dataset import FEATURES_DIR
from src.features.features import FEATURE_COLUMNS

TARGET = "trade_label"
TARGET_CLASSES = {
    "trade_label": ["down", "no_trade", "up"],   # -1, 0, 1 shifted to 0, 1, 2 by to_xy
    "label": ["not_up", "up"],                   # 0, 1 used as they are
}
CLASS_NAMES = TARGET_CLASSES[TARGET]

def load_development_data(features_dir=FEATURES_DIR) -> pl.DataFrame:
    return (
        pl.concat([
            pl.read_parquet(features_dir / "train.parquet"),
            pl.read_parquet(features_dir / "val.parquet"),
        ])
        .sort("time", "symbol")
    )


def load_final_test(features_dir=FEATURES_DIR) -> pl.DataFrame:
    return pl.read_parquet(features_dir / "test.parquet").sort("time", "symbol")

def to_xy(df: pl.DataFrame, target: str = TARGET) -> tuple[np.ndarray, np.ndarray]:
    X = df.select(FEATURE_COLUMNS).to_numpy()
    y = df[target].to_numpy().astype(np.int64)
    if target == "trade_label":
        y = y + 1
    return X, y



