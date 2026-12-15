"""
these are the benchmarks we are setting for the model
and the model has to beat this like it doesnt come from a real modeal

"""

import numpy as np

from src.features.dataset import ROUND_TRIP_COST
from src.features.features import FEATURE_COLUMNS

N_CLASSES = 3
LAST_HOUR = FEATURE_COLUMNS.index("return_60m")

class PriorBaseline:
    """Always predicts the class shares seen in training, whatever the features say."""

    def fit(self, X, y):
        counts = np.bincount(y, minlength=N_CLASSES)
        self.proba_ = counts / counts.sum()
        return self

    def predict_proba(self, X):
        return np.tile(self.proba_, (len(X), 1))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

def last_hour_class(X):
    r = X[:, LAST_HOUR]
    return np.where(r > ROUND_TRIP_COST, 2, np.where(r < -ROUND_TRIP_COST, 0, 1))


class LastHourBaseline:
    """Predicts what usually followed the last hour's move in training."""

    def fit(self, X, y):
        table = np.ones((N_CLASSES, N_CLASSES))
        np.add.at(table, (last_hour_class(X), y), 1)
        self.table_ = table / table.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, X):
        return self.table_[last_hour_class(X)]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)