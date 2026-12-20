"""
this file build the model from scatch other files call this file 
to build model

e.g. make_model("lightgbm"), and always
gets a fresh, untrained model. Every model (baselines included) has the same
scikit-learn interface: fit(X, y), predict_proba(X), predict(X).
"""

import math

from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.features.dataset import HORIZON_MINUTES
from src.ingest.collector import SYMBOLS
from src.models.baseline import LastHourBaseline, PriorBaseline

RANDOM_STATE = 42
MAX_TREES = 2000
STOP_ROUNDS = 100
STOP_FRACTION = 0.1

# Early stopping cuts the training fold into grow | purge | watch by ROW count.
# The data has one row per coin per hour, so the purge must skip every row in
# the label horizon: (coins) x (horizon in hours). 2 coins x 1 hour = 2 rows today;
# adding a coin or a longer horizon updates it automatically.
ROWS_PER_HOUR = len(SYMBOLS)
PURGE_ROWS = ROWS_PER_HOUR * math.ceil(HORIZON_MINUTES / 60)

def make_logistic_regression():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def make_lightgbm():
    return LGBMClassifier(
        n_estimators=MAX_TREES,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def make_xgboost():
    # imported here so the API image can load a LightGBM or LogReg model without XGBoost installed
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=MAX_TREES,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        random_state=RANDOM_STATE,
    )

class EarlyStopped:
    """
    Finds how many trees a boosting model should grow, then retrains it on
    the whole training fold with exactly that many.
    """

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        cut = int(len(X) * (1 - STOP_FRACTION))
        X_grow, y_grow = X[:cut], y[:cut]
        X_watch, y_watch = X[cut + PURGE_ROWS:], y[cut + PURGE_ROWS:]

        finder = clone(self.model)
        if isinstance(finder, LGBMClassifier):
            finder.fit(X_grow, y_grow, eval_X=X_watch, eval_y=y_watch,
                       callbacks=[early_stopping(STOP_ROUNDS, verbose=False)])
            self.best_trees_ = finder.best_iteration_
        else:
            finder.set_params(early_stopping_rounds=STOP_ROUNDS)
            finder.fit(X_grow, y_grow, eval_set=[(X_watch, y_watch)], verbose=False)
            self.best_trees_ = finder.best_iteration + 1

        self.model_ = clone(self.model).set_params(n_estimators=self.best_trees_)
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

MODELS = {
    "prior": PriorBaseline,
    "last_hour": LastHourBaseline,
    "logreg": make_logistic_regression,
    "lightgbm": lambda: EarlyStopped(make_lightgbm()),
    "xgboost": lambda: EarlyStopped(make_xgboost()),
}


def make_model(name: str):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name]()