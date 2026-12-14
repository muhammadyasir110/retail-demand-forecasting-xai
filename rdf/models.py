"""Model wrappers with one interface: fit(X, y) / predict(X) on the feature table.

Targets are modelled as log1p(y); level-type features are log1p-transformed
for every model so that comparisons share one input representation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import ID_COLS

LEVEL_PREFIX = ("lag_", "rmean_", "rstd_", "rmax_", "sdw_lag_", "transactions")
CATEGORICAL = ["family", "store_nbr", "store_type", "cluster", "city", "state", "dow", "month"]


def feature_columns(df: pd.DataFrame, drop: tuple = ()) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS and c not in drop]


def prepare(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = df[cols].copy()
    for c in cols:
        if c.startswith(LEVEL_PREFIX):
            X[c] = np.log1p(np.clip(X[c].astype(np.float32), 0, None))
    return X


class XGB:
    name = "xgboost"

    def __init__(self, seed=0, objective="reg:squarederror", quantile_alpha=None, **params):
        self.params = dict(
            tree_method="hist", max_depth=8, learning_rate=0.05, n_estimators=600,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=20, nthread=2,
            random_state=seed, objective=objective,
        )
        if quantile_alpha is not None:
            self.params.update(objective="reg:quantileerror", quantile_alpha=quantile_alpha)
        self.params.update(params)

    def fit(self, X, y):
        self.m = xgb.XGBRegressor(**self.params).fit(X, np.log1p(y))
        return self

    def predict_log(self, X):
        return self.m.predict(X)

    def predict(self, X):
        return np.clip(np.expm1(self.predict_log(X)), 0, None)


class RF:
    name = "random_forest"

    def __init__(self, seed=0, max_rows=400_000, **params):
        self.max_rows, self.seed = max_rows, seed
        self.params = dict(n_estimators=80, max_depth=20, min_samples_leaf=20, max_features=0.33,
                           n_jobs=2, random_state=seed)
        self.params.update(params)

    def fit(self, X, y):
        if len(X) > self.max_rows:  # documented subsample: RF cost grows ~ n log n per tree
            idx = np.random.default_rng(self.seed).choice(len(X), self.max_rows, replace=False)
            X, y = X.iloc[idx], np.asarray(y)[idx]
        self.m = RandomForestRegressor(**self.params).fit(X, np.log1p(y))
        return self

    def predict(self, X):
        return np.clip(np.expm1(self.m.predict(X)), 0, None)


class RidgeModel:
    name = "ridge"

    def __init__(self, alpha=1.0, seed=0, max_rows=1_500_000):
        self.alpha, self.seed, self.max_rows = alpha, seed, max_rows

    def fit(self, X, y):
        if len(X) > self.max_rows:
            idx = np.random.default_rng(self.seed).choice(len(X), self.max_rows, replace=False)
            X, y = X.iloc[idx], np.asarray(y)[idx]
        cat = [c for c in CATEGORICAL if c in X.columns]
        num = [c for c in X.columns if c not in cat]
        ct = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=1), cat),
            ("num", StandardScaler(), num),
        ])
        self.m = make_pipeline(ct, Ridge(alpha=self.alpha)).fit(X, np.log1p(y))
        return self

    def predict(self, X):
        return np.clip(np.expm1(self.m.predict(X)), 0, None)
