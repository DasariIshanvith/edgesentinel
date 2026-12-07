"""Phase 1 baseline classifiers. Every preprocessing step lives inside the model
pipeline, so it is fitted on training data only."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


class SignedLog1p(BaseEstimator, TransformerMixin):
    """sign(x) * log1p(|x|): tames the heavy-tailed variance/magnitude features.

    Stateless, so it cannot leak information between splits.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X))


def make_logreg(seed: int) -> Pipeline:
    return Pipeline([
        ("log", SignedLog1p()),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=300, tol=1e-3, class_weight="balanced", random_state=seed)),
    ])


def make_random_forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=seed,
    )


def make_xgboost(n_classes: int, seed: int):
    from xgboost import XGBClassifier

    objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
    return XGBClassifier(
        n_estimators=1000, learning_rate=0.1, max_depth=8, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", objective=objective,
        eval_metric="logloss" if n_classes == 2 else "mlogloss",
        early_stopping_rounds=30, n_jobs=-1, random_state=seed,
    )


MODELS = ("logreg", "random_forest", "xgboost")


def build_model(name: str, n_classes: int, seed: int):
    if name == "logreg":
        return make_logreg(seed)
    if name == "random_forest":
        return make_random_forest(seed)
    if name == "xgboost":
        return make_xgboost(n_classes, seed)
    raise ValueError(f"unknown model {name!r}")


def fit_model(name: str, model, X_train, y_train, X_val, y_val):
    """Fit with class balancing. Only XGBoost uses the validation set (early stopping)."""
    if name == "xgboost":
        weights = compute_sample_weight("balanced", y_train)
        model.fit(X_train, y_train, sample_weight=weights, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_train, y_train)
    return model
