"""Fit the prescribed one-feature Logistic Regression and reference forecasts."""

import warnings
from dataclasses import dataclass

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from cra_dss.evaluation.splits import split_for_target_year
from cra_dss.features.historical import FEATURE, TARGET

MODEL_OPTIONS = {
    "penalty": "l2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 1000,
    "tol": 1e-4,
    "fit_intercept": True,
    "class_weight": None,
}
PREDICTION_COLUMNS = ("logistic_regression", "prevalence", "persistence")


@dataclass(frozen=True)
class Baselines:
    logistic: LogisticRegression
    prevalence: float


def fit_baselines(train: pd.DataFrame) -> Baselines:
    """Fit once on eligible training years and freeze the training prevalence."""
    if not (
        train["split"].eq("train").fillna(False).all()
        and train["target_year"].map(split_for_target_year).eq("train").all()
        and train["eligible"].fillna(False).all()
    ):
        raise ValueError("Fit requires only eligible training rows.")
    if train.empty or not train[FEATURE].isin([0, 1]).all():
        raise ValueError("Training requires an observed binary lag on every row.")
    if train[TARGET].isna().any() or set(train[TARGET]) != {0, 1}:
        raise ValueError("Logistic Regression requires both outcome classes in training.")
    x = train[[FEATURE]].astype("float64")
    y = train[TARGET].astype("int64")
    model = LogisticRegression(**MODEL_OPTIONS)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(x, y)
        except ConvergenceWarning as error:
            raise ValueError("Logistic Regression did not converge.") from error
    return Baselines(model, float(y.mean()))


def predict_baselines(fitted: Baselines, rows: pd.DataFrame) -> pd.DataFrame:
    """Use the same rows and lag for all three forecasters."""
    columns = ["country_id", "origin_year", "feature_year", "target_year", "split", FEATURE, TARGET]
    result = rows[columns].copy()
    x = result[[FEATURE]].astype("float64")
    result["logistic_regression"] = fitted.logistic.predict_proba(x)[:, 1]
    result["prevalence"] = fitted.prevalence
    result["persistence"] = x[FEATURE]
    return result
