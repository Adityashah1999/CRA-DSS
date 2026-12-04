"""Fit and score fixed Phase 2 models on the same train and validation cohorts."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cra_dss.data.indicators import VDEM_FEATURES, WB_FEATURES
from cra_dss.evaluation.metrics import class_support
from cra_dss.features.historical import FEATURE, TARGET
from cra_dss.features.phase2 import FEATURES, require_pretest_rows
from cra_dss.models.baseline import MODEL_OPTIONS

FEATURE_GROUPS = {
    "ucdp": (FEATURE,),
    "socioeconomic_only": WB_FEATURES,
    "political_only": VDEM_FEATURES,
    "combined": FEATURES,
    "ucdp_plus_socioeconomic": (FEATURE, *WB_FEATURES),
    "ucdp_plus_political": (FEATURE, *VDEM_FEATURES),
    "ucdp_plus_combined": (FEATURE, *FEATURES),
}
FOREST_OPTIONS = {
    "n_estimators": 300, "max_depth": 5, "min_samples_leaf": 20,
    "random_state": 42, "n_jobs": 1,
}
LEARNERS = ("logistic_regression", "random_forest")


def _fit_predict(train: pd.DataFrame, validation: pd.DataFrame,
                 name: str, columns: tuple[str, ...]):
    if name == "random_forest":
        model = RandomForestClassifier(**FOREST_OPTIONS)
    else:
        model = LogisticRegression(**MODEL_OPTIONS)
        continuous = [col for col in columns if col != FEATURE]
        if continuous:
            scaling = ColumnTransformer([("scale", StandardScaler(), continuous)],
                                        remainder="passthrough")
            model = make_pipeline(scaling, model)
    model.fit(train[list(columns)].astype(float), train[TARGET].astype(int))
    return model.predict_proba(validation[list(columns)].astype(float))[:, 1]


def _scores(y: pd.Series, predictions) -> dict[str, float | None]:
    return {
        "average_precision": float(average_precision_score(y, predictions)) if y.nunique() == 2 else None,
        "brier_score": float(brier_score_loss(y, predictions, pos_label=1)),
    }


def evaluate(panel: pd.DataFrame, *, learner: str | None = None) -> tuple[dict, pd.DataFrame]:
    """Score all feature groups with both learners or one selected learner."""
    if learner is not None and learner not in LEARNERS:
        raise ValueError(f"Unknown Phase 2 learner {learner!r}.")
    learners = LEARNERS if learner is None else (learner,)
    require_pretest_rows(panel)
    complete = panel.loc[panel["matched"]].copy()
    if not complete[[FEATURE, TARGET]].isin([0, 1]).all().all() or complete[list(FEATURES)].isna().any().any():
        raise ValueError("Matched rows require all predictors and binary UCDP lag and outcome.")
    train = complete.loc[complete["split"].eq("train")]
    validation = complete.loc[complete["split"].eq("validation")]
    if train[TARGET].nunique() != 2 or validation.empty:
        raise ValueError("Matched training requires both classes and validation requires observed outcomes.")
    y = validation[TARGET].astype(int)
    predictions = validation[["country_id", "target_year", TARGET]].copy()
    metrics = {}
    for group, columns in FEATURE_GROUPS.items():
        metrics[group] = {}
        for name in learners:
            probabilities = _fit_predict(train, validation, name, columns)
            predictions[f"{group}_{name}"] = probabilities
            metrics[group][name] = _scores(y, probabilities)
    predictions["training_prevalence"] = float(train[TARGET].mean())
    predictions["persistence"] = validation[FEATURE].astype(float)
    controls = {key: _scores(y, predictions[key]) for key in ("training_prevalence", "persistence")}
    return {
        "train": class_support(train), "validation": class_support(validation),
        "models": metrics, "controls": controls,
    }, predictions
