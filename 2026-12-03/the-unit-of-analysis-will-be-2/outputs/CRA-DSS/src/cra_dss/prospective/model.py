"""Refit the verified Random Forest and explain its positive-class probabilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss

from cra_dss.dashboard.artifacts import PRIMARY_GROUP, RF, load_reference
from cra_dss.dashboard.bundle import load_bundle
from cra_dss.evaluation.metrics import class_support
from cra_dss.features.historical import TARGET
from cra_dss.features.phase3 import read_phase2_run
from cra_dss.models.phase2 import FOREST_OPTIONS
from cra_dss.prospective.spec import FEATURE_ORDER, MODEL_VERSION, PROBABILITY

BOOTSTRAP_REPLICATES = 200
BOOTSTRAP_SEED = 1706
BOOTSTRAP_PERCENTILES = (5, 95)
SHAP_TOLERANCE = 1e-8


def frozen_history(phase2_run: Path, historical_bundle: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    panel, source = read_phase2_run(phase2_run)
    reference = load_reference()
    for key in ("feature_panel_sha256", "matched_cohort_sha256", "crosswalk_sha256"):
        if source[key] != reference.manifest["input"][key]:
            raise ValueError(f"The historical cohort does not match the verified release ({key}).")
    if tuple(reference.manifest["feature_groups"][PRIMARY_GROUP]) != FEATURE_ORDER:
        raise ValueError("The published full-feature model has a different feature order.")
    matched = panel.loc[panel["matched"]]
    train = matched.loc[matched["split"].eq("train")]
    validation = matched.loc[matched["split"].eq("validation")]
    if train["target_year"].max() >= validation["target_year"].min():
        raise ValueError("Historical training years must precede validation years.")
    if train[TARGET].nunique() != 2 or validation[TARGET].nunique() != 2:
        raise ValueError("Both historical cohorts must contain both outcome classes.")
    release = load_bundle(historical_bundle, reference)
    frozen = release.rows.loc[release.rows[RF].notna(), ["country_id", "target_year", TARGET, RF]]
    return train, validation, frozen, source


def fit_forest(train: pd.DataFrame) -> RandomForestClassifier:
    model = RandomForestClassifier(**FOREST_OPTIONS)
    model.fit(train[list(FEATURE_ORDER)].astype(float), train[TARGET].astype(int))
    return model


def predict(model: RandomForestClassifier, features: pd.DataFrame) -> np.ndarray:
    if tuple(features.columns) != FEATURE_ORDER or tuple(model.feature_names_in_) != FEATURE_ORDER:
        raise ValueError("Forecast columns must match the fitted Random Forest feature order.")
    if not np.array_equal(model.classes_, [0, 1]) or not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Prediction requires binary class order and complete finite predictors.")
    probabilities = model.predict_proba(features.astype(float))[:, 1]
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Random Forest returned an invalid conflict probability.")
    return probabilities


def validate_history(model: RandomForestClassifier, train: pd.DataFrame, validation: pd.DataFrame,
                     frozen: pd.DataFrame) -> dict:
    keys = ["country_id", "target_year", TARGET]
    if not np.array_equal(validation[keys].to_numpy(), frozen[keys].to_numpy()):
        raise ValueError("Historical validation keys or outcomes differ from the published forecasts.")
    probabilities = predict(model, validation[list(FEATURE_ORDER)])
    difference = float(np.max(np.abs(probabilities - frozen[RF].to_numpy())))
    if difference > 1e-12:
        raise ValueError("The Phase 6 refit did not reproduce the archived Random Forest probabilities.")
    return {
        "scope": "replay of previously examined fixed-vintage historical validation",
        "train": class_support(train), "validation": class_support(validation),
        "train_target_years": [int(train.target_year.min()), int(train.target_year.max())],
        "validation_target_years": [int(validation.target_year.min()), int(validation.target_year.max())],
        "average_precision": float(average_precision_score(validation[TARGET], probabilities)),
        "brier_score": float(brier_score_loss(validation[TARGET], probabilities, pos_label=1)),
        "max_probability_difference_from_phase3": difference,
    }


def bootstrap_limits(train: pd.DataFrame, features: pd.DataFrame, *,
                     replicates: int = BOOTSTRAP_REPLICATES) -> tuple[np.ndarray, np.ndarray]:
    """Refit on resampled country histories while holding features and settings fixed."""
    if replicates < 2:
        raise ValueError("The uncertainty analysis requires at least two bootstrap refits.")
    groups = list(train.reset_index(drop=True).groupby("country_id", sort=True).indices.values())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    forecasts = np.empty((replicates, len(features)), dtype=float)
    for index in range(replicates):
        draw = rng.integers(0, len(groups), size=len(groups))
        sample = train.iloc[np.concatenate([groups[group] for group in draw])]
        forecasts[index] = predict(fit_forest(sample), features)
    lower, upper = np.percentile(forecasts, BOOTSTRAP_PERCENTILES, axis=0)
    return lower, upper


def explain(model: RandomForestClassifier, features: pd.DataFrame, countries: pd.Series,
            probabilities: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    import shap

    if not np.array_equal(predict(model, features), probabilities):
        raise ValueError("The explanation must use the model that produced the saved probabilities.")
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    values = explainer.shap_values(features.astype(float), check_additivity=False)
    if values.shape != (len(features), len(FEATURE_ORDER), 2):
        raise ValueError("TreeSHAP returned an unexpected class or feature layout.")
    base = float(explainer.expected_value[1])
    positive = values[:, :, 1]
    error = float(np.max(np.abs(base + positive.sum(axis=1) - probabilities)))
    if not np.isfinite(error) or error > SHAP_TOLERANCE:
        raise ValueError("Random Forest TreeSHAP contributions do not reconstruct the class-1 probability.")
    local = pd.DataFrame(positive, columns=FEATURE_ORDER).assign(
        country_id=countries.to_numpy(), model_version=MODEL_VERSION,
        base_probability=base, **{PROBABILITY: probabilities},
    )[["country_id", "model_version", "base_probability", PROBABILITY, *FEATURE_ORDER]]
    global_scores = pd.DataFrame({
        "feature": FEATURE_ORDER, "model_version": MODEL_VERSION,
        "mean_abs_shap": np.abs(positive).mean(axis=0),
    })
    return local, global_scores, error
