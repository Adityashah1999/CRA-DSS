"""Explain validation predictions from the fitted primary XGBoost model."""

import numpy as np
import pandas as pd
from scipy.special import expit
import shap
from xgboost import XGBClassifier

from cra_dss.features.phase3 import PREDICTION_KEYS
from cra_dss.models.phase2 import FEATURE_GROUPS
from cra_dss.models.phase3 import PRIMARY_GROUP, predict_xgboost, require_prediction_alignment

LOCAL_PERCENTILES = (0.1, 0.9)
MARGIN_TOLERANCE = 1e-5
PROBABILITY_TOLERANCE = 1e-6


def explain_primary(model: XGBClassifier, validation: pd.DataFrame,
                    predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return all-row contributions, global means, selected cases and additivity checks."""
    require_prediction_alignment(predictions, validation)
    features = validation[list(FEATURE_GROUPS[PRIMARY_GROUP])].astype(float)
    probabilities = predict_xgboost(model, features)
    if not np.allclose(probabilities, predictions[f"{PRIMARY_GROUP}_xgboost"], atol=0, rtol=0):
        raise ValueError("The XGBoost probabilities differ from the ordered evaluation predictions.")

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
    explanation = explainer(features, check_additivity=True)
    values = np.asarray(explanation.values, dtype=float)
    base = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    if values.shape != features.shape or base.shape != probabilities.shape or (
        list(explanation.feature_names) != list(features.columns)
    ):
        raise ValueError("SHAP output shape or feature order differs from the fitted predictor matrix.")
    reconstructed = base + values.sum(axis=1)
    margins = model.predict(features, output_margin=True, validate_features=True)
    margin_error = float(np.abs(reconstructed - margins).max())
    probability_error = float(np.abs(expit(reconstructed) - probabilities).max())
    if not (margin_error <= MARGIN_TOLERANCE and probability_error <= PROBABILITY_TOLERANCE):
        raise ValueError("SHAP contributions do not reconstruct the model margins and probabilities.")

    all_rows = validation[PREDICTION_KEYS].reset_index(drop=True).assign(
        predicted_probability=probabilities, base_log_odds=base, prediction_log_odds=margins
    )
    all_rows[list(features.columns)] = values
    global_summary = pd.DataFrame({
        "feature": features.columns,
        "mean_abs_shap_log_odds": np.abs(values).mean(axis=0),
    }).sort_values("mean_abs_shap_log_odds", ascending=False, kind="stable", ignore_index=True)

    cases = all_rows.assign(country_name=validation["country_name"].to_numpy()).sort_values(
        ["predicted_probability", "country_id", "target_year"], ignore_index=True
    )
    selected = []
    for percentile in LOCAL_PERCENTILES:
        rank = round((len(cases) - 1) * percentile)
        row = cases.iloc[rank]
        for feature in features.columns:
            selected.append({
                "risk_percentile": percentile, "country_id": row["country_id"],
                "country_name": row["country_name"], "target_year": row["target_year"],
                "predicted_probability": row["predicted_probability"],
                "base_log_odds": row["base_log_odds"], "prediction_log_odds": row["prediction_log_odds"],
                "feature": feature, "shap_log_odds": row[feature],
            })
    checks = {
        "feature_group": PRIMARY_GROUP,
        "feature_order": list(features.columns),
        "rows": len(features),
        "max_margin_absolute_error": margin_error,
        "margin_absolute_tolerance": MARGIN_TOLERANCE,
        "max_probability_absolute_error": probability_error,
        "probability_absolute_tolerance": PROBABILITY_TOLERANCE,
        "feature_perturbation": "tree_path_dependent",
        "model_output": "raw log-odds",
    }
    return all_rows, global_summary, pd.DataFrame.from_records(selected), checks
