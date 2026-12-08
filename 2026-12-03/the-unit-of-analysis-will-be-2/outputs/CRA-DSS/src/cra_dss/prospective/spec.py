"""Frozen study definition and identifiers shared by training and display."""

from datetime import date

from cra_dss.features.historical import FEATURE
from cra_dss.features.phase2 import FEATURES

AS_OF = date(2026, 12, 8)
ORIGIN_YEAR, TARGET_YEAR = 2026, 2027
LAG_YEAR, INDICATOR_YEAR = 2025, 2024
FEATURE_ORDER = (FEATURE, *FEATURES)
MODEL_NAME = "Random Forest"
MODEL_VERSION = "cra-dss-rf-2027-v1"
SCHEMA_VERSION = 1
PROBABILITY = "conflict_probability"
LOWER = "bootstrap_p05"
UPPER = "bootstrap_p95"
FORECAST_FILE = "forecast-2027.csv"
LOCAL_SHAP_FILE = "shap-local-2027.csv"
GLOBAL_SHAP_FILE = "shap-global-2027.csv"
QUALITY_FILE = "data-quality.json"
METRICS_FILE = "historical-validation.json"
FEATURE_FILE = "features-2027.csv"
MODEL_FILE = "random-forest-2027.joblib"
MANIFEST_FILE = "forecast-manifest.json"
DISCLAIMER = (
    "Experimental prospective forecast. This research prototype has not been validated as an "
    "operational conflict early-warning system."
)
YEAR_FIELDS = {
    "origin_year": ORIGIN_YEAR, "target_year": TARGET_YEAR,
    "feature_year": LAG_YEAR, "indicator_year": INDICATOR_YEAR,
}


def risk_category(probability: float) -> str:
    if not 0 <= probability <= 1:
        return "Unavailable"
    if probability < 0.2:
        return "Low"
    if probability < 0.5:
        return "Moderate"
    return "High"
