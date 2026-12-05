"""Read the frozen Phase 3 release and align the local validation rows."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from cra_dss.features.phase3 import PREDICTION_KEYS, read_phase2_run

DOCS = Path(__file__).resolve().parents[3] / "docs"
PRIMARY_GROUP = "ucdp_plus_combined"
RF = "random_forest_probability"
XGB = "xgboost_probability"
KEYS = ["country_id", "target_year"]

FEATURE_LABELS = {
    "lag_activity": "Historical conflict activity",
    "log_gdp_per_capita": "Log GDP per capita",
    "log_population": "Log population",
    "v2x_polyarchy": "Electoral democracy",
    "v2x_jucon": "Judicial constraints",
}
SHAP_COLUMNS = [
    *PREDICTION_KEYS, "predicted_probability", "base_log_odds", "prediction_log_odds", *FEATURE_LABELS,
]
FEATURE_GROUP_LABELS = {
    PRIMARY_GROUP: "UCDP + socioeconomic + governance",
    "ucdp": "UCDP only",
    "ucdp_plus_socioeconomic": "UCDP + socioeconomic",
    "ucdp_plus_political": "UCDP + governance",
    "socioeconomic_only": "Socioeconomic only",
    "political_only": "Governance only",
    "combined": "Socioeconomic + governance",
}
FORECAST_LABELS = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "logistic_regression": "Logistic Regression",
    "persistence": "Persistence",
    "training_prevalence": "Training prevalence",
}


@dataclass(frozen=True)
class Reference:
    manifest: dict
    metrics: dict
    global_shap: pd.DataFrame
    local_examples: pd.DataFrame
    shap_checks: dict
    row_hashes: dict[str, str]

    @property
    def model_version(self) -> str:
        return f"Phase 3 v{self.manifest['package_version']}"


@dataclass(frozen=True)
class ValidationRun:
    rows: pd.DataFrame
    outcomes: pd.DataFrame
    shap: pd.DataFrame | None
    shap_notice: str = ""


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def load_reference() -> Reference:
    folder = DOCS / "phase3-reference"
    reference = Reference(
        _json(folder / "manifest.json"),
        _json(folder / "metrics.json"),
        pd.read_csv(folder / "shap-global.csv"),
        pd.read_csv(folder / "shap-local.csv"),
        _json(folder / "shap-checks.json"),
        _json(DOCS / "phase4-reference" / "row-artifacts.json"),
    )
    feature_order = reference.manifest["feature_groups"][PRIMARY_GROUP]
    checks = reference.shap_checks
    if checks["feature_group"] != PRIMARY_GROUP or tuple(checks["feature_order"]) != tuple(FEATURE_LABELS) or (
        checks["feature_order"] != feature_order
    ):
        raise ValueError("The reference SHAP feature order differs from the full XGBoost fit.")
    return reference


def _verified_csv(folder: Path, name: str, reference: Reference, columns: list[str]) -> pd.DataFrame:
    contents = (folder / name).read_bytes()
    if sha256(contents).hexdigest() != reference.row_hashes[name]:
        raise ValueError(f"{name} differs from the verified Phase 3 export.")
    return pd.read_csv(BytesIO(contents), usecols=columns, float_precision="round_trip")


def _require_aligned(frame: pd.DataFrame, expected: pd.DataFrame) -> None:
    if frame.duplicated(KEYS).any() or not frame[PREDICTION_KEYS].reset_index(drop=True).equals(
        expected[PREDICTION_KEYS].reset_index(drop=True)
    ):
        raise ValueError("The saved country-year keys and outcomes differ from the matched validation rows.")


def _require_probabilities(values: pd.DataFrame) -> None:
    probabilities = values.to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Verified predictions require finite probabilities in [0, 1].")


def _local_shap(folder: Path, reference: Reference, predictions: pd.DataFrame) -> pd.DataFrame:
    local = _verified_csv(folder, "shap-values.csv", reference, SHAP_COLUMNS)
    require_xgboost_explanation(local, reference, predictions)
    return local


def require_xgboost_explanation(local: pd.DataFrame, reference: Reference, predictions: pd.DataFrame) -> None:
    """Verify attribution, ordered validation keys and the Phase 3 reconstruction."""
    _require_aligned(local, predictions)
    if not np.array_equal(local["predicted_probability"], predictions[XGB]):
        raise ValueError("The explanation probabilities differ from the saved XGBoost predictions.")
    margin = local["base_log_odds"] + local[list(FEATURE_LABELS)].sum(axis=1, skipna=False)
    checks = reference.shap_checks
    if not (
        np.allclose(margin, local["prediction_log_odds"], atol=checks["margin_absolute_tolerance"], rtol=0)
        and np.allclose(expit(margin), predictions[XGB], atol=checks["probability_absolute_tolerance"], rtol=0)
    ):
        raise ValueError("The saved contributions do not reconstruct the XGBoost probabilities.")


def load_validation(phase2_run: Path, phase3_run: Path, reference: Reference) -> ValidationRun:
    status = _json(phase3_run / "run-status.json")
    if status.get("stage") != "validation" or status.get("status") != "completed":
        raise ValueError("The dashboard requires a completed Phase 3 validation run.")
    manifest = _json(phase3_run / "manifest.json")
    panel, input_record = read_phase2_run(phase2_run)
    for field in ("feature_panel_sha256", "matched_cohort_sha256"):
        if input_record[field] != manifest["input"][field] or (
            input_record[field] != reference.manifest["input"][field]
        ):
            raise ValueError("The supplied runs do not reproduce the verified Phase 2 panel.")

    eligible = panel.loc[panel["split"].eq("validation")]
    probability_names = {f"{PRIMARY_GROUP}_random_forest": RF, f"{PRIMARY_GROUP}_xgboost": XGB}
    predictions = _verified_csv(
        phase3_run, "validation-predictions.csv", reference, [*PREDICTION_KEYS, *probability_names]
    ).rename(columns=probability_names)
    _require_aligned(predictions, eligible.loc[eligible["matched"]])
    _require_probabilities(predictions[[RF, XGB]])
    if len(predictions) != reference.metrics["validation"]["rows"]:
        raise ValueError("The saved prediction count differs from the verified report.")

    view_columns = ["country_name", "origin_year", "wb_code", *PREDICTION_KEYS]
    rows = eligible[view_columns].merge(predictions, on=PREDICTION_KEYS, how="left", validate="one_to_one")
    missing = eligible[list(FEATURE_LABELS)[1:]].isna()
    rows["missing_inputs"] = [
        ", ".join(FEATURE_LABELS[feature] for feature in missing.columns[mask])
        for mask in missing.to_numpy()
    ]
    try:
        local = _local_shap(phase3_run, reference, predictions)
    except FileNotFoundError:
        return ValidationRun(rows, panel[PREDICTION_KEYS], None, "The row-level SHAP export is missing.")
    except (OSError, KeyError, ValueError) as error:
        return ValidationRun(rows, panel[PREDICTION_KEYS], None, f"Local SHAP verification failed. {error}")
    return ValidationRun(rows, panel[PREDICTION_KEYS], local)


def risk_band(probability: float | None) -> str:
    """Descriptive display bands used with the saved Random Forest outputs."""
    if probability is None or pd.isna(probability) or not 0 <= probability <= 1:
        return "Unavailable"
    if probability < 0.2:
        return "Lower"
    if probability < 0.5:
        return "Moderate"
    return "Higher"


def local_explanation(run: ValidationRun, country_id: int, year: int) -> pd.Series | None:
    """Return the XGBoost explanation for the exact country and target year."""
    if run.shap is None:
        return None
    rows = run.shap.loc[run.shap["country_id"].eq(country_id) & run.shap["target_year"].eq(year)]
    return rows.iloc[0] if len(rows) == 1 else None


def comparison_metrics(reference: Reference, group: str) -> pd.DataFrame:
    scores = {**reference.metrics["models"][group], **reference.metrics["controls"]}
    return pd.DataFrame([
        {"Forecast": label, **scores[model]} for model, label in FORECAST_LABELS.items()
    ])
