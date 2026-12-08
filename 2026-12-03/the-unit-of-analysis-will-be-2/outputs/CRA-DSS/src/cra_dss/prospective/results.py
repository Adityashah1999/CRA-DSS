"""Verify the published forecast and SHAP tables without loading an estimator."""

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cra_dss.prospective.spec import (
    AS_OF, FEATURE_ORDER, FORECAST_FILE, GLOBAL_SHAP_FILE, LOCAL_SHAP_FILE, LOWER, MANIFEST_FILE,
    MODEL_NAME, MODEL_VERSION, PROBABILITY, QUALITY_FILE, SCHEMA_VERSION, UPPER, YEAR_FIELDS, risk_category,
)


@dataclass(frozen=True)
class ForecastResults:
    rows: pd.DataFrame
    local: pd.DataFrame
    global_scores: pd.DataFrame
    manifest: dict
    download: bytes


def _verified_file(directory: Path, name: str, manifest: dict) -> bytes:
    content = (directory / name).read_bytes()
    if sha256(content).hexdigest() != manifest["files"][name]:
        raise ValueError(f"{name} fails the forecast manifest checksum.")
    return content


def _csv(content: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(content), float_precision="round_trip")


def load_results(directory: Path) -> ForecastResults:
    manifest = json.loads((directory / MANIFEST_FILE).read_bytes())
    model = manifest["model"]
    if (
        manifest["schema_version"] != SCHEMA_VERSION or manifest["status"] != "completed"
        or manifest["as_of"] != AS_OF.isoformat() or manifest["provisional"] is not True
        or any(manifest[key] != year for key, year in YEAR_FIELDS.items())
        or model["name"] != MODEL_NAME or model["version"] != MODEL_VERSION
        or tuple(model["feature_order"]) != FEATURE_ORDER
        or manifest["explanations"]["model_version"] != MODEL_VERSION
        or not manifest["sources"]
        or any(date.fromisoformat(item["available_by"]) > AS_OF for item in manifest["sources"].values())
    ):
        raise ValueError("Forecast metadata does not describe the frozen provisional study.")
    content = _verified_file(directory, FORECAST_FILE, manifest)
    rows = _csv(content)
    local = _csv(_verified_file(directory, LOCAL_SHAP_FILE, manifest))
    global_scores = _csv(_verified_file(directory, GLOBAL_SHAP_FILE, manifest))
    coverage = json.loads(_verified_file(directory, QUALITY_FILE, manifest))
    scored = rows[PROBABILITY].notna()
    probabilities = rows.loc[scored, PROBABILITY].to_numpy()
    if (
        rows["country_id"].duplicated().any() or rows["country_id"].isna().any()
        or rows["country_name"].isna().any() or "target" in rows
        or not all(rows[key].eq(year).all() for key, year in YEAR_FIELDS.items())
        or not rows["model_name"].eq(MODEL_NAME).all() or not rows["model_version"].eq(MODEL_VERSION).all()
        or not rows["provisional"].eq(True).all()
        or not rows["forecast_created_date"].eq(manifest["forecast_created_at_utc"][:10]).all()
        or not rows["risk_category"].eq(rows[PROBABILITY].map(risk_category)).all()
        or not np.isfinite(probabilities).all() or not rows.loc[scored, PROBABILITY].between(0, 1).all()
        or not rows.loc[scored, LOWER].between(0, 1).all() or not rows.loc[scored, UPPER].between(0, 1).all()
        or not rows.loc[scored, LOWER].le(rows.loc[scored, UPPER]).all()
        or rows.loc[~scored, [LOWER, UPPER]].notna().any().any()
        or not scored.eq(rows["data_status"].eq("Complete")).all()
        or not (~scored).eq(rows["missing_inputs"].notna()).all()
        or coverage != manifest["coverage"]
        or (len(rows), int(scored.sum()), int((~scored).sum()))
        != (coverage["eligible"], coverage["scored"], coverage["unavailable"])
    ):
        raise ValueError("Forecast values, missingness or coverage do not match their manifest.")
    if (
        not local["model_version"].eq(MODEL_VERSION).all()
        or not global_scores["model_version"].eq(MODEL_VERSION).all()
        or tuple(local.columns[-len(FEATURE_ORDER):]) != FEATURE_ORDER
        or tuple(global_scores["feature"]) != FEATURE_ORDER
        or not np.array_equal(local["country_id"], rows.loc[scored, "country_id"])
        or not np.array_equal(local[PROBABILITY], probabilities)
        or not np.isfinite(local[["base_probability", *FEATURE_ORDER]].to_numpy()).all()
        or not np.isfinite(global_scores["mean_abs_shap"]).all()
        or not np.allclose(local["base_probability"] + local[list(FEATURE_ORDER)].sum(axis=1),
                           probabilities, rtol=0, atol=1e-8)
        or not np.allclose(global_scores["mean_abs_shap"], local[list(FEATURE_ORDER)].abs().mean(axis=0),
                           rtol=0, atol=1e-8)
    ):
        raise ValueError("TreeSHAP values do not explain the saved Random Forest probabilities.")
    return ForecastResults(rows, local, global_scores, manifest, content)
