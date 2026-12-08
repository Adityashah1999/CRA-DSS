"""Build an auditable Phase 6 forecast from known inputs and verified history."""

import argparse
from datetime import UTC, datetime
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd

from cra_dss.dashboard.artifacts import DOCS
from cra_dss.models.phase2 import FOREST_OPTIONS
from cra_dss.prospective.inputs import file_hash, prepare_features, require_features, retrieve_sources, write_json
from cra_dss.prospective.model import (
    BOOTSTRAP_PERCENTILES, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, SHAP_TOLERANCE,
    bootstrap_limits, explain, fit_forest, frozen_history, predict, validate_history,
)
from cra_dss.prospective.results import load_results
from cra_dss.prospective.spec import (
    AS_OF, FEATURE_FILE, FEATURE_ORDER, FORECAST_FILE, GLOBAL_SHAP_FILE, LOCAL_SHAP_FILE, LOWER,
    MANIFEST_FILE, METRICS_FILE, MODEL_FILE, MODEL_NAME, MODEL_VERSION, PROBABILITY, QUALITY_FILE,
    SCHEMA_VERSION, UPPER, YEAR_FIELDS, risk_category,
)


def _csv(path: Path, rows: pd.DataFrame) -> None:
    rows.to_csv(path, index=False, lineterminator="\n", float_format="%.17g", encoding="utf-8")


def _coverage(panel: pd.DataFrame, unresolved: int) -> dict:
    return {
        "eligible": len(panel), "scored": int(panel["complete"].sum()),
        "unavailable": int((~panel["complete"]).sum()),
        "country_denominator": "Countries on the UCDP 2025 roster",
        "unresolved_2025_ucdp_location_records": unresolved,
        "availability_by_predictor": {
            feature: panel[f"{feature}_status"].value_counts().to_dict() for feature in FEATURE_ORDER
        },
        "availability_by_region": [
            {"region": region, "eligible": len(rows), "scored": int(rows["complete"].sum())}
            for region, rows in panel.groupby("region", sort=True)
        ],
    }


def run(source_dir: Path, phase2_run: Path, output: Path, historical_bundle: Path, *, download: bool) -> None:
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "run-status.json"
    try:
        write_json(status_path, {"status": "running", "stage": "prospective"})
        if download:
            retrieve_sources(source_dir)
        train, validation, frozen, history = frozen_history(phase2_run, historical_bundle)
        panel, sources, unresolved = prepare_features(source_dir, history["crosswalk_sha256"])
        require_features(panel)
        if not panel["complete"].any():
            raise ValueError("No countries have all five required predictors by the cutoff.")
        model = fit_forest(train)
        validation_scores = validate_history(model, train, validation, frozen)
        model_path = output / MODEL_FILE
        joblib.dump({"estimator": model, "feature_order": FEATURE_ORDER,
                     "model_version": MODEL_VERSION}, model_path, compress=3)
        saved = joblib.load(model_path)
        complete = panel.loc[panel["complete"]]
        feature_rows = complete[list(FEATURE_ORDER)].astype(float)
        probabilities = predict(saved["estimator"], feature_rows)
        low, high = bootstrap_limits(train, feature_rows)
        local, global_scores, shap_error = explain(saved["estimator"], feature_rows,
                                                   complete["country_id"], probabilities)
        created = datetime.now(UTC)
        forecast = panel[["country_id", "country_name", "region", "wb_code", *YEAR_FIELDS,
                          "lag_activity", "complete", "missing_inputs"]].copy()
        forecast["forecast_created_date"] = created.date().isoformat()
        forecast["provisional"] = True
        forecast["model_name"] = MODEL_NAME
        forecast["model_version"] = MODEL_VERSION
        forecast.loc[complete.index, PROBABILITY] = probabilities
        forecast.loc[complete.index, LOWER] = low
        forecast.loc[complete.index, UPPER] = high
        forecast["risk_category"] = forecast[PROBABILITY].map(risk_category)
        forecast["data_status"] = forecast["complete"].map({True: "Complete", False: "Unavailable"})
        forecast = forecast.drop(columns="complete")
        coverage = _coverage(panel, unresolved)

        _csv(output / FEATURE_FILE, panel.drop(columns="vdem_match"))
        _csv(output / FORECAST_FILE, forecast)
        _csv(output / LOCAL_SHAP_FILE, local)
        _csv(output / GLOBAL_SHAP_FILE, global_scores)
        write_json(output / QUALITY_FILE, coverage)
        write_json(output / METRICS_FILE, validation_scores)
        write_json(output / MANIFEST_FILE, {
            "schema_version": SCHEMA_VERSION,
            "scope": "experimental prospective country-year probabilities",
            "status": "completed", "as_of": AS_OF.isoformat(), **YEAR_FIELDS,
            "forecast_created_at_utc": created.isoformat(timespec="seconds"),
            "provisional": True, "coverage": coverage, "sources": sources,
            "model": {
                "name": MODEL_NAME, "version": MODEL_VERSION, "positive_class": 1,
                "feature_order": FEATURE_ORDER, "settings": saved["estimator"].get_params(),
                "preprocessing": {
                    "GDP per capita": "natural log of constant 2015 US dollars",
                    "population": "natural log of total population",
                    "other predictors": "unscaled exact-year UCDP and V-Dem indicators",
                    "missing policy": "complete cases only",
                },
                "file": MODEL_FILE, "sha256": file_hash(model_path),
            },
            "training": {
                "phase2_panel_sha256": history["feature_panel_sha256"],
                "matched_cohort_sha256": history["matched_cohort_sha256"],
                "crosswalk_sha256": history["crosswalk_sha256"],
                "historical_validation": validation_scores,
            },
            "explanations": {
                "model_version": MODEL_VERSION, "method": "Random Forest TreeSHAP",
                "units": "class-1 probability", "max_additivity_error": shap_error,
                "absolute_tolerance": SHAP_TOLERANCE,
            },
            "uncertainty": {
                "method": "country-cluster refit bootstrap of the frozen training cohort",
                "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                "percentiles": BOOTSTRAP_PERCENTILES, "training_clusters": int(train.country_id.nunique()),
            },
            "environment": {"python": platform.python_version(), **{
                name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "shap")
            }},
            "files": {name: file_hash(output / name) for name in (
                FORECAST_FILE, LOCAL_SHAP_FILE, GLOBAL_SHAP_FILE, QUALITY_FILE, METRICS_FILE, FEATURE_FILE, MODEL_FILE,
            )},
        })
    except Exception as error:
        write_json(status_path, {"status": "failed", "stage": "prospective", "error": str(error)})
        raise
    write_json(status_path, {"status": "completed", "stage": "prospective"})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/raw/phase6"))
    parser.add_argument("--phase2-run", type=Path)
    parser.add_argument("--historical-bundle", type=Path, default=DOCS.parent / "deploy")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--download", action="store_true", help="Retrieve absent pinned sources from their providers.")
    parser.add_argument("--verify-saved-run", type=Path, help="Replay inference from a trusted local run.")
    options = parser.parse_args()
    try:
        if options.verify_saved_run is not None:
            verify_saved_run(options.verify_saved_run)
            print("Saved estimator reproduces every scored 2027 probability exactly.")
            return 0
        if options.phase2_run is None or options.output_dir is None:
            parser.error("a forecast build requires --phase2-run and --output-dir")
        run(options.source_dir, options.phase2_run, options.output_dir, options.historical_bundle,
            download=options.download)
    except (ValueError, OSError, KeyError, BadZipFile) as error:
        print(f"Phase 6 failed. {error}", file=sys.stderr)
        return 1
    counts = json.loads((options.output_dir / QUALITY_FILE).read_bytes())
    print(f"Phase 6 scored {counts['scored']} of {counts['eligible']} countries in {options.output_dir}.")
    return 0


def verify_saved_run(directory: Path) -> None:
    """Check local artifacts before deserializing the model produced by this runner."""
    results = load_results(directory)
    for name in (FEATURE_FILE, MODEL_FILE):
        if file_hash(directory / name) != results.manifest["files"][name]:
            raise ValueError(f"{name} does not match the trusted local run manifest.")
    features = pd.read_csv(directory / FEATURE_FILE, float_precision="round_trip")
    require_features(features)
    complete = features.loc[features["complete"]]
    forecasts = results.rows.loc[results.rows[PROBABILITY].notna()]
    saved = joblib.load(directory / MODEL_FILE)
    if (saved["model_version"] != MODEL_VERSION or tuple(saved["feature_order"]) != FEATURE_ORDER
        or not np.array_equal(complete["country_id"], forecasts["country_id"])
        or not np.array_equal(predict(saved["estimator"], complete[list(FEATURE_ORDER)]),
                              forecasts[PROBABILITY])):
        raise ValueError("Saved model inference differs from the published forecasts.")


if __name__ == "__main__":
    raise SystemExit(main())
