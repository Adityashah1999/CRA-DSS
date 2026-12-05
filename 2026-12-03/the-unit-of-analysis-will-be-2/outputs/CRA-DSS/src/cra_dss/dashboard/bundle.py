"""Build and verify the compact public dashboard data bundle."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

from cra_dss.dashboard.artifacts import (
    KEYS, RF, XGB, PREDICTION_KEYS, SHAP_COLUMNS, Reference, ValidationRun,
    _require_aligned, _require_probabilities, load_reference, load_validation,
    require_xgboost_explanation,
)

ARCHIVE = "validation-bundle.zip"
MANIFEST = "validation-bundle.json"
DATA_LICENSE = "CC-BY-SA-4.0"
VIEW_MEMBER = "country-years.csv"
HISTORY_MEMBER = "observed-outcomes.csv"
SHAP_MEMBER = "shap-values.csv"
VIEW_COLUMNS = ["country_name", "origin_year", "wb_code", *PREDICTION_KEYS, RF, XGB, "missing_inputs"]
MEMBERS = {VIEW_MEMBER: VIEW_COLUMNS, HISTORY_MEMBER: PREDICTION_KEYS, SHAP_MEMBER: SHAP_COLUMNS}


def _digest(contents: bytes) -> str:
    return sha256(contents).hexdigest()


def _provenance(reference: Reference) -> dict:
    source = reference.manifest["input"]
    return {
        "model_version": reference.model_version,
        "phase2_panel_sha256": source["feature_panel_sha256"],
        "phase2_matched_cohort_sha256": source["matched_cohort_sha256"],
        "phase3_row_export_sha256": reference.row_hashes,
    }


def _records(contents: bytes, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(contents), float_precision="round_trip")
    if frame.columns.tolist() != columns:
        raise ValueError("A public data table has an unexpected schema.")
    return frame


def _require_country_years(frame: pd.DataFrame) -> None:
    if (
        frame.duplicated(KEYS).any()
        or not all(pd.api.types.is_integer_dtype(frame[key]) for key in KEYS)
        or not frame["target"].isin([0, 1]).all()
    ):
        raise ValueError("Public data requires unique country-year keys and observed binary outcomes.")


def _validate_tables(data: dict[str, bytes], reference: Reference) -> ValidationRun:
    rows = _records(data[VIEW_MEMBER], VIEW_COLUMNS)
    outcomes = _records(data[HISTORY_MEMBER], PREDICTION_KEYS)
    _require_country_years(rows)
    _require_country_years(outcomes)
    bounds = reference.manifest["target_year_bounds"]
    first, last = bounds["validation"]
    observed_validation = outcomes["target_year"].between(first, last)
    eligible = reference.metrics["eligible_rows"]
    if (
        len(rows) != eligible["validation"]
        or not rows["target_year"].between(first, last).all()
        or not rows["origin_year"].eq(rows["target_year"] - 1).all()
        or rows["country_name"].isna().any()
        or int(observed_validation.sum()) != eligible["validation"]
        or len(outcomes) != eligible["train"] + eligible["validation"]
        or not (observed_validation | outcomes["target_year"].between(*bounds["train"])).all()
    ):
        raise ValueError("The public dashboard data differs from the verified cohort or target years.")
    _require_aligned(rows, outcomes.loc[observed_validation])

    rows["missing_inputs"] = rows["missing_inputs"].fillna("")
    scored = rows[RF].notna()
    if not scored.equals(rows[XGB].notna()) or not scored.equals(rows["missing_inputs"].eq("")):
        raise ValueError("Unscored cases must retain paired missing probabilities and a reason.")
    predictions = rows.loc[scored]
    validation = reference.metrics["validation"]
    if len(predictions) != validation["rows"] or int(predictions["target"].sum()) != validation["positives"]:
        raise ValueError("The scored rows differ from the verified Phase 3 validation cohort.")
    _require_probabilities(predictions[[RF, XGB]])

    if _digest(data[SHAP_MEMBER]) != reference.row_hashes[SHAP_MEMBER]:
        raise ValueError("The published explanations differ from the original XGBoost SHAP export.")
    local = _records(data[SHAP_MEMBER], SHAP_COLUMNS)
    require_xgboost_explanation(local, reference, predictions)
    return ValidationRun(rows, outcomes, local)


def load_bundle(directory: Path, reference: Reference) -> ValidationRun:
    """Verify the release manifest and archive before exposing any rows."""
    manifest = json.loads((directory / MANIFEST).read_bytes())
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or manifest.get("data_license") != DATA_LICENSE
        or manifest.get("source") != _provenance(reference)
        or not isinstance(manifest.get("members"), dict)
        or set(manifest["members"]) != set(MEMBERS)
    ):
        raise ValueError("Public bundle provenance does not match the verified model release.")
    contents = (directory / ARCHIVE).read_bytes()
    if _digest(contents) != manifest["archive_sha256"]:
        raise ValueError("The public archive failed SHA-256 verification.")
    with ZipFile(BytesIO(contents)) as archive:
        if sorted(archive.namelist()) != sorted(MEMBERS):
            raise ValueError("The public archive contains unexpected tables.")
        data = {name: archive.read(name) for name in MEMBERS}
    if any(_digest(body) != manifest["members"][name] for name, body in data.items()):
        raise ValueError("A public model output table failed SHA-256 verification.")
    return _validate_tables(data, reference)


def _csv(frame: pd.DataFrame, columns: list[str]) -> bytes:
    return frame[columns].to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")


def build_bundle(phase2_run: Path, phase3_run: Path, output: Path) -> None:
    """Export only display identifiers, observed labels, model predictions and XGBoost contributions."""
    reference = load_reference()
    release = load_validation(phase2_run, phase3_run, reference)
    if release.shap is None:
        raise ValueError("Deployment requires the verified row-level XGBoost SHAP export.")
    data = {
        VIEW_MEMBER: _csv(release.rows, VIEW_COLUMNS),
        HISTORY_MEMBER: _csv(release.outcomes, PREDICTION_KEYS),
        SHAP_MEMBER: (phase3_run / SHAP_MEMBER).read_bytes(),
    }
    _validate_tables(data, reference)
    packed = BytesIO()
    with ZipFile(packed, "w") as archive:
        for name, body in sorted(data.items()):
            member = ZipInfo(name)
            member.create_system = 3
            member.external_attr = 0o644 << 16
            archive.writestr(member, body, compress_type=ZIP_DEFLATED, compresslevel=9)
    contents = packed.getvalue()
    manifest = {
        "archive_sha256": _digest(contents),
        "data_license": DATA_LICENSE,
        "members": {name: _digest(body) for name, body in data.items()},
        "schema_version": 1,
        "source": _provenance(reference),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / ARCHIVE).write_bytes(contents)
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-run", type=Path, required=True)
    parser.add_argument("--phase3-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build_bundle(args.phase2_run, args.phase3_run, args.output_dir)


if __name__ == "__main__":
    main()
