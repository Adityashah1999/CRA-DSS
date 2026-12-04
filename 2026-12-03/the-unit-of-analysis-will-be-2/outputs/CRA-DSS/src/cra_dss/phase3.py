"""Run the matched XGBoost comparison, calibration diagnostics and SHAP analysis."""

import argparse
from datetime import UTC, datetime
from pathlib import Path
import platform
import sys

from cra_dss import __version__
from cra_dss.baseline import _source_digest, _write_csv, _write_environment, _write_json
from cra_dss.evaluation.calibration import BIN_EDGES
from cra_dss.evaluation.phase3_figures import write_figures
from cra_dss.evaluation.splits import target_year_bounds
from cra_dss.explainability.phase3 import LOCAL_PERCENTILES, explain_primary
from cra_dss.features.phase3 import read_phase2_run
from cra_dss.models.baseline import MODEL_OPTIONS
from cra_dss.models.phase2 import FEATURE_GROUPS, FOREST_OPTIONS
from cra_dss.models.phase3 import FOLDS, GRID, PRIMARY_GROUP, XGB_OPTIONS, compare_models


def run_phase3(phase2_run: Path, output_dir: Path) -> None:
    """Score original validation years only and write a new run directory."""
    output_dir.mkdir(parents=True, exist_ok=False)
    status = output_dir / "run-status.json"
    _write_json(status, {"status": "running", "stage": "validation"})
    try:
        panel, provenance = read_phase2_run(phase2_run)
        metrics, predictions, tuning, calibration, primary_model = compare_models(panel)
        validation = panel.loc[panel["matched"] & panel["split"].eq("validation")]
        shap_rows, shap_global, shap_local, shap_checks = explain_primary(
            primary_model, validation, predictions
        )

        _write_json(output_dir / "metrics.json", metrics)
        _write_json(output_dir / "shap-checks.json", shap_checks)
        frames = {
            "tuning": tuning, "calibration": calibration,
            "validation-predictions": predictions, "shap-values": shap_rows,
            "shap-global": shap_global, "shap-local": shap_local,
        }
        for name, frame in frames.items():
            _write_csv(output_dir / f"{name}.csv", frame)
        write_figures(output_dir / "figures", predictions, metrics, calibration, shap_global, shap_local)
        _write_environment(output_dir)
        _write_json(output_dir / "manifest.json", {
            "analysis": "fixed-vintage retrospective chronological validation",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "package_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "source_sha256": _source_digest(),
            "input": provenance,
            "target_year_bounds": {split: target_year_bounds()[split] for split in ("train", "validation")},
            "year_offsets_from_origin": {"target": 1, "ucdp_lag": -1, "external": -2},
            "feature_groups": FEATURE_GROUPS,
            "logistic_regression": MODEL_OPTIONS,
            "random_forest": FOREST_OPTIONS,
            "xgboost": {
                "options": XGB_OPTIONS, "grid": GRID, "tuning_feature_group": PRIMARY_GROUP,
                "folds": [
                    {"fit_through_target_year": fit_end, "score_target_year_bounds": [start, end]}
                    for fit_end, start, end in FOLDS
                ],
                "selection_rule": "largest mean fold AP, smallest mean fold Brier, declared grid order",
                "selected_parameters": metrics["xgboost_selection"]["parameters"],
            },
            "calibration_bin_edges": BIN_EDGES.tolist(),
            "local_risk_percentiles": LOCAL_PERCENTILES,
        })
    except Exception as error:
        _write_json(status, {"status": "failed", "stage": "validation", "error": str(error)})
        raise
    _write_json(status, {"status": "completed", "stage": "validation"})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-run", type=Path, required=True, help="Completed Phase 2 run directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New Phase 3 run directory.")
    args = parser.parse_args()
    try:
        run_phase3(args.phase2_run, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"Completed Phase 3 chronological validation. Outputs in {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
