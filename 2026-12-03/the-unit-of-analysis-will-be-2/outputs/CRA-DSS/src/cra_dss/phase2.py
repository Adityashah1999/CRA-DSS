"""Run CRA-DSS Phase 2 on the original pre-test chronological blocks."""

import argparse
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
import platform
import sys
from zipfile import BadZipFile

from cra_dss import __version__
from cra_dss.baseline import _source_digest, _write_csv, _write_environment, _write_json
from cra_dss.data.indicators import VDEM_RELEASE, download_indicators, load_indicators
from cra_dss.data.panel import build_activity
from cra_dss.data.ucdp import load_ucdp
from cra_dss.evaluation.splits import target_year_bounds
from cra_dss.features.historical import build_learning_panel
from cra_dss.features.phase2 import (
    CROSSWALK_PATH, EXTERNAL_YEAR_OFFSET, SPLITS, build_feature_panel, feature_availability,
    read_crosswalk,
)
from cra_dss.models.baseline import MODEL_OPTIONS
from cra_dss.models.phase2 import FEATURE_GROUPS, FOREST_OPTIONS, LEARNERS, evaluate


def run_phase2(raw_dir: Path, output_dir: Path, *, download: bool = False,
               audit_only: bool = False, learner: str | None = None) -> None:
    """Save a new run. The Phase 2 runner has no test-stage scoring path."""
    if learner is not None and (audit_only or learner not in LEARNERS):
        raise ValueError("Learner selection requires a supported learner and a scoring run.")
    learners = LEARNERS if learner is None else (learner,)
    output_dir.mkdir(parents=True, exist_ok=False)
    status = output_dir / "run-status.json"
    stage = "audit" if audit_only else "validation"
    _write_json(status, {"status": "running", "stage": stage})
    try:
        inputs_dir = raw_dir / "phase2"
        download_errors = download_indicators(inputs_dir) if download else []
        phase1 = load_ucdp(raw_dir)
        membership = build_activity(phase1.conflicts, phase1.roster)
        if not membership.unresolved_mappings.empty:
            raise ValueError("Resolve all UCDP location issues before running Phase 2.")
        indicators = load_indicators(inputs_dir)
        last_outcome = target_year_bounds()["validation"][1]
        history = membership.activity.loc[membership.activity["year"].le(last_outcome)]
        panel = build_learning_panel(history)
        phase1_eligible = panel.loc[panel["eligible"] & panel["split"].isin(SPLITS)]
        feature_panel = build_feature_panel(phase1_eligible, phase1.roster, indicators, read_crosswalk())

        _write_csv(output_dir/"feature-panel.csv", feature_panel)
        _write_csv(output_dir/"availability-by-year.csv",
                   feature_availability(feature_panel, ["split", "target_year"]))
        _write_csv(output_dir/"availability-by-region.csv",
                   feature_availability(feature_panel, ["split", "region"]))
        _write_environment(output_dir)
        with CROSSWALK_PATH.open("rb") as handle:
            crosswalk_sha = file_digest(handle, "sha256").hexdigest()
        keys = feature_panel.loc[
            feature_panel["matched"], ["split", "country_id", "origin_year", "target_year"]
        ]
        cohort_sha = sha256(keys.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
        _write_json(output_dir/"manifest.json", {
            "analysis": "fixed-vintage retrospective chronological validation",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "package_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "source_sha256": _source_digest(),
            "target_year_bounds": {split: target_year_bounds()[split] for split in SPLITS},
            "ucdp_lag_year_offset": -1,
            "indicator_year_offset": EXTERNAL_YEAR_OFFSET,
            "target_year_offset": 1,
            "ucdp_sources": phase1.sources,
            "indicator_sources": indicators.sources,
            "vdem_download_last_modified": VDEM_RELEASE.isoformat(),
            "crosswalk_sha256": crosswalk_sha,
            "optional_download_errors": download_errors,
            "feature_groups": FEATURE_GROUPS,
            "learners": [] if audit_only else learners,
            "matched_cohort_sha256": cohort_sha,
            "logistic_regression": MODEL_OPTIONS,
            "random_forest": FOREST_OPTIONS,
            "cohort": "Phase 1 eligible, with all four external predictors observed for fitting and scoring",
        })
        if not audit_only:
            metrics, predictions = evaluate(feature_panel, learner=learner)
            _write_json(output_dir/"metrics.json", metrics)
            _write_csv(output_dir/"validation-predictions.csv", predictions)
    except Exception as error:
        _write_json(status, {"status": "failed", "stage": stage, "error": str(error)})
        raise
    _write_json(status, {"status": "completed", "stage": stage})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory.")
    parser.add_argument("--download-indicators", action="store_true",
                        help="Download absent World Bank and V-Dem inputs from their providers.")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--audit-only", action="store_true", help="Write coverage outputs without fitting.")
    stages.add_argument("--learner", choices=LEARNERS, help="Score one learner. The default scores both.")
    args = parser.parse_args()
    try:
        run_phase2(args.raw_dir, args.output_dir, download=args.download_indicators,
                   audit_only=args.audit_only, learner=args.learner)
    except (ValueError, OSError, BadZipFile, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"Completed Phase 2. Outputs in {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
