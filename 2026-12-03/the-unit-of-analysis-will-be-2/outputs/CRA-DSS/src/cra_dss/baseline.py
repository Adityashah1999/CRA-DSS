"""Run the fixed-vintage CRA-DSS baseline from the verified UCDP archives."""

import argparse
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import sys

import pandas as pd

from cra_dss import __version__
from cra_dss.data.panel import build_activity, roster_audit
from cra_dss.data.ucdp import FIRST_ROSTER_YEAR, LAST_ROSTER_YEAR, UcdpDataError, load_ucdp
from cra_dss.evaluation.metrics import class_support, score_holdout
from cra_dss.evaluation.splits import RELEASE_BUFFER_TARGET_YEARS, target_year_bounds
from cra_dss.features.historical import (
    FEATURE,
    build_learning_panel,
    cohort_audit,
    validate_learning_panel,
)
from cra_dss.models.baseline import MODEL_OPTIONS, fit_baselines

_STAGES = ("audit", "validation", "test")


def _write_json(path: Path, value: dict) -> None:
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.17g")


def _source_digest() -> str:
    root = Path(__file__).parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _write_environment(out: Path) -> None:
    tooling = {"cra-dss", "pip", "setuptools", "wheel"}
    pinned = sorted(
        {
            f"{distribution.metadata['Name']}=={distribution.version}"
            for distribution in distributions()
            if distribution.metadata["Name"].lower().replace("_", "-") not in tooling
        },
        key=str.casefold,
    )
    (out / "requirements-resolved.txt").write_text(
        "\n".join(pinned) + "\n", encoding="utf-8", newline="\n"
    )


def _run_evaluation(panel: pd.DataFrame, out: Path, through: str) -> None:
    eligible = panel.loc[panel["eligible"]]
    training = eligible.loc[eligible["split"].eq("train")]
    fitted = fit_baselines(training)
    _write_json(
        out / "model.json",
        {
            "feature": FEATURE,
            "parameters": MODEL_OPTIONS,
            "intercept": float(fitted.logistic.intercept_[0]),
            "coefficient": float(fitted.logistic.coef_[0, 0]),
            "iterations": int(fitted.logistic.n_iter_[0]),
            "training_prevalence": fitted.prevalence,
        },
    )
    metrics = {"train": class_support(training)}
    validation = eligible.loc[eligible["split"].eq("validation")]
    predictions, metrics["validation"] = score_holdout(fitted, validation, "validation")
    if through == "test":
        test = eligible.loc[eligible["split"].eq("test")]
        test_predictions, metrics["test"] = score_holdout(fitted, test, "test")
        predictions = pd.concat([predictions, test_predictions], ignore_index=True)
    _write_csv(out / "held-out-predictions.csv", predictions)
    _write_json(out / "metrics.json", metrics)


def run(raw_dir: Path, out: Path, through: str = "test") -> None:
    """Write one auditable run into a new directory."""
    if through not in _STAGES:
        raise ValueError(f"Unrecognised run stage {through}.")
    out.mkdir(parents=True, exist_ok=False)
    status = out / "run-status.json"
    _write_json(status, {"status": "running", "through": through})
    try:
        inputs = load_ucdp(raw_dir)
        activity = build_activity(inputs.conflicts, inputs.roster)
        _write_csv(out / "mapping-audit.csv", activity.mapping_audit)
        membership = roster_audit(inputs.roster)
        _write_csv(out / "roster-audit.csv", membership)

        panel = build_learning_panel(activity.activity)
        validate_learning_panel(panel)
        _write_csv(out / "cohort-audit.csv", cohort_audit(panel))
        _write_environment(out)
        mapping_counts = activity.mapping_audit["reason"].value_counts()
        study_conflicts = inputs.conflicts["year"].between(FIRST_ROSTER_YEAR, LAST_ROSTER_YEAR)
        _write_json(
            out / "manifest.json",
            {
                "analysis": "fixed-vintage retrospective",
                "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "package_version": __version__,
                "source_sha256": _source_digest(),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "sources": inputs.sources,
                "target_year_bounds": target_year_bounds(),
                "release_buffer_target_years": RELEASE_BUFFER_TARGET_YEARS,
                "feature_year_offset": -1,
                "target_year_offset": 1,
                "predictors": [FEATURE],
                "data_checks": {
                    "conflict_years_in_roster_window": int(study_conflicts.sum()),
                    "roster_states": int(inputs.roster["country_id"].nunique()),
                    "roster_country_years": len(inputs.roster),
                    "roster_internal_gap_years": int(membership["internal_gap_years"].sum()),
                    "missing_location_rows": int(mapping_counts.get("missing_gwno_loc", 0)),
                    "invalid_location_tokens": int(mapping_counts.get("invalid_gwno_loc", 0)),
                    "unmatched_country_year_tokens": int(mapping_counts.get("unmatched_country_year", 0)),
                    "extrasystemic_rows_excluded": int(mapping_counts.get("extrasystemic_excluded", 0)),
                    "unknown_activity_country_years": int(activity.activity["active"].isna().sum()),
                },
            },
        )
        if not activity.unresolved_mappings.empty:
            raise UcdpDataError(
                f"Found {len(activity.unresolved_mappings)} unresolved conflict locations. "
                "See mapping-audit.csv. Evaluation requires resolution."
            )
        if through == "test":
            _write_csv(out / "country-year-panel.csv", panel)
        if through != "audit":
            _run_evaluation(panel, out, through)
    except Exception as error:
        _write_json(status, {"status": "failed", "through": through, "error": str(error)})
        raise
    _write_json(status, {"status": "completed", "through": through})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="UCDP v26.1 ZIP directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory")
    parser.add_argument("--through", choices=_STAGES, default="test", help="Last stage to execute")
    args = parser.parse_args()
    try:
        run(args.raw_dir, args.output_dir, args.through)
    except FileExistsError:
        print(f"Choose a new run directory. {args.output_dir} already exists.", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Completed {args.through} stage. Outputs in {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
