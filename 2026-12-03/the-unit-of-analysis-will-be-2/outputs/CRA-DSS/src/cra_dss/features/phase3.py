"""Read and verify the Phase 2 country-year panel before fitting."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cra_dss.features.historical import FEATURE, TARGET
from cra_dss.features.phase2 import FEATURES, require_pretest_rows

_YEARS = ["origin_year", "feature_year", "indicator_year", "target_year"]
_COHORT_KEYS = ["split", "country_id", "origin_year", "target_year"]
PREDICTION_KEYS = ["country_id", "target_year", TARGET]


def read_phase2_run(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load a completed run and check its matched key digest and year assignments."""
    status = json.loads((path / "run-status.json").read_bytes())
    if status.get("status") != "completed" or status.get("stage") not in ("audit", "validation"):
        raise ValueError("Phase 3 requires a completed Phase 2 audit or validation run.")
    source_manifest = (path / "manifest.json").read_bytes()
    manifest = json.loads(source_manifest)
    panel_file = (path / "feature-panel.csv").read_bytes()
    panel = pd.read_csv(BytesIO(panel_file), float_precision="round_trip",
                        dtype={"eligible": "boolean", "matched": "boolean"})
    required = {"country_id", "country_name", "split", "eligible", "matched", FEATURE,
                TARGET, *_YEARS, *FEATURES}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Phase 2 feature panel is missing columns: {sorted(missing)}.")
    integer_keys = panel[["country_id", *_YEARS]]
    if integer_keys.isna().any().any() or not all(
        pd.api.types.is_integer_dtype(dtype) for dtype in integer_keys.dtypes
    ):
        raise ValueError("Country IDs and panel years must be observed integers.")
    require_pretest_rows(panel)
    if not panel["eligible"].fillna(False).all() or not panel[[FEATURE, TARGET]].isin([0, 1]).all().all():
        raise ValueError("The Phase 2 panel must contain eligible rows with binary UCDP lag and target.")
    external = panel[list(FEATURES)]
    if np.isinf(external.to_numpy(dtype=float)).any():
        raise ValueError("Phase 2 external features must be finite or missing.")
    if not external.notna().all(axis=1).astype("boolean").equals(panel["matched"]):
        raise ValueError("Phase 2 matched flags disagree with the observed predictors.")

    panel = panel.sort_values(["origin_year", "country_id"], ignore_index=True)
    keys = panel.loc[panel["matched"], _COHORT_KEYS]
    cohort_hash = sha256(keys.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    if cohort_hash != manifest.get("matched_cohort_sha256"):
        raise ValueError("The matched country-year keys do not reproduce the Phase 2 manifest.")
    return panel, {
        "feature_panel_sha256": sha256(panel_file).hexdigest(),
        "phase2_manifest_sha256": sha256(source_manifest).hexdigest(),
        "phase2_package_version": manifest["package_version"],
        "matched_cohort_sha256": cohort_hash,
        "crosswalk_sha256": manifest["crosswalk_sha256"],
        "ucdp_sources": manifest["ucdp_sources"],
        "indicator_sources": manifest["indicator_sources"],
    }
