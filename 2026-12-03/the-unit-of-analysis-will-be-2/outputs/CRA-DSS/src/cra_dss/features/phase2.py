"""Build and audit the pre-test, exact-year Phase 2 feature panel."""

from pathlib import Path

import numpy as np
import pandas as pd

from cra_dss.data.indicators import VDEM_FEATURES, VDEM_FIRST_PUBLIC, VDEM_RELEASE, WB_FEATURES, IndicatorInputs
from cra_dss.evaluation.splits import split_for_target_year
from cra_dss.features.historical import FEATURE, TARGET

CROSSWALK_PATH = Path(__file__).parents[1] / "data" / "phase2_crosswalk.csv"
FEATURES = WB_FEATURES + VDEM_FEATURES
EXTERNAL_YEAR_OFFSET = -2
SPLITS = ("train", "validation")
_KEYS = ["country_id", "origin_year"]
_CODES = ["wb_code", "vdem_code"]
REASONS = ("outside_roster", "unmapped", "provider_row_absent", "provider_value_missing")


def read_crosswalk(path: Path = CROSSWALK_PATH) -> pd.DataFrame:
    table = pd.read_csv(path, dtype={code: "string" for code in _CODES})
    required = {"country_id", "first_year", "last_year", *_CODES}
    if not required.issubset(table.columns) or table.empty:
        raise ValueError("Crosswalk requires country IDs, start and end years, and both provider codes.")
    for col in ("country_id", "first_year", "last_year"):
        if not pd.api.types.is_integer_dtype(table[col]) or (table[col] <= 0).any():
            raise ValueError(f"Crosswalk {col} must contain positive integers.")
    table = table.sort_values(["country_id", "first_year"], ignore_index=True)
    prior_end = table.groupby("country_id")["last_year"].shift()
    if table["first_year"].le(prior_end).any() or table["first_year"].gt(table["last_year"]).any():
        raise ValueError("Crosswalk country-year intervals must be non-overlapping and increasing.")
    for code in _CODES:
        if not table[code].dropna().str.fullmatch(r"[A-Z0-9]{3}").all():
            raise ValueError(f"Crosswalk contains invalid {code} identifiers.")
    return table


def require_pretest_rows(rows: pd.DataFrame) -> None:
    """Check the original year assignment and enforce the Phase 2 holdout boundary."""
    expected = rows["target_year"].map(split_for_target_year).astype("string")
    if rows.empty or not expected.isin(SPLITS).all() or not expected.equals(rows["split"].astype("string")):
        raise ValueError("Phase 2 takes only the predefined train and validation years.")
    if rows.duplicated(_KEYS).any() or not rows["target_year"].eq(rows["origin_year"] + 1).all():
        raise ValueError("Phase 2 requires unique country-origins with outcomes at t+1.")
    if not rows["feature_year"].eq(rows["origin_year"] - 1).all():
        raise ValueError("The UCDP lag must come from exactly t-1.")
    if "indicator_year" in rows and not rows["indicator_year"].eq(
        rows["origin_year"] + EXTERNAL_YEAR_OFFSET
    ).all():
        raise ValueError("World Bank and V-Dem features must come from exactly t-2.")


def _join_codes(panel: pd.DataFrame, crosswalk: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    candidates = panel[[*_KEYS, "indicator_year"]].merge(
        crosswalk, on="country_id", how="left", validate="many_to_many"
    )
    effective = candidates["indicator_year"].between(candidates["first_year"], candidates["last_year"])
    codes = candidates.loc[effective, [*_KEYS, *_CODES]]
    panel = panel.merge(codes, on=_KEYS, how="left", validate="one_to_one")
    roster_keys = pd.MultiIndex.from_frame(roster[["country_id", "year"]])
    lookup = pd.MultiIndex.from_frame(panel[["country_id", "indicator_year"]])
    panel["indicator_year_in_roster"] = lookup.isin(roster_keys)
    panel.loc[~panel["indicator_year_in_roster"], _CODES] = pd.NA
    for code in _CODES:
        keys = panel.loc[panel[code].notna(), [code, "indicator_year"]]
        if keys.duplicated().any():
            raise ValueError(f"A {code} observation would be assigned to more than one state-year.")
    return panel


def join_indicators(panel: pd.DataFrame, roster: pd.DataFrame, inputs: IndicatorInputs,
                    crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Join the exact indicator year and assign the original availability reasons."""
    panel = _join_codes(panel, crosswalk, roster)
    panel = panel.merge(inputs.wdi, on=["wb_code", "indicator_year"], how="left",
                        validate="many_to_one")
    panel = panel.merge(inputs.vdem, on=["vdem_code", "indicator_year"], how="left",
                        validate="many_to_one", indicator="vdem_match")
    for feature in FEATURES:
        wb = feature in WB_FEATURES
        mapped = panel["wb_code" if wb else "vdem_code"].notna()
        provider_row = panel[feature+"_reported"].eq(True) if wb else panel["vdem_match"].eq("both")
        panel[feature+"_status"] = np.select(
            [~panel["indicator_year_in_roster"], ~mapped, ~provider_row, panel[feature].isna()],
            REASONS, default="observed",
        )
    return panel


def build_feature_panel(rows: pd.DataFrame, roster: pd.DataFrame, inputs: IndicatorInputs,
                        crosswalk: pd.DataFrame) -> pd.DataFrame:
    require_pretest_rows(rows)
    if not rows[[FEATURE, TARGET]].isin([0, 1]).all().all():
        raise ValueError("The Phase 2 denominator must have observed Phase 1 outcomes and lags.")
    panel = rows.assign(indicator_year=rows["origin_year"] + EXTERNAL_YEAR_OFFSET)
    panel = join_indicators(panel, roster, inputs, crosswalk)
    for feature in WB_FEATURES:
        archive_status = []
        for origin, code in panel[["origin_year", "wb_code"]].itertuples(index=False, name=None):
            checked = inputs.archived_wdi.get((origin, feature))
            if pd.isna(code):
                archive_status.append("not_mapped")
            elif checked is None:
                archive_status.append("edition_unchecked")
            else:
                archive_status.append("observed" if code in checked else "value_absent")
        panel[feature+"_archived_status"] = archive_status
    panel["wdi_snapshot_by_origin"] = panel["origin_year"].ge(inputs.wdi_release.year)
    panel["vdem_snapshot_by_origin"] = panel["origin_year"].ge(VDEM_RELEASE.year)
    panel["prior_to_public_vdem"] = panel["origin_year"].lt(VDEM_FIRST_PUBLIC.year)
    panel["matched"] = panel[list(FEATURES)].notna().all(axis=1)
    require_pretest_rows(panel)
    return panel.sort_values(["origin_year", "country_id"], ignore_index=True)


def feature_availability(panel: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Aggregate availability over the eligible Phase 1 denominator."""
    audit = panel[groups].copy()
    audit["phase1_eligible"] = 1
    audit["phase1_positives"] = panel[TARGET]
    audit["wdi_complete"] = panel[list(WB_FEATURES)].notna().all(axis=1)
    audit["vdem_complete"] = panel[list(VDEM_FEATURES)].notna().all(axis=1)
    audit["matched"] = panel["matched"]
    audit["matched_positives"] = panel[TARGET].where(panel["matched"], 0)
    for field in ("wdi_snapshot_by_origin", "vdem_snapshot_by_origin", "prior_to_public_vdem"):
        audit[field] = panel[field]
    for feature in FEATURES:
        for status in ("observed", *REASONS):
            audit[f"{feature}_{status}"] = panel[feature+"_status"].eq(status)
    for feature in WB_FEATURES:
        for status in ("observed", "value_absent", "edition_unchecked", "not_mapped"):
            audit[f"{feature}_archive_{status}"] = panel[feature+"_archived_status"].eq(status)
    return audit.groupby(groups, dropna=False, as_index=False).sum()
