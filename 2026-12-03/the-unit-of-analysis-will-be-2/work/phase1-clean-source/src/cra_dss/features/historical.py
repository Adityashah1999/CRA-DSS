"""Build features and targets by exact calendar-year joins."""

import pandas as pd

from cra_dss.data.ucdp import FIRST_ROSTER_YEAR, LAST_ROSTER_YEAR
from cra_dss.evaluation.splits import RELEASE_BUFFER_TARGET_YEARS, split_for_target_year

FEATURE = "lag_activity"
TARGET = "target"
_MISSING_REASONS = ("outside_release", "country_year_absent", "unresolved_mapping")


def _join_activity(
    panel: pd.DataFrame, activity: pd.DataFrame, year_column: str, value_column: str
) -> pd.DataFrame:
    side = activity[["country_id", "year", "active"]].rename(
        columns={"year": year_column, "active": value_column}
    )
    return panel.merge(
        side, on=["country_id", year_column], how="left", validate="one_to_one", indicator=True
    )


def _missing_reason(panel: pd.DataFrame, year_column: str, value_column: str) -> pd.Series:
    reason = pd.Series(pd.NA, index=panel.index, dtype="string")
    covered = panel[year_column].between(FIRST_ROSTER_YEAR, LAST_ROSTER_YEAR)
    matched = panel["_merge"].eq("both")
    reason.loc[~covered] = "outside_release"
    reason.loc[covered & ~matched] = "country_year_absent"
    reason.loc[matched & panel[value_column].isna()] = "unresolved_mapping"
    return reason


def build_learning_panel(activity: pd.DataFrame) -> pd.DataFrame:
    """Keep each roster origin and record why any row cannot be used."""
    panel = activity[["country_id", "country_name", "region", "year"]].rename(
        columns={"year": "origin_year"}
    )
    panel["feature_year"] = panel["origin_year"] - 1
    panel["target_year"] = panel["origin_year"] + 1
    panel = _join_activity(panel, activity, "feature_year", FEATURE)
    panel["lag_missing_reason"] = _missing_reason(panel, "feature_year", FEATURE)
    panel = _join_activity(panel.drop(columns="_merge"), activity, "target_year", TARGET)
    panel["target_missing_reason"] = _missing_reason(panel, "target_year", TARGET)
    panel = panel.drop(columns="_merge")
    panel["split"] = panel["target_year"].map(split_for_target_year).astype("string")
    panel["split_exclusion_reason"] = pd.Series(pd.NA, index=panel.index, dtype="string")
    panel.loc[panel["split"].isna(), "split_exclusion_reason"] = "outside_split_windows"
    buffer = panel["target_year"].isin(RELEASE_BUFFER_TARGET_YEARS)
    panel.loc[buffer, "split_exclusion_reason"] = "publication_buffer"
    panel["eligible"] = panel[["split", FEATURE, TARGET]].notna().all(axis=1)
    return panel.sort_values(["origin_year", "country_id"], ignore_index=True)


def validate_learning_panel(panel: pd.DataFrame) -> None:
    """Reject inconsistent chronology, cohort membership or binary values."""
    if panel.duplicated(["country_id", "origin_year"]).any():
        raise ValueError("Learning panel contains duplicate country-origin-year keys.")
    if (
        panel[["origin_year", "feature_year", "target_year"]].isna().any().any()
        or not panel["feature_year"].eq(panel["origin_year"] - 1).all()
        or not panel["target_year"].eq(panel["origin_year"] + 1).all()
    ):
        raise ValueError("Feature and outcome must come from exactly t-1 and t+1.")
    expected_split = panel["target_year"].map(split_for_target_year).astype("string")
    if not expected_split.equals(panel["split"]):
        raise ValueError("Learning panel split assignments disagree with the target-year policy.")
    for column in (FEATURE, TARGET):
        if not panel[column].dropna().isin([0, 1]).all():
            raise ValueError(f"{column} contains non-binary values.")
    expected_eligible = panel[["split", FEATURE, TARGET]].notna().all(axis=1)
    if not expected_eligible.equals(panel["eligible"]):
        raise ValueError("Learning panel eligibility disagrees with split or activity availability.")


def cohort_audit(panel: pd.DataFrame) -> pd.DataFrame:
    """Count origin rows, eligible rows and overlapping exclusion reasons by region and year."""
    audit = panel[["origin_year", "target_year", "region", "split"]].copy()
    audit["origin_rows"] = 1
    audit["eligible_rows"] = panel["eligible"]
    for side in ("lag", "target"):
        for reason in _MISSING_REASONS:
            audit[f"{side}_{reason}"] = panel[f"{side}_missing_reason"].eq(reason).fillna(False)
    for reason in ("publication_buffer", "outside_split_windows"):
        audit[reason] = panel["split_exclusion_reason"].eq(reason).fillna(False)
    keys = ["origin_year", "target_year", "region", "split"]
    return audit.groupby(keys, dropna=False, as_index=False).sum()
