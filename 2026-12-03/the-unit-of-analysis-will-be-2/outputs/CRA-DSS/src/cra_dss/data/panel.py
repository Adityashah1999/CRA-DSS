"""Map qualifying ACD conflict-years to covered Gleditsch and Ward state-years."""

import re
from dataclasses import dataclass

import pandas as pd

from cra_dss.data.ucdp import FIRST_ROSTER_YEAR, LAST_ROSTER_YEAR

_CODE = re.compile(r"[0-9]{1,3}")
_KEYS = ["country_id", "year"]
_ISSUE_COLUMNS = ["year", "conflict_id", "type_of_conflict", "gwno_loc", "country_token", "reason"]


@dataclass(frozen=True)
class ActivityPanel:
    activity: pd.DataFrame
    mapping_audit: pd.DataFrame

    @property
    def unresolved_mappings(self) -> pd.DataFrame:
        return self.mapping_audit.loc[self.mapping_audit["reason"] != "extrasystemic_excluded"]


def build_activity(conflicts: pd.DataFrame, roster: pd.DataFrame) -> ActivityPanel:
    """Mark country-year occurrence and retain uncertainty from unresolved locations."""
    roster_keys = set(roster[_KEYS].itertuples(index=False, name=None))
    study_conflicts = conflicts.loc[conflicts["year"].between(FIRST_ROSTER_YEAR, LAST_ROSTER_YEAR)]
    positives = set()
    issues = []
    uncertain_years = set()

    for row in study_conflicts.sort_values(["year", "conflict_id"]).itertuples(index=False):
        location = row.gwno_loc
        identity = (row.year, row.conflict_id, row.type_of_conflict, location)
        if row.type_of_conflict == 1:
            issues.append((*identity, "", "extrasystemic_excluded"))
            continue
        if not location:
            issues.append((*identity, "", "missing_gwno_loc"))
            uncertain_years.add(row.year)
            continue
        for token in dict.fromkeys(part.strip() for part in location.split(",")):
            if not _CODE.fullmatch(token) or int(token) == 0:
                issues.append((*identity, token, "invalid_gwno_loc"))
                uncertain_years.add(row.year)
                continue
            key = (int(token), row.year)
            if key in roster_keys:
                positives.add(key)
            else:
                issues.append((*identity, token, "unmatched_country_year"))
                uncertain_years.add(row.year)

    activity = roster.sort_values(_KEYS, ignore_index=True).copy()
    is_positive = pd.MultiIndex.from_frame(activity[_KEYS]).isin(positives)
    activity["active"] = pd.array(is_positive.astype(int), dtype="Int8")
    uncertain = activity["year"].isin(uncertain_years) & ~is_positive
    activity.loc[uncertain, "active"] = pd.NA
    return ActivityPanel(activity, pd.DataFrame(issues, columns=_ISSUE_COLUMNS))


def roster_audit(roster: pd.DataFrame) -> pd.DataFrame:
    """Report observed entries, exits and internal gaps for each roster code."""
    summary = (
        roster.sort_values("year")
        .groupby("country_id", as_index=False)
        .agg(
            country_name=("country_name", "last"),
            first_year=("year", "min"),
            last_year=("year", "max"),
            roster_years=("year", "size"),
        )
    )
    summary["internal_gap_years"] = (
        summary["last_year"] - summary["first_year"] + 1 - summary["roster_years"]
    )
    return summary
