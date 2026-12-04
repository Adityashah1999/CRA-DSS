"""Country-year mapping and calendar alignment tests on constructed fixtures."""

import unittest

import pandas as pd

from cra_dss.data.panel import build_activity, roster_audit
from cra_dss.features.historical import build_learning_panel, cohort_audit, validate_learning_panel


def roster(keys):
    frame = pd.DataFrame(keys, columns=["country_id", "year"])
    return frame.assign(country_name=frame["country_id"].astype(str), region="Fixture")


def conflicts(rows):
    return pd.DataFrame(rows, columns=["conflict_id", "year", "type_of_conflict", "gwno_loc"])


class ActivityPanelTests(unittest.TestCase):
    def test_interstate_attribution_collapses_multiple_conflicts_and_excludes_type_one(self):
        states = roster([(2, 2000), (20, 2000), (30, 2000)])
        events = conflicts([(1, 2000, 2, "2, 20"), (2, 2000, 3, "002"), (3, 2000, 1, "30")])
        result = build_activity(events, states)
        self.assertEqual(result.activity.set_index("country_id")["active"].to_dict(), {2: 1, 20: 1, 30: 0})
        self.assertEqual(result.mapping_audit["reason"].tolist(), ["extrasystemic_excluded"])
        self.assertTrue(result.unresolved_mappings.empty)

    def test_unresolved_locations_preserve_known_ones_and_withhold_zeros(self):
        states = roster([(2, 2000), (20, 2000), (2, 2001), (20, 2001)])
        events = conflicts([(1, 2000, 2, "2, 400"), (2, 2000, 3, ""), (3, 2000, 4, "unknown")])
        result = build_activity(events, states)
        active = result.activity.set_index(["country_id", "year"])["active"]
        self.assertEqual(active.loc[(2, 2000)], 1)
        self.assertTrue(pd.isna(active.loc[(20, 2000)]))
        self.assertEqual(active.loc[(20, 2001)], 0)
        self.assertEqual(
            result.unresolved_mappings["reason"].tolist(),
            ["unmatched_country_year", "missing_gwno_loc", "invalid_gwno_loc"],
        )

    def test_roster_audit_counts_internal_gaps_and_preserves_entry_and_exit(self):
        states = roster([(2, 1990), (2, 1992), (20, 1995)])
        audit = roster_audit(states).set_index("country_id")
        self.assertEqual(
            audit.loc[2, ["first_year", "last_year", "internal_gap_years"]].tolist(), [1990, 1992, 1]
        )
        self.assertEqual(audit.loc[20, "internal_gap_years"], 0)


class LearningPanelTests(unittest.TestCase):
    def test_gaps_are_missing_even_when_another_year_or_country_is_available(self):
        states = roster([(2, 1989), (2, 1990), (2, 1992), (2, 1993), (20, 1991)])
        activity = states.assign(active=pd.array([1, 0, 1, 1, 0], dtype="Int8"))
        panel = build_learning_panel(activity).set_index(["country_id", "origin_year"])
        self.assertEqual(panel.loc[(2, 1990), "lag_activity"], 1)
        self.assertTrue(pd.isna(panel.loc[(2, 1990), "target"]))
        self.assertEqual(panel.loc[(2, 1990), "target_missing_reason"], "country_year_absent")
        self.assertTrue(pd.isna(panel.loc[(2, 1992), "lag_activity"]))
        self.assertEqual(panel.loc[(2, 1992), "target"], 1)
        self.assertFalse(panel.loc[(2, 1992), "eligible"])

    def test_last_origin_is_missing_next_year_and_buffer_has_no_split(self):
        states = roster([(2, year) for year in [2011, 2012, 2013, 2023, 2024, 2025]])
        activity = states.assign(active=pd.array([0, 1, 0, 1, 0, 1], dtype="Int8"))
        panel = build_learning_panel(activity).set_index("origin_year")
        self.assertEqual(panel.loc[2012, "split_exclusion_reason"], "publication_buffer")
        self.assertFalse(panel.loc[2012, "eligible"])
        self.assertEqual(panel.loc[2024, "split"], "test")
        self.assertTrue(panel.loc[2024, "eligible"])
        self.assertTrue(pd.isna(panel.loc[2025, "target"]))
        self.assertEqual(panel.loc[2025, "target_missing_reason"], "outside_release")
        self.assertFalse(panel.loc[2025, "eligible"])
        summary = cohort_audit(panel.reset_index()).set_index("origin_year")
        self.assertEqual(summary.loc[2025, "target_outside_release"], 1)
        self.assertEqual(summary.loc[2025, "eligible_rows"], 0)

    def test_validate_catches_contemporaneous_features_and_shifted_split(self):
        states = roster([(2, year) for year in [2019, 2020, 2021]])
        activity = states.assign(active=pd.array([0, 1, 0], dtype="Int8"))
        panel = build_learning_panel(activity)
        validate_learning_panel(panel)
        with self.assertRaisesRegex(ValueError, "exactly t-1 and t\\+1"):
            validate_learning_panel(panel.assign(feature_year=panel["origin_year"]))
        wrong = panel.copy()
        wrong.loc[wrong["target_year"].eq(2020), "split"] = "train"
        with self.assertRaisesRegex(ValueError, "split assignments"):
            validate_learning_panel(wrong)
