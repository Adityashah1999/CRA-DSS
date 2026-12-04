"""Check time screening and paired comparisons on small synthetic inputs."""

from datetime import date
import unittest

import pandas as pd

from cra_dss.dashboard.artifacts import RF, XGB
from cra_dss.research.gdelt_audit import before_origin, coverage, scan_archive
from cra_dss.research.uncertainty import intervals


def event(*, occurred=b"20141101", added=b"20141101", fips=b"GH", geo=b"1",
          url=b"https://example.org/article", tone=b"-2.5"):
    fields = [b""] * 58
    fields[1], fields[34], fields[49] = occurred, tone, geo
    fields[51], fields[56], fields[57] = fips, added, url
    return b"\t".join(fields) + b"\n"


class GdeltAuditTests(unittest.TestCase):
    def test_requires_both_date_fields_and_counts_duplicate_urls_once(self):
        lines = [
            event(), event(tone=b"3"),
            event(added=b"20141108"),
            event(occurred=b"20141031"),
            event(occurred=b"20141102"),
            event(url=b"BBC Monitoring"),
            event(tone=b"nan"), event(tone=b"101"),
            event(geo=b"0"), event(fips=b"US"), b"broken row\n",
        ]
        urls, audit = scan_archive(lines, date(2014, 11, 1), {b"GH": "GHA"})
        self.assertEqual(urls, {"GHA": {b"https://example.org/article"}})
        self.assertEqual(audit["qualifying_event_rows"], 2)
        self.assertEqual(audit["ingestion_day_mismatch"], 1)
        self.assertEqual(audit["event_date_outside_window"], 2)
        self.assertEqual(audit["invalid_tone"], 2)
        self.assertEqual(sum(v for key, v in audit.items() if key != "total_rows"), audit["total_rows"])

    def test_ingestion_date_does_not_override_a_late_or_missing_archive_header(self):
        self.assertFalse(before_origin("Sat, 15 Feb 2014 03:21:16 GMT", 2013))
        self.assertFalse(before_origin(None, 2013))
        self.assertFalse(before_origin("not a date", 2013))
        self.assertTrue(before_origin("Sun, 02 Nov 2014 07:00:00 GMT", 2014))

    def test_late_week_preserves_candidate_coverage_and_blocks_usable_rows(self):
        rows = pd.DataFrame([
            {"origin_year": 2013, "region": "Africa", "matched": True, "wb_code": "GHA", "target": 1},
            {"origin_year": 2013, "region": "Africa", "matched": True, "wb_code": "SEN", "target": 0},
            {"origin_year": 2013, "region": "Africa", "matched": False, "wb_code": "KEN", "target": 0},
        ])
        row = coverage(rows, {(2013, "GHA"): 5, (2013, "SEN"): 4}, {"GHA", "SEN"}, {2013: False}).iloc[0]
        self.assertEqual(row["eligible_rows"], 3)
        self.assertEqual(row["phase2_matched_rows"], 2)
        self.assertEqual(row["matched_rows_with_five_urls"], 1)
        self.assertEqual(row["publication_screened_rows"], 0)


class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            {"country_id": country, "target_year": year, "target": country % 2,
             RF: 0.1 + country / 10, XGB: 0.1 + country / 10}
            for country in range(1, 7) for year in [2014, 2015]
        ])

    def test_identical_forecasts_have_zero_paired_differences(self):
        result = intervals(self.rows, replicates=70, seed=3)
        self.assertEqual(result["country_clusters"], 6)
        for metric in result["difference_rf_minus_xgb"].values():
            self.assertEqual(metric["point"], 0)
            self.assertEqual(metric["percentile_interval_95"], [0, 0])

    def test_resampling_is_reproducible_on_reordered_rows(self):
        self.rows.loc[self.rows["country_id"].eq(1), RF] = 0.9
        self.assertEqual(intervals(self.rows, replicates=70),
                         intervals(self.rows.iloc[::-1], replicates=70))

    def test_rejects_unpaired_forecasts_and_years_outside_the_validation_block(self):
        unpaired = self.rows.copy()
        unpaired.loc[0, XGB] = None
        with self.assertRaisesRegex(ValueError, "same observed prediction rows"):
            intervals(unpaired)
        self.rows.loc[0, "target_year"] = 2020
        with self.assertRaisesRegex(ValueError, "original validation period"):
            intervals(self.rows)


if __name__ == "__main__":
    unittest.main()
