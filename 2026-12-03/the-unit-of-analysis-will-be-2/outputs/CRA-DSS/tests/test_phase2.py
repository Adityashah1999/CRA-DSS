"""Regression tests for exact timing, mapping and matched Phase 2 scoring."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

import pandas as pd

from cra_dss.data.indicators import IndicatorInputs, WB_FEATURES, _read_archive_presence, _read_wdi
from cra_dss.features.phase2 import (
    FEATURES, build_feature_panel, feature_availability, read_crosswalk, require_pretest_rows,
)
from cra_dss.models.phase2 import FEATURE_GROUPS, FOREST_OPTIONS, evaluate


def observation(country: int, origin: int, split: str, lag: int = 0, outcome: int = 0) -> dict:
    return {"country_id": country, "origin_year": origin, "feature_year": origin-1,
            "target_year": origin+1, "split": split, "lag_activity": lag, "target": outcome}


def crosswalk(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["country_id", "first_year", "last_year", "wb_code", "vdem_code"])


def evaluation_panel() -> pd.DataFrame:
    rows = []
    for origin, split in [(2000, "train"), (2013, "validation")]:
        for country, lag, outcome in [(2, 0, 0), (20, 1, 1), (40, 1, 0)]:
            row = observation(country, origin, split, lag, outcome)
            row.update(indicator_year=origin-2, matched=country != 40)
            row.update({feature: float(lag) if country != 40 else float("nan") for feature in FEATURES})
            rows.append(row)
    return pd.DataFrame(rows)


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([observation(2, 2013, "validation", 0, 1),
                                  observation(20, 2013, "validation", 1, 0)])
        self.roster = pd.DataFrame([(2, 2011), (20, 2012)], columns=["country_id", "year"])
        self.mapping = crosswalk([(2, 2000, 2018, "USA", "USA"),
                                   (20, 2000, 2018, "CAN", "CAN")])
        wdi = pd.DataFrame(
            [("USA", 2011, 4.0, 6.0), ("USA", 2012, 5.0, 7.0), ("CAN", 2011, 3.0, 6.0)],
            columns=["wb_code", "indicator_year", *WB_FEATURES],
        )
        for name in WB_FEATURES:
            wdi[name+"_reported"] = True
        vdem = pd.DataFrame(
            [("USA", 2011, 0.61, 0.71), ("USA", 2012, 0.82, 0.9), ("CAN", 2011, 0.6, 0.8)],
            columns=["vdem_code", "indicator_year", "v2x_polyarchy", "v2x_jucon"],
        )
        self.inputs = IndicatorInputs(
            wdi, vdem, date(2026, 11, 11), {(2013, WB_FEATURES[0]): frozenset({"USA"})}, {}
        )

    def test_exact_lag_and_roster_membership_control_join(self):
        sample = build_feature_panel(self.rows, self.roster, self.inputs, self.mapping)
        joined = sample.set_index("country_id")
        self.assertEqual(joined.loc[2, "indicator_year"], 2011)
        self.assertEqual(joined.loc[2, "log_gdp_per_capita"], 4.0)
        self.assertEqual(joined.loc[2, "v2x_polyarchy"], 0.61)
        self.assertEqual(joined.loc[2, "log_gdp_per_capita_archived_status"], "observed")
        self.assertEqual(joined.loc[2, "log_population_archived_status"], "edition_unchecked")
        self.assertEqual(joined.loc[20, "log_gdp_per_capita_status"], "outside_roster")
        self.assertTrue(pd.isna(joined.loc[20, "v2x_polyarchy"]))
        self.assertEqual(joined["matched"].tolist(), [True, False])
        counts = feature_availability(sample, ["split", "target_year"]).iloc[0]
        self.assertEqual(counts["matched"], 1)
        self.assertEqual(counts["wdi_snapshot_by_origin"], 0)
        self.assertEqual(counts["prior_to_public_vdem"], 2)

    def test_unmapped_and_missing_values_remain_distinct(self):
        mapping = self.mapping.copy()
        mapping.loc[0, "wb_code"] = None
        missing = self.inputs.vdem.copy()
        missing.loc[0, "v2x_jucon"] = float("nan")
        indicators = IndicatorInputs(self.inputs.wdi, missing, self.inputs.wdi_release, {}, {})
        panel = build_feature_panel(self.rows, self.roster, indicators, mapping)
        self.assertEqual(panel.loc[0, "log_population_status"], "unmapped")
        self.assertEqual(panel.loc[0, "v2x_jucon_status"], "provider_value_missing")
        self.assertFalse(panel.loc[0, "matched"])

    def test_two_states_cannot_borrow_one_economy_year(self):
        roster = pd.DataFrame([(2, 2011), (20, 2011)], columns=["country_id", "year"])
        mapping = self.mapping.assign(wb_code="USA")
        with self.assertRaisesRegex(ValueError, "more than one state-year"):
            build_feature_panel(self.rows, roster, self.inputs, mapping)

    def test_crosswalk_rejects_overlapping_intervals(self):
        table = crosswalk([(2, 2000, 2011, "USA", "USA"), (2, 2011, 2017, "USA", "USA")])
        with TemporaryDirectory() as temp:
            path = Path(temp)/"crosswalk.csv"
            table.to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError, "non-overlapping"):
                read_crosswalk(path)

    def test_rejects_test_year_even_if_split_is_overridden(self):
        bad = pd.DataFrame([observation(2, 2019, "validation")])
        with self.assertRaisesRegex(ValueError, "predefined train and validation"):
            require_pretest_rows(bad)
        with self.assertRaisesRegex(ValueError, "exactly t-2"):
            require_pretest_rows(self.rows.assign(indicator_year=2012))


class SourceAndEvaluationTests(unittest.TestCase):
    def test_wdi_excludes_aggregate_rows_and_preserves_nulls(self):
        def rec(code, year, value):
            return {"countryiso3code": code, "date": str(year), "value": value,
                    "indicator": {"id": "NY.GDP.PCAP.KD"}}
        rows = [rec("USA", y, 10 if y != 1990 else None) for y in range(1988,2016)]
        rows += [rec("WLD", y, 12) for y in range(1988,2016)]
        header = {"pages": 1, "total": len(rows), "sourceid": "2", "lastupdated": "2026-11-11"}
        with TemporaryDirectory() as temp:
            path = Path(temp)/"wdi.json"
            path.write_text(json.dumps([header, rows]))
            frame, vintage = _read_wdi(path, "NY.GDP.PCAP.KD", {"USA"}, "test_feature")
            self.assertEqual(vintage, date(2026,11,11))
            self.assertEqual(set(frame.wb_code), {"USA"})
            self.assertTrue(pd.isna(frame.loc[frame.indicator_year.eq(1990),"test_feature"]).all())
            rows.append(rows[0])
            header["total"] = len(rows)
            path.write_text(json.dumps([header,rows]))
            with self.assertRaisesRegex(ValueError, "duplicate economy-year"):
                _read_wdi(path, "NY.GDP.PCAP.KD", {"USA"}, "test_feature")

    def test_wdi_archive_rejects_a_different_vintage(self):
        dimensions = {"Country":"USA","Version":"201711","Time":"YR2015","Series":"SP.POP.TOTL"}
        data = {"pages":1,"total":1,"source":{"id":"57","data":[{"variable":[
            {"concept":k,"id":v} for k,v in dimensions.items()], "value":1}]}}
        with TemporaryDirectory() as temp:
            path = Path(temp)/"edition.json"
            path.write_text(json.dumps(data))
            self.assertEqual(_read_archive_presence(path, 2017, "SP.POP.TOTL"), {"USA"})
            with self.assertRaisesRegex(ValueError, "unexpected version"):
                _read_archive_presence(path, 2016, "SP.POP.TOTL")

    def test_all_learners_share_cohort_and_validation_only_outputs(self):
        with patch("cra_dss.models.phase2.FOREST_OPTIONS",{**FOREST_OPTIONS,"n_estimators":3}):
            metrics, predictions = evaluate(evaluation_panel())
        self.assertEqual(metrics["train"]["rows"],2)
        self.assertEqual(metrics["validation"]["rows"],2)
        self.assertEqual(set(predictions["target_year"]),{2014})
        self.assertEqual(set(metrics["models"]),set(FEATURE_GROUPS))
        self.assertEqual(metrics["controls"]["persistence"]["brier_score"],0)
        self.assertTrue(predictions["training_prevalence"].eq(0.5).all())

    def test_individual_learners_score_the_same_rows_and_controls(self):
        panel = evaluation_panel()
        with patch("cra_dss.models.phase2.FOREST_OPTIONS", {**FOREST_OPTIONS, "n_estimators": 3}):
            logistic, lr_predictions = evaluate(panel, learner="logistic_regression")
            forest, rf_predictions = evaluate(panel, learner="random_forest")
        common = ["country_id", "target_year", "target", "training_prevalence", "persistence"]
        pd.testing.assert_frame_equal(lr_predictions[common], rf_predictions[common])
        self.assertEqual(logistic["controls"], forest["controls"])
        self.assertEqual(logistic["validation"], forest["validation"])
        for group in FEATURE_GROUPS:
            self.assertEqual(set(logistic["models"][group]), {"logistic_regression"})
            self.assertEqual(set(forest["models"][group]), {"random_forest"})
