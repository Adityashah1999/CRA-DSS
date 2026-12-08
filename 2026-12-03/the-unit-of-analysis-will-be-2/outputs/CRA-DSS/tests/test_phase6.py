"""Test cutoff, exact-year mapping, frozen preprocessing, refits and TreeSHAP."""

from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from cra_dss.data.indicators import IndicatorInputs, _read_wdi
from cra_dss.data.panel import ActivityPanel
from cra_dss.prospective.inputs import GDP, WDI_RELEASE, build_features, require_features, require_source
from cra_dss.prospective.model import bootstrap_limits, explain, fit_forest, predict
from cra_dss.prospective.spec import AS_OF, FEATURE_ORDER, MODEL_VERSION, PROBABILITY, risk_category


def example_inputs():
    activity = pd.DataFrame({
        "country_id": [1, 1, 2, 2, 3], "year": [2024, 2025, 2024, 2025, 2025],
        "country_name": ["A", "A", "B", "B", "C"], "region": ["Region"] * 5,
        "active": pd.array([0, 1, 1, None, 0], dtype="Int8"),
    })
    crosswalk = pd.DataFrame({
        "country_id": [1, 1, 2, 3], "first_year": [1989, 2025, 1989, 1989],
        "last_year": [2024, 2025, 2025, 2025], "wb_code": ["AAA", "DDD", "BBB", "CCC"],
        "vdem_code": ["AAA", "DDD", "BBB", "CCC"],
    })
    wdi = pd.DataFrame({
        "wb_code": ["AAA", "BBB", "CCC"], "indicator_year": [2024] * 3,
        "log_gdp_per_capita": [np.log(100), np.nan, np.log(200)],
        "log_population": [np.log(30), np.log(50), np.log(60)],
        "log_gdp_per_capita_reported": [True] * 3, "log_population_reported": [True] * 3,
    })
    vdem = pd.DataFrame({
        "vdem_code": ["AAA", "BBB", "CCC"], "indicator_year": [2024] * 3,
        "v2x_polyarchy": [0.1, 0.3, 0.4], "v2x_jucon": [0.2, 0.4, 0.5],
    })
    return ActivityPanel(activity, pd.DataFrame()), IndicatorInputs(wdi, vdem, WDI_RELEASE, {}, {}), crosswalk


class ForecastInputTests(unittest.TestCase):
    def test_cutoff_and_pin_are_enforced(self):
        require_source(GDP, GDP.sha256)
        with self.assertRaisesRegex(ValueError, "after the forecast cutoff"):
            require_source(replace(GDP, available_by=AS_OF + timedelta(days=1)), GDP.sha256)
        with self.assertRaisesRegex(ValueError, "pinned cutoff"):
            require_source(GDP, "different digest")

    def test_exact_year_and_no_outcome_columns(self):
        activity, indicators, crosswalk = example_inputs()
        panel = build_features(activity, indicators, crosswalk).set_index("country_id")
        self.assertEqual(panel.index.tolist(), [1, 2, 3])
        self.assertEqual(panel["target_year"].unique().tolist(), [2027])
        self.assertEqual(panel["feature_year"].unique().tolist(), [2025])
        self.assertEqual(panel["indicator_year"].unique().tolist(), [2024])
        self.assertEqual(panel.loc[1, "lag_activity"], 1)
        self.assertEqual(panel.loc[1, "wb_code"], "AAA")
        self.assertNotIn("target", panel)
        with self.assertRaisesRegex(ValueError, "without outcomes"):
            require_features(panel.reset_index().assign(target=0))
        with self.assertRaisesRegex(ValueError, "2024"):
            build_features(activity, replace(indicators, wdi=indicators.wdi.assign(indicator_year=2025)), crosswalk)

    def test_missing_indicators_and_missing_ucdp_are_preserved(self):
        panel = build_features(*example_inputs()).set_index("country_id")
        self.assertEqual(panel["complete"].tolist(), [True, False, False])
        self.assertTrue(pd.isna(panel.loc[2, "lag_activity"]))
        self.assertIn("lag_activity=unresolved_ucdp_mapping", panel.loc[2, "missing_inputs"])
        self.assertIn("log_gdp_per_capita=provider_value_missing", panel.loc[2, "missing_inputs"])
        self.assertIn("v2x_jucon=outside_roster", panel.loc[3, "missing_inputs"])

    def test_duplicate_provider_mapping_is_rejected(self):
        activity, indicators, crosswalk = example_inputs()
        crosswalk.loc[crosswalk.country_id.eq(2), "wb_code"] = "AAA"
        with self.assertRaisesRegex(ValueError, "more than one state-year"):
            build_features(activity, indicators, crosswalk)

    def test_wdi_uses_the_same_natural_log_and_rejects_other_years(self):
        header = {"pages": 1, "total": 1, "sourceid": "2", "lastupdated": WDI_RELEASE.isoformat()}
        row = {"indicator": {"id": "NY.GDP.PCAP.KD"}, "countryiso3code": "AAA", "date": "2024", "value": 100}
        with TemporaryDirectory() as temp:
            source = Path(temp) / "wdi.json"
            source.write_text(json.dumps([header, [row]]), encoding="utf-8")
            values, date = _read_wdi(source, "NY.GDP.PCAP.KD", {"AAA"}, "log_gdp_per_capita", years=(2024,))
            self.assertEqual(date, WDI_RELEASE)
            self.assertEqual(values.loc[0, "log_gdp_per_capita"], np.log(100))
            with self.assertRaisesRegex(ValueError, "observation-year coverage"):
                _read_wdi(source, "NY.GDP.PCAP.KD", {"AAA"}, "log_gdp_per_capita", years=(2025,))

    def test_descriptive_risk_cutpoints(self):
        self.assertEqual([risk_category(n) for n in (0.0, 0.2, 0.5, 1.0, np.nan)],
                         ["Low", "Moderate", "High", "High", "Unavailable"])


class ForecastModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.train = pd.DataFrame(rng.random((120, len(FEATURE_ORDER))), columns=FEATURE_ORDER)
        cls.train["lag_activity"] = np.tile([0, 1], 60)
        cls.train["country_id"] = np.repeat(np.arange(15), 8)
        cls.train["target"] = cls.train["lag_activity"]
        cls.features = cls.train.loc[[0, 1, 2, 3], list(FEATURE_ORDER)]
        cls.model = fit_forest(cls.train)

    def test_refit_probabilities_and_column_order(self):
        first = predict(self.model, self.features)
        np.testing.assert_array_equal(first, predict(fit_forest(self.train), self.features))
        self.assertTrue(((first >= 0) & (first <= 1)).all())
        with self.assertRaisesRegex(ValueError, "feature order"):
            predict(self.model, self.features[self.features.columns[::-1]])

    def test_country_bootstrap_is_reproducible(self):
        low, high = bootstrap_limits(self.train, self.features, replicates=3)
        np.testing.assert_array_equal((low, high), bootstrap_limits(self.train, self.features, replicates=3))
        self.assertTrue(np.all((low >= 0) & (low <= high) & (high <= 1)))

    def test_random_forest_shap_reconstructs_its_own_probabilities(self):
        probabilities = predict(self.model, self.features)
        cases = pd.Series([1, 2, 3, 4])
        local, global_scores, error = explain(self.model, self.features, cases, probabilities)
        self.assertTrue(local["model_version"].eq(MODEL_VERSION).all())
        self.assertLess(error, 1e-8)
        self.assertEqual(tuple(global_scores["feature"]), FEATURE_ORDER)
        np.testing.assert_array_equal(local[PROBABILITY], probabilities)
        with self.assertRaisesRegex(ValueError, "saved probabilities"):
            explain(self.model, self.features, cases, 1 - probabilities)
