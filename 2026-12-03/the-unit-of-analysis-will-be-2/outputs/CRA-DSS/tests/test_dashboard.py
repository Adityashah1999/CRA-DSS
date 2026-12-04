"""Check the dashboard's artifact, model-attribution and missing-data rules."""

from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cra_dss.dashboard.artifacts import (
    FEATURE_LABELS, PRIMARY_GROUP, RF, XGB, ValidationRun,
    comparison_metrics, load_reference, load_validation, local_explanation, risk_band,
)

APP = Path(__file__).resolve().parents[1] / "src" / "cra_dss" / "dashboard" / "app.py"


def _fixture_panel():
    return pd.DataFrame([
        {"country_id": 1, "country_name": "Fixture A", "target_year": 2016, "origin_year": 2015,
         "split": "validation", "matched": True, "wb_code": "AFG", "target": 1,
         **dict.fromkeys(FEATURE_LABELS, 0.5)},
        {"country_id": 1, "country_name": "Fixture A", "target_year": 2017, "origin_year": 2016,
         "split": "validation", "matched": False, "wb_code": "AFG", "target": 0,
         **dict.fromkeys(FEATURE_LABELS, np.nan)},
    ])


class ArtifactTests(unittest.TestCase):
    def test_reference_retains_all_five_forecasts_and_leading_forest(self):
        scores = comparison_metrics(load_reference(), PRIMARY_GROUP).set_index("Forecast")
        self.assertEqual(len(scores), 5)
        self.assertEqual(scores["average_precision"].idxmax(), "Random Forest")
        self.assertEqual(scores["brier_score"].idxmin(), "Random Forest")

    def test_risk_bands_distinguish_zero_from_missing_and_keep_boundaries(self):
        values = [0, 0.199, 0.2, 0.499, 0.5, 1, None, np.nan, -0.1, np.inf]
        self.assertEqual([risk_band(p) for p in values], [
            "Lower", "Lower", "Moderate", "Moderate", "Higher", "Higher",
            "Unavailable", "Unavailable", "Unavailable", "Unavailable",
        ])

    def test_predictions_join_only_exact_keys_and_fail_on_modified_input(self):
        panel = _fixture_panel()
        reference = load_reference()
        source_hashes = reference.manifest["input"]
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "run-status.json").write_text('{"stage":"validation","status":"completed"}')
            (folder / "manifest.json").write_text(json.dumps(reference.manifest))
            forecast = folder / "validation-predictions.csv"
            pd.DataFrame([{
                "country_id": 1, "target_year": 2016, "target": 1,
                f"{PRIMARY_GROUP}_random_forest": 0.68, f"{PRIMARY_GROUP}_xgboost": 0.5,
            }]).to_csv(forecast, index=False)
            reference = replace(
                reference, metrics={"validation": {"rows": 1}},
                row_hashes={forecast.name: sha256(forecast.read_bytes()).hexdigest()},
            )
            with patch("cra_dss.dashboard.artifacts.read_phase2_run", return_value=(panel, source_hashes)):
                run = load_validation(folder, folder, reference)
                self.assertEqual(run.rows[RF].iloc[0], 0.68)
                self.assertTrue(np.isnan(run.rows[RF].iloc[1]))
                self.assertIn("Electoral democracy", run.rows["missing_inputs"].iloc[1])
                self.assertIsNone(run.shap)
                self.assertIn("missing", run.shap_notice)

                forecast.write_text(forecast.read_text().replace("0.68", "0.69"))
                with self.assertRaisesRegex(ValueError, "verified Phase 3 export"):
                    load_validation(folder, folder, reference)
            with patch("cra_dss.dashboard.artifacts.read_phase2_run",
                       return_value=(panel, dict(source_hashes, feature_panel_sha256="other"))):
                with self.assertRaisesRegex(ValueError, "verified Phase 2 panel"):
                    load_validation(folder, folder, reference)

    def test_local_lookup_does_not_borrow_an_explanation_from_another_year(self):
        panel = _fixture_panel()
        shap = pd.DataFrame([{"country_id": 1, "target_year": 2016, "predicted_probability": 0.5}])
        run = ValidationRun(panel, panel, shap)
        self.assertEqual(local_explanation(run, 1, 2016)["predicted_probability"], 0.5)
        self.assertIsNone(local_explanation(run, 1, 2017))
        self.assertIsNone(local_explanation(run, 2, 2016))


@unittest.skipUnless(all(find_spec(p) for p in ("streamlit", "altair")),
                     "Install requirements-dashboard.txt for Streamlit tests.")
class DashboardTests(unittest.TestCase):
    def test_observed_history_draws_a_row_and_keeps_unobserved_years_distinct(self):
        from cra_dss.dashboard.charts import observed_history

        rows = pd.DataFrame({"target_year": [2012, 2014], "target": [1, 0]})
        spec = observed_history(rows, range(2012, 2015)).to_dict()
        self.assertEqual(spec["encoding"]["y"]["field"], "record")
        data = next(iter(spec["datasets"].values()))
        self.assertEqual([row["Observed UCDP outcome"] for row in data],
                         ["Conflict recorded", "No study row", "No conflict recorded"])

    def test_reference_mode_starts_without_local_predictions(self):
        from streamlit.testing.v1 import AppTest

        with patch.object(sys, "argv", [str(APP)]):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)
        self.assertIn("Country forecasts and the risk map require", app.info[0].value)
        self.assertNotIn("Conflict probability", [metric.label for metric in app.metric])
        self.assertIn("XGBoost probability", [metric.label for metric in app.metric])

    def test_case_changes_keep_models_separate_and_reset_review(self):
        from streamlit.testing.v1 import AppTest

        panel = _fixture_panel()
        panel[RF] = [0.68, np.nan]
        panel[XGB] = [0.5, np.nan]
        panel["missing_inputs"] = ["", "Log GDP per capita"]
        shap = pd.DataFrame([{
            "country_id": 1, "target_year": 2016, "predicted_probability": 0.5,
            "base_log_odds": -0.2, "prediction_log_odds": 0, **dict.fromkeys(FEATURE_LABELS, 0.04),
        }])
        run = ValidationRun(panel, panel, shap)
        options = [str(APP), "--phase2-run", "phase2", "--phase3-run", "phase3"]
        with patch.object(sys, "argv", options), patch(
            "cra_dss.dashboard.artifacts.load_validation", return_value=run
        ):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.tabs[0].metric[0].value, "68.00%")
            self.assertEqual(app.tabs[2].metric[0].value, "50.00%")
            self.assertFalse(app.checkbox[0].value)
            self.assertFalse(any("Pathways for Peace" in m.value for m in app.markdown))
            app.checkbox[0].check().run()
            self.assertTrue(any("Pathways for Peace" in m.value for m in app.markdown))

            app.selectbox(key="target_year").set_value(2017).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.tabs[0].metric[0].value, "Unavailable")
            self.assertTrue(any("Log GDP per capita" in w.value for w in app.warning))
            self.assertFalse(app.checkbox[0].value)
            self.assertFalse(any("Pathways for Peace" in m.value for m in app.markdown))


if __name__ == "__main__":
    unittest.main()
