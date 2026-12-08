"""Verify the read-only forecast bundle and its separate Streamlit tab."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from cra_dss.prospective.results import load_results
from cra_dss.prospective.spec import (
    DISCLAIMER, FORECAST_FILE, GLOBAL_SHAP_FILE, LOCAL_SHAP_FILE, MANIFEST_FILE, PROBABILITY, QUALITY_FILE,
)

PROJECT = Path(__file__).resolve().parent.parent
PUBLISHED = PROJECT / "docs" / "phase6-reference"


class ForecastBundleTests(unittest.TestCase):
    def test_actual_export_has_real_probabilities_and_keeps_missing_rows(self):
        report = load_results(PUBLISHED)
        self.assertEqual(len(report.rows), 196)
        self.assertEqual(int(report.rows[PROBABILITY].notna().sum()), 168)
        self.assertEqual(report.manifest["coverage"]["unavailable"], 28)
        self.assertEqual(report.manifest["as_of"], "2026-12-08")
        self.assertTrue(report.rows.loc[report.rows.country_name.eq("Bahamas"), PROBABILITY].isna().all())

    def test_modified_artifact_or_another_models_shap_is_rejected(self):
        with TemporaryDirectory() as temp:
            copy = Path(temp)
            for name in (FORECAST_FILE, GLOBAL_SHAP_FILE, LOCAL_SHAP_FILE, QUALITY_FILE, MANIFEST_FILE):
                shutil.copyfile(PUBLISHED / name, copy / name)
            path = copy / LOCAL_SHAP_FILE
            edited = path.read_bytes().replace(b"cra-dss-rf-2027-v1", b"unrelated-xgboost")
            path.write_bytes(edited)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_results(copy)
            manifest = json.loads((copy / MANIFEST_FILE).read_bytes())
            manifest["files"][LOCAL_SHAP_FILE] = sha256(edited).hexdigest()
            (copy / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not explain"):
                load_results(copy)

    def test_historical_metric_bytes_are_frozen(self):
        hashes = {
            "phase1-reference/metrics.json": "95ed1d5e7c4aaca7230290f06cd912448ef316da73cf6c54f085c6fc256cf9f9",
            "phase2-reference/metrics.json": "d2e7576873f94a493c11b3dce0d8b7131edd262b4bd57bd30d88ffbaf2c9ec99",
            "phase3-reference/metrics.json": "0df2e4b23b590b87144f0c9cf725fa70345b338837c03f3f5c710f617eafd222",
            "phase5-reference/rf-vs-xgb-uncertainty.json":
                "c6d5887437db3360675bcd453f89d7ea255ac955fc0280a035f44c7894295c8c",
        }
        for name, expected in hashes.items():
            content = (PROJECT / "docs" / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(sha256(content).hexdigest(), expected, name)
        report = load_results(PUBLISHED)
        original = json.loads((PROJECT / "docs" / "phase3-reference" / "metrics.json").read_bytes())
        scores = original["models"]["ucdp_plus_combined"]["random_forest"]
        replay = report.manifest["training"]["historical_validation"]
        for key in ("average_precision", "brier_score"):
            self.assertAlmostEqual(replay[key], scores[key], places=14)
        self.assertEqual(replay["max_probability_difference_from_phase3"], 0)


@unittest.skipUnless(find_spec("streamlit"), "Install the dashboard runtime to verify its UI.")
class ForecastDashboardTests(unittest.TestCase):
    def test_prospective_tab_is_separate_and_handles_missing_cases(self):
        from streamlit.testing.v1 import AppTest

        script = PROJECT / "deploy" / "prospective_app.py"
        app = AppTest.from_file(str(script), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], [
            "Country overview", "Model validation", "XGBoost SHAP", "Human review", "2027 Experimental Forecast",
        ])
        tab = app.tabs[4]
        self.assertTrue(any(DISCLAIMER in warning.value for warning in tab.warning))
        self.assertEqual(app.tabs[0].metric[0].value, "78.76%")
        self.assertEqual(app.tabs[2].metric[0].value, "77.48%")
        self.assertEqual(len(tab.get("download_button")), 1)
        self.assertGreaterEqual(len(tab.get("arrow_vega_lite_chart")), 3)
        self.assertTrue(any("Random Forest feature attributions" in item.value for item in tab.markdown))

        forecasts = load_results(PUBLISHED).rows.set_index("country_id")
        ethiopia = forecasts.loc[forecasts["country_name"].eq("Ethiopia")].iloc[0]
        app.selectbox(key="phase6_country").set_value(int(ethiopia.name)).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.tabs[4].metric[0].value, f"{ethiopia[PROBABILITY]:.2%}")
        bahamas = forecasts.loc[forecasts["country_name"].eq("Bahamas")].iloc[0]
        app.selectbox(key="phase6_country").set_value(int(bahamas.name)).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.tabs[4].metric[0].value, "Unavailable")
        self.assertTrue(any("Forecast unavailable" in warning.value for warning in app.tabs[4].warning))
        self.assertTrue(any("Local Random Forest explanation unavailable" in entry.value
                            for entry in app.tabs[4].info))
        self.assertEqual(app.tabs[0].metric[0].value, "78.76%")
