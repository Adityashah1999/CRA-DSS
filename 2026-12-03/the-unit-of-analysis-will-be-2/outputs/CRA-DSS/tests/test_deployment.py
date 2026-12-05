"""Verify the checked-in dashboard release without the local research runs."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cra_dss.dashboard.artifacts import KEYS, PRIMARY_GROUP, RF, XGB, load_reference, local_explanation
from cra_dss.dashboard.bundle import ARCHIVE, MANIFEST, load_bundle

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


class DeploymentBundleTests(unittest.TestCase):
    def test_frozen_country_year_outputs_match_the_validation_reference(self):
        reference = load_reference()
        run = load_bundle(DEPLOY, reference)
        scored = run.rows.loc[run.rows[RF].notna()]
        self.assertEqual(run.rows.groupby("target_year").size().to_dict(), dict.fromkeys(range(2014, 2019), 196))
        self.assertEqual(len(scored), 854)
        self.assertEqual(len(run.rows) - len(scored), 126)
        self.assertEqual(len(run.outcomes), 5166)
        self.assertEqual(scored[KEYS].values.tolist(), run.shap[KEYS].values.tolist())
        for model, column in (("random_forest", RF), ("xgboost", XGB)):
            expected = reference.metrics["models"][PRIMARY_GROUP][model]["brier_score"]
            self.assertAlmostEqual(((scored[column] - scored["target"]) ** 2).mean(), expected, places=14)
        bahamas = run.rows.loc[run.rows["country_name"].eq("Bahamas") & run.rows["target_year"].eq(2016)].iloc[0]
        self.assertTrue(bahamas[[RF, XGB]].isna().all())
        self.assertTrue(bahamas["missing_inputs"])
        self.assertIsNone(local_explanation(run, bahamas["country_id"], 2016))

    def test_rejects_modified_archive_and_wrong_provenance(self):
        reference = load_reference()
        with TemporaryDirectory() as temp:
            bundle = Path(temp)
            (bundle / MANIFEST).write_bytes((DEPLOY / MANIFEST).read_bytes())
            archive = (DEPLOY / ARCHIVE).read_bytes()
            (bundle / ARCHIVE).write_bytes(archive + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_bundle(bundle, reference)

            (bundle / ARCHIVE).write_bytes(archive)
            manifest = json.loads((bundle / MANIFEST).read_bytes())
            manifest["source"]["model_version"] = "different model"
            (bundle / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_bundle(bundle, reference)


@unittest.skipUnless(find_spec("streamlit"), "Install deploy/requirements.txt for Community Cloud tests.")
class HostedDashboardTests(unittest.TestCase):
    def test_hosted_country_selection_keeps_predictions_and_explanations_separate(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(DEPLOY / "streamlit_app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], [
            "Country overview", "Model validation", "XGBoost SHAP", "Human review",
        ])
        self.assertTrue(any("No live forecasting" in c.value for c in app.caption))
        self.assertTrue(any("CC BY-SA 4.0" in m.value for m in app.markdown))
        self.assertEqual(len(app.selectbox(key="country").options), 196)
        self.assertEqual(app.tabs[0].metric[0].value, "78.76%")
        self.assertEqual(app.tabs[2].metric[0].label, "XGBoost probability")
        self.assertEqual(app.tabs[2].metric[0].value, "77.48%")
        self.assertTrue(any("169 scored countries mapped" in c.value for c in app.tabs[0].caption))
        self.assertEqual(len(app.tabs[0].get("arrow_vega_lite_chart")), 3)
        self.assertEqual(len(app.tabs[1].get("arrow_vega_lite_chart")), 2)

        app.checkbox[0].check().run()
        self.assertTrue(any("Pathways for Peace" in m.value for m in app.tabs[3].markdown))
        self.assertTrue(any("Guidance for Effective Mediation" in m.value for m in app.tabs[3].markdown))
        run = load_bundle(DEPLOY, load_reference())
        bahamas_id = int(run.rows.loc[run.rows["country_name"].eq("Bahamas"), "country_id"].iloc[0])
        app.selectbox(key="country").set_value(bahamas_id).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.tabs[0].metric[0].value, "Unavailable")
        self.assertIn("Random Forest probability unavailable", app.tabs[0].warning[0].value)
        self.assertIn("XGBoost explanation is unavailable", app.tabs[2].info[0].value)
        self.assertFalse(app.checkbox[0].value)

    def test_invalid_bundle_does_not_publish_country_predictions(self):
        from streamlit.testing.v1 import AppTest

        with patch("cra_dss.dashboard.app.load_bundle", side_effect=ValueError("bundle verification")):
            app = AppTest.from_file(str(DEPLOY / "streamlit_app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.tabs[0].metric)
        self.assertIn("bundle could not be verified", app.tabs[0].info[0].value)
        self.assertTrue(app.tabs[1].table)


if __name__ == "__main__":
    unittest.main()
