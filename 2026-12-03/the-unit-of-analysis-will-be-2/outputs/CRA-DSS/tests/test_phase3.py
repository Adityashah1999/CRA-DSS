"""Verify training isolation, prediction alignment and explanation consistency."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cra_dss.evaluation.calibration import probability_scores
from cra_dss.features.phase3 import PREDICTION_KEYS, read_phase2_run
from cra_dss.models.phase2 import FEATURE_GROUPS


def _panel() -> pd.DataFrame:
    rows = []
    for year in (1991, 2000, 2002, 2004, 2006, 2008, 2010, 2012, 2014):
        for country_id in range(1, 25):
            target = int(country_id % 4 == 0)
            rows.append({
                "country_id": country_id, "country_name": f"Fixture {country_id}",
                "origin_year": year - 1, "feature_year": year - 2, "indicator_year": year - 3,
                "target_year": year, "split": "train" if year <= 2012 else "validation",
                "eligible": True, "matched": True, "target": target, "lag_activity": target,
                "log_gdp_per_capita": 5 + 0.1 * country_id, "log_population": 9 + 0.1 * country_id,
                "v2x_polyarchy": country_id / 25, "v2x_jucon": (25 - country_id) / 25,
            })
    return pd.DataFrame(rows)


class PanelAndCalibrationTests(unittest.TestCase):
    def test_completed_phase2_panel_matches_manifest_and_canonical_order(self):
        panel = _panel()
        keys = panel[["split", "country_id", "origin_year", "target_year"]]
        cohort_hash = sha256(keys.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
        manifest = {
            "package_version": "0.3.1", "matched_cohort_sha256": cohort_hash,
            "crosswalk_sha256": "", "ucdp_sources": {}, "indicator_sources": {},
        }
        with TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "run-status.json").write_text('{"status":"completed","stage":"validation"}')
            metadata = run / "manifest.json"
            metadata.write_text(json.dumps(manifest))
            feature_file = run / "feature-panel.csv"
            panel.iloc[::-1].to_csv(feature_file, index=False)
            loaded, provenance = read_phase2_run(run)
            pd.testing.assert_frame_equal(loaded[keys.columns], keys)
            self.assertEqual(provenance["matched_cohort_sha256"], cohort_hash)

            manifest["matched_cohort_sha256"] = "different-cohort"
            metadata.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "matched country-year keys"):
                read_phase2_run(run)

            panel.loc[0, "matched"] = False
            panel.to_csv(feature_file, index=False)
            with self.assertRaisesRegex(ValueError, "matched flags"):
                read_phase2_run(run)

    def test_calibration_keeps_bin_edges_and_support(self):
        scores, bins = probability_scores(pd.Series([0, 0, 1, 1]), np.array([0, 0.1, 0.3, 1]))
        self.assertEqual(bins["rows"].tolist(), [1, 1, 0, 1, 0, 0, 0, 0, 0, 1])
        self.assertTrue(pd.isna(bins.loc[2, "observed_rate"]))
        self.assertAlmostEqual(scores["expected_calibration_error"], (0.1 + 0.7) / 4)
        self.assertAlmostEqual(scores["mean_probability_minus_prevalence"], -0.15)


@unittest.skipUnless(all(find_spec(name) for name in ("xgboost", "shap")),
                     "Install requirements-phase3.txt for XGBoost and SHAP tests.")
class XGBoostTests(unittest.TestCase):
    def setUp(self):
        from cra_dss.models.phase3 import PRIMARY_GROUP

        self.panel = _panel()
        self.train = self.panel.loc[self.panel["split"].eq("train")]
        self.validation = self.panel.loc[self.panel["split"].eq("validation")]
        self.columns = FEATURE_GROUPS[PRIMARY_GROUP]
        self.params = {"n_estimators": 16, "max_depth": 2, "learning_rate": 0.08}
        self.features = self.validation[list(self.columns)].astype(float)
        self.prediction_column = f"{PRIMARY_GROUP}_xgboost"

    def test_seeded_fits_reproduce_predictions(self):
        from cra_dss.models.phase3 import fit_xgboost, predict_xgboost

        first = fit_xgboost(self.train, self.columns, self.params)
        second = fit_xgboost(self.train, self.columns, self.params)
        probabilities = predict_xgboost(first, self.features)
        self.assertGreater(np.unique(probabilities).size, 1)
        np.testing.assert_array_equal(probabilities, predict_xgboost(second, self.features))

    def test_feature_order_is_checked(self):
        from cra_dss.models.phase3 import fit_xgboost, predict_xgboost

        model = fit_xgboost(self.train, self.columns, self.params)
        with self.assertRaisesRegex(ValueError, "feature names and order"):
            predict_xgboost(model, self.features.iloc[:, ::-1])

    def test_tuning_isolated_from_validation_and_test_years(self):
        from cra_dss.models.phase3 import tune_xgboost

        with self.assertRaisesRegex(ValueError, "original training years"):
            tune_xgboost(self.panel)
        mislabeled = self.train.copy()
        mislabeled.loc[0, "target_year"] = 2020
        with self.assertRaisesRegex(ValueError, "original training years"):
            tune_xgboost(mislabeled)
        one_candidate = {key: (value,) for key, value in self.params.items()}
        with patch("cra_dss.models.phase3.GRID", one_candidate):
            params, scores = tune_xgboost(self.train)
        self.assertEqual(params, self.params)
        self.assertEqual(scores["fold"].tolist(), [1, 2, 3])
        self.assertTrue(scores["selected"].all())
        self.assertTrue((scores["fit_through_target_year"] + 1 < scores["score_first_target_year"]).all())
        self.assertLessEqual(scores["score_last_target_year"].max(), 2012)

    def test_prediction_alignment_rejects_reordered_rows_and_changed_outcomes(self):
        from cra_dss.models.phase3 import require_prediction_alignment

        predictions = self.validation[PREDICTION_KEYS].reset_index(drop=True)
        require_prediction_alignment(predictions, self.validation)
        with self.assertRaisesRegex(ValueError, "ordered validation rows"):
            require_prediction_alignment(predictions.iloc[::-1], self.validation)
        predictions.loc[0, "target"] = 1 - predictions.loc[0, "target"]
        with self.assertRaisesRegex(ValueError, "ordered validation rows"):
            require_prediction_alignment(predictions, self.validation)

    def test_shap_reconstructs_margins_and_probabilities(self):
        from cra_dss.explainability.phase3 import explain_primary
        from cra_dss.models.phase3 import fit_xgboost, predict_xgboost

        model = fit_xgboost(self.train, self.columns, self.params)
        probabilities = predict_xgboost(model, self.features)
        predictions = self.validation[PREDICTION_KEYS].assign(**{self.prediction_column: probabilities})
        rows, global_summary, local, checks = explain_primary(model, self.validation, predictions)
        self.assertEqual(checks["feature_order"], list(self.columns))
        self.assertEqual(len(rows), len(self.validation))
        self.assertEqual(set(global_summary["feature"]), set(self.columns))
        self.assertEqual(local.groupby("risk_percentile").size().tolist(), [5, 5])
        self.assertLess(checks["max_margin_absolute_error"], checks["margin_absolute_tolerance"])
        self.assertLess(checks["max_probability_absolute_error"], checks["probability_absolute_tolerance"])
        np.testing.assert_array_equal(rows["predicted_probability"], probabilities)
        predictions[self.prediction_column] = 1 - probabilities
        with self.assertRaisesRegex(ValueError, "ordered evaluation predictions"):
            explain_primary(model, self.validation, predictions)


if __name__ == "__main__":
    unittest.main()
