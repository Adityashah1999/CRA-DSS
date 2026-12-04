"""Train-only fitting and metric checks on controlled unit-test fixtures."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from cra_dss.baseline import run
from cra_dss.data.ucdp import UcdpDataError, UcdpInputs
from cra_dss.evaluation.metrics import score_holdout
from cra_dss.models.baseline import fit_baselines


def rows(split, year, lag, outcome):
    return pd.DataFrame(
        {
            "country_id": range(1, len(lag) + 1),
            "origin_year": year - 1,
            "feature_year": year - 2,
            "target_year": year,
            "split": split,
            "eligible": True,
            "lag_activity": lag,
            "target": outcome,
            "ep_end": outcome,
        }
    )


class BaselineEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.training = rows("train", 2000, [0, 0, 1, 1], [0, 0, 1, 1])

    def test_fit_ignores_future_informed_columns_and_locks_training_prevalence(self):
        val = rows("validation", 2014, [1, 1, 0], [1, 0, 1])
        fitted = fit_baselines(self.training)
        self.assertEqual(fitted.logistic.feature_names_in_.tolist(), ["lag_activity"])
        self.assertEqual(fitted.prevalence, 0.5)
        with self.assertRaisesRegex(ValueError, "only eligible training rows"):
            fit_baselines(pd.concat([self.training, val.assign(split="train")], ignore_index=True))
        predictions, metrics = score_holdout(fitted, val, "validation")
        self.assertNotIn("ep_end", predictions.columns)
        self.assertEqual(predictions["prevalence"].tolist(), [0.5, 0.5, 0.5])
        self.assertEqual(predictions["persistence"].tolist(), [1.0, 1.0, 0.0])
        self.assertAlmostEqual(metrics["models"]["prevalence"]["average_precision"], 2 / 3)
        self.assertAlmostEqual(metrics["models"]["prevalence"]["brier_score"], 0.25)
        self.assertAlmostEqual(metrics["models"]["persistence"]["brier_score"], 2 / 3)
        self.assertAlmostEqual(
            metrics["models"]["logistic_regression"]["average_precision"],
            metrics["models"]["persistence"]["average_precision"],
        )
        self.assertEqual(metrics["annual"][0]["positives"], 2)
        self.assertEqual(metrics["annual"][1]["rows"], 0)

    def test_one_class_holdout_has_brier_but_no_ap(self):
        fitted = fit_baselines(self.training)
        _, metrics = score_holdout(fitted, rows("test", 2020, [0, 1], [0, 0]), "test")
        self.assertEqual(metrics["negatives"], 2)
        self.assertIsNone(metrics["models"]["logistic_regression"]["average_precision"])
        self.assertAlmostEqual(metrics["models"]["persistence"]["brier_score"], 0.5)

    def test_empty_or_single_class_training_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "observed binary lag"):
            fit_baselines(self.training.iloc[0:0])
        with self.assertRaisesRegex(ValueError, "both outcome classes"):
            fit_baselines(self.training.assign(target=0))

    def test_holdout_cannot_override_target_year_split(self):
        fitted = fit_baselines(self.training)
        with self.assertRaisesRegex(ValueError, "years outside test"):
            score_holdout(fitted, rows("test", 2018, [0, 1], [0, 1]), "test")
        with self.assertRaisesRegex(ValueError, "observed binary predictors and outcomes"):
            bad = rows("test", 2020, [0, 1], [0, pd.NA])
            score_holdout(fitted, bad, "test")

    def test_missing_inputs_write_failure_status_without_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "run"
            with self.assertRaises(UcdpDataError):
                run(root / "empty", out)
            status = json.loads((out / "run-status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "failed")
            self.assertIn("missing UCDP archives", status["error"])
            self.assertFalse((out / "metrics.json").exists())
            with self.assertRaises(FileExistsError):
                run(root / "empty", out)

    def test_unresolved_mapping_writes_audit_and_withholds_scoring(self):
        conflicts = pd.DataFrame(
            {"conflict_id": [1], "year": [2000], "type_of_conflict": [3], "gwno_loc": ["20"]}
        )
        roster = pd.DataFrame(
            {"country_id": [2], "year": [2000], "country_name": ["Fixture"], "region": ["R"]}
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "run"
            with patch("cra_dss.baseline.load_ucdp", return_value=UcdpInputs(conflicts, roster, {})):
                with self.assertRaisesRegex(UcdpDataError, "1 unresolved conflict locations"):
                    run(root, out)
            audit = pd.read_csv(out / "mapping-audit.csv")
            self.assertEqual(audit["reason"].tolist(), ["unmatched_country_year"])
            self.assertFalse((out / "metrics.json").exists())
