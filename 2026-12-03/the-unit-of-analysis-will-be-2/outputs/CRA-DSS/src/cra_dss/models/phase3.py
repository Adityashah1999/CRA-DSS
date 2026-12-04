"""Tune XGBoost on expanding training folds and score fixed matched comparisons."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from xgboost import XGBClassifier

from cra_dss.evaluation.calibration import probability_scores
from cra_dss.evaluation.splits import split_for_target_year
from cra_dss.features.historical import TARGET
from cra_dss.features.phase2 import require_pretest_rows
from cra_dss.features.phase3 import PREDICTION_KEYS
from cra_dss.models.phase2 import FEATURE_GROUPS, LEARNERS, evaluate as evaluate_phase2

PRIMARY_GROUP = "ucdp_plus_combined"
CONTROLS = ("training_prevalence", "persistence")
XGB_OPTIONS = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": 1,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "verbosity": 0,
}
GRID = {"max_depth": (2, 3), "n_estimators": (100, 200), "learning_rate": (0.03, 0.08)}
# (Last fit target year, first fold scoring year, last fold scoring year).
FOLDS = ((2000, 2002, 2004), (2004, 2006, 2008), (2008, 2010, 2012))


def _require_training(rows: pd.DataFrame) -> None:
    assigned = rows["target_year"].map(split_for_target_year)
    if not (
        rows["matched"].fillna(False).all()
        and rows["split"].eq("train").fillna(False).all()
        and assigned.eq("train").all()
        and rows[TARGET].isin([0, 1]).all()
        and rows[TARGET].nunique() == 2
    ):
        raise ValueError("XGBoost fitting requires matched rows from the original training years with both classes.")


def fit_xgboost(rows: pd.DataFrame, columns: tuple[str, ...], params: dict) -> XGBClassifier:
    _require_training(rows)
    model = XGBClassifier(**XGB_OPTIONS, **params)
    model.fit(rows[list(columns)].astype(float), rows[TARGET].astype(int))
    return model


def predict_xgboost(model: XGBClassifier, features: pd.DataFrame) -> np.ndarray:
    """Check predictor names and order before returning positive probabilities."""
    if list(features.columns) != model.get_booster().feature_names:
        raise ValueError("Prediction columns must match fitted feature names and order.")
    return model.predict_proba(features, validate_features=True)[:, 1]


def tune_xgboost(train: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Choose one configuration by mean AP, then mean Brier, then grid order."""
    _require_training(train)
    columns = FEATURE_GROUPS[PRIMARY_GROUP]
    years = train["target_year"]
    folds = [(train.loc[years.le(fit_end)], train.loc[years.between(start, end)])
             for fit_end, start, end in FOLDS]
    records = []
    settings = [dict(zip(GRID, values, strict=True)) for values in product(*GRID.values())]
    for candidate, params in enumerate(settings, start=1):
        for fold, ((fit_end, start, end), (fit, score)) in enumerate(zip(FOLDS, folds), start=1):
            _require_training(score)
            model = fit_xgboost(fit, columns, params)
            y = score[TARGET].astype(int)
            p = predict_xgboost(model, score[list(columns)].astype(float))
            records.append({
                "candidate": candidate, **params, "fold": fold,
                "fit_through_target_year": fit_end, "score_first_target_year": start,
                "score_last_target_year": end, "fit_rows": len(fit),
                "fit_positives": int(fit[TARGET].sum()), "score_rows": len(score),
                "score_positives": int(y.sum()),
                "average_precision": float(average_precision_score(y, p)),
                "brier_score": float(brier_score_loss(y, p, pos_label=1)),
            })
    results = pd.DataFrame.from_records(records)
    means = results.groupby("candidate")[["average_precision", "brier_score"]].mean()
    means = means.rename(columns={"average_precision": "mean_ap", "brier_score": "mean_brier"})
    ranked = means.reset_index().sort_values(
        ["mean_ap", "mean_brier", "candidate"], ascending=[False, True, True]
    )
    winner = int(ranked.iloc[0]["candidate"])
    results = results.join(means, on="candidate")
    results["selected"] = results["candidate"].eq(winner)
    return settings[winner - 1], results


def require_prediction_alignment(predictions: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Reject reordered, missing, duplicated, or relabelled validation rows."""
    if not predictions[PREDICTION_KEYS].reset_index(drop=True).equals(
        expected[PREDICTION_KEYS].reset_index(drop=True)
    ) or predictions.duplicated(PREDICTION_KEYS[:2]).any():
        raise ValueError("Prediction keys and outcomes must match the ordered validation rows.")


def compare_models(panel: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, XGBClassifier]:
    """Refit fixed Phase 2 comparators and XGBoost on one matched cohort."""
    require_pretest_rows(panel)
    matched = panel.loc[panel["matched"]]
    train = matched.loc[matched["split"].eq("train")]
    validation = matched.loc[matched["split"].eq("validation")]
    params, tuning = tune_xgboost(train)
    metrics, predictions = evaluate_phase2(panel)
    require_prediction_alignment(predictions, validation)

    y = validation[TARGET].astype(int)
    calibration = []
    for group, columns in FEATURE_GROUPS.items():
        model = fit_xgboost(train, columns, params)
        predictions[f"{group}_xgboost"] = predict_xgboost(model, validation[list(columns)].astype(float))
        if group == PRIMARY_GROUP:
            primary_model = model
        for learner in (*LEARNERS, "xgboost"):
            scores, bins = probability_scores(y, predictions[f"{group}_{learner}"].to_numpy())
            metrics["models"][group][learner] = scores
            calibration.append(bins.assign(feature_group=group, model=learner))

    for control in CONTROLS:
        scores, bins = probability_scores(y, predictions[control].to_numpy())
        metrics["controls"][control] = scores
        calibration.append(bins.assign(feature_group="benchmark", model=control))

    metrics["eligible_rows"] = {split: int(panel["split"].eq(split).sum())
                                for split in ("train", "validation")}
    metrics["xgboost_selection"] = {
        "feature_group": PRIMARY_GROUP, "parameters": params,
        "mean_fold_average_precision": float(tuning.loc[tuning["selected"], "mean_ap"].iloc[0]),
        "mean_fold_brier_score": float(tuning.loc[tuning["selected"], "mean_brier"].iloc[0]),
    }
    return metrics, predictions, tuning, pd.concat(calibration, ignore_index=True), primary_model
