"""Score the frozen baseline on chronological validation and test cohorts."""

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from cra_dss.evaluation.splits import Split, split_for_target_year, target_year_bounds
from cra_dss.features.historical import FEATURE, TARGET
from cra_dss.models.baseline import PREDICTION_COLUMNS, Baselines, predict_baselines


def class_support(rows: pd.DataFrame) -> dict[str, int | float | None]:
    positive = int(rows[TARGET].sum())
    total = len(rows)
    return {
        "rows": total,
        "positives": positive,
        "negatives": total - positive,
        "prevalence": positive / total if total else None,
    }


def score_holdout(
    fitted: Baselines, rows: pd.DataFrame, split: Split
) -> tuple[pd.DataFrame, dict]:
    """Return cohort-level AP and Brier scores, plus annual class support."""
    if split not in ("validation", "test") or rows.empty:
        raise ValueError(f"Evaluation requires a nonempty validation or test block. Got {split}.")
    assigned = rows["target_year"].map(split_for_target_year)
    if not (
        rows["split"].eq(split).fillna(False).all()
        and assigned.eq(split).all()
        and rows["eligible"].fillna(False).all()
    ):
        raise ValueError(f"Evaluation includes ineligible rows or years outside {split}.")
    if not rows[[FEATURE, TARGET]].isin([0, 1]).all().all():
        raise ValueError("Evaluation requires observed binary predictors and outcomes.")
    predictions = predict_baselines(fitted, rows)
    support = class_support(predictions)
    y = predictions[TARGET].astype("int64")
    scores = {}
    for name in PREDICTION_COLUMNS:
        p = predictions[name]
        scores[name] = {
            "average_precision": (
                float(average_precision_score(y, p)) if y.nunique() == 2 else None
            ),
            "brier_score": float(brier_score_loss(y, p, pos_label=1)),
        }
    first, last = target_year_bounds()[split]
    annual = [
        {"target_year": year, **class_support(predictions.loc[predictions["target_year"].eq(year)])}
        for year in range(first, last + 1)
    ]
    return predictions, {**support, "models": scores, "annual": annual}
