"""Compare the saved Random Forest and XGBoost validation forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cra_dss.baseline import _write_json
from cra_dss.dashboard.artifacts import KEYS, PRIMARY_GROUP, RF, XGB, load_reference, load_validation
from cra_dss.evaluation.splits import target_year_bounds

REPLICATES = 5000
SEED = 1705
METRICS = ("average_precision", "brier_score")


def _scores(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    active = y if weights is None else y[weights > 0]
    ap = [
        average_precision_score(y, column, sample_weight=weights)
        if np.unique(active).size == 2 else np.nan
        for column in p.T
    ]
    brier = np.average((p - y[:, None]) ** 2, axis=0, weights=weights)
    return np.column_stack([ap, brier])


def intervals(rows: pd.DataFrame, *, replicates: int = REPLICATES, seed: int = SEED) -> dict:
    """Resample whole country histories with both forecasts kept on each row."""
    lower, upper = target_year_bounds()["validation"]
    if rows[KEYS].isna().any().any() or rows.duplicated(KEYS).any() or not rows["target_year"].between(
        lower, upper
    ).all():
        raise ValueError("The analysis requires unique country-years in the original validation period.")
    if not rows[RF].isna().equals(rows[XGB].isna()):
        raise ValueError("Random Forest and XGBoost must share the same observed prediction rows.")
    matched = rows.dropna(subset=[RF, XGB]).sort_values(KEYS)
    y = matched["target"].to_numpy()
    p = matched[[RF, XGB]].to_numpy(dtype=float)
    group, countries = pd.factorize(matched["country_id"], sort=True)
    if (not np.isin(y, [0, 1]).all() or np.unique(y).size != 2 or len(countries) < 2
            or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or replicates < 2):
        raise ValueError("Paired resampling needs both outcomes, multiple countries and valid probabilities.")

    point = _scores(y, p)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        sampled = rng.integers(len(countries), size=len(countries))
        weights = np.bincount(sampled, minlength=len(countries))[group]
        if np.unique(y[weights > 0]).size == 2:
            draws.append(_scores(y, p, weights))
    if not draws:
        raise ValueError("The bootstrap produced no replicate with both observed classes.")
    sampled_scores = np.stack(draws)

    def summarize(observed: np.ndarray, draws: np.ndarray) -> dict:
        return {
            name: {
                "point": float(observed[i]),
                "percentile_interval_95": np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
            }
            for i, name in enumerate(METRICS)
        }

    holdout_years = sorted(matched["target_year"].unique())
    sensitivity = []
    for year in holdout_years:
        keep = matched["target_year"].to_numpy() != year
        if not keep.any():
            continue
        by_model = _scores(y[keep], p[keep])
        difference = by_model[0] - by_model[1]
        sensitivity.append({
            "omitted_target_year": int(year),
            "rows": int(keep.sum()),
            "positives": int(y[keep].sum()),
            **{name: float(value) if np.isfinite(value) else None
               for name, value in zip(METRICS, difference, strict=True)},
        })
    return {
        "analysis": "Conditional comparison on the previously examined Phase 3 validation block",
        "feature_group": PRIMARY_GROUP,
        "target_years": [int(year) for year in holdout_years],
        "rows": len(matched),
        "positives": int(y.sum()),
        "country_clusters": len(countries),
        "bootstrap": {
            "unit": "country",
            "requested_replicates": replicates,
            "valid_replicates": len(draws),
            "seed": seed,
        },
        "random_forest": summarize(point[0], sampled_scores[:, 0]),
        "xgboost": summarize(point[1], sampled_scores[:, 1]),
        "difference_rf_minus_xgb": summarize(point[0] - point[1], sampled_scores[:, 0] - sampled_scores[:, 1]),
        "leave_one_target_year_out_rf_minus_xgb": sensitivity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-run", required=True, type=Path)
    parser.add_argument("--phase3-run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    reference = load_reference()
    data = load_validation(args.phase2_run, args.phase3_run, reference)
    result = intervals(data.rows)
    result["prediction_export_sha256"] = reference.row_hashes["validation-predictions.csv"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(args.output_dir / "rf-vs-xgb-uncertainty.json", result)


if __name__ == "__main__":
    main()
