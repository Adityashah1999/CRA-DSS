"""Fixed-bin reliability diagnostics for matched binary outcomes."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

BIN_EDGES = np.arange(11) / 10


def probability_scores(target: pd.Series, probabilities: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Score probabilities and return bin supports, means, and outcome rates."""
    if not target.isin([0, 1]).all() or target.nunique() != 2:
        raise ValueError("Probability comparisons require observed outcomes in both classes.")
    y = target.to_numpy(dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected one finite probability in [0, 1] per outcome.")

    # Interior edges start the next bin. The last bin also contains probability 1.
    bin_ids = np.searchsorted(BIN_EDGES[1:-1], p, side="right")
    n_bins = len(BIN_EDGES) - 1
    count = np.bincount(bin_ids, minlength=n_bins)
    bins = pd.DataFrame({
        "bin_lower": BIN_EDGES[:-1].round(1),
        "bin_upper": BIN_EDGES[1:].round(1),
        "rows": count,
        "mean_probability": np.bincount(bin_ids, weights=p, minlength=n_bins),
        "observed_rate": np.bincount(bin_ids, weights=y, minlength=n_bins),
    })
    bins[["mean_probability", "observed_rate"]] = (
        bins[["mean_probability", "observed_rate"]].div(bins["rows"].replace(0, np.nan), axis=0)
    )
    gap = (bins["mean_probability"] - bins["observed_rate"]).abs()
    return {
        "average_precision": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p, pos_label=1)),
        "mean_probability": float(p.mean()),
        "mean_probability_minus_prevalence": float(p.mean() - y.mean()),
        "expected_calibration_error": float((gap * bins["rows"]).sum() / len(y)),
    }, bins
