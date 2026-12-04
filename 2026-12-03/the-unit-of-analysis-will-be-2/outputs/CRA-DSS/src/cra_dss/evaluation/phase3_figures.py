"""Export vector and print-resolution plots from the Phase 3 validation run."""

from io import StringIO
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib import rc_context
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from cra_dss.features.historical import TARGET
from cra_dss.models.phase3 import PRIMARY_GROUP

_MODELS = {
    "xgboost": ("XGBoost", "#0072B2", "-"),
    "logistic_regression": ("Logistic Regression", "#A44900", "--"),
    "random_forest": ("Random Forest", "#008060", "-."),
    "persistence": ("Persistence", "#54575B", ":"),
}
_FEATURE_NAMES = {
    "lag_activity": "Historical conflict activity",
    "log_gdp_per_capita": "Log GDP per capita",
    "log_population": "Log population",
    "v2x_polyarchy": "Electoral democracy",
    "v2x_jucon": "Judicial constraints",
}
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#25323E",
    "text.color": "#182330",
    "grid.color": "#D8DDE3",
    "svg.fonttype": "none",
    "svg.hashsalt": "cra-dss-phase3",
}


def _save(fig: Figure, directory: Path, stem: str) -> None:
    FigureCanvasAgg(fig)
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    lines = "\n".join(line.rstrip() for line in svg.getvalue().splitlines())
    (directory / f"{stem}.svg").write_text(lines + "\n", encoding="utf-8", newline="\n")
    fig.savefig(directory / f"{stem}.png", dpi=300)


def _precision_recall(predictions: pd.DataFrame, metrics: dict) -> Figure:
    fig = Figure(figsize=(6.6, 4.55), layout="constrained")
    ax = fig.subplots()
    y = predictions[TARGET].astype(int)
    for model, (label, color, style) in _MODELS.items():
        if model == "persistence":
            column, scores = model, metrics["controls"][model]
        else:
            column, scores = f"{PRIMARY_GROUP}_{model}", metrics["models"][PRIMARY_GROUP][model]
        precision, recall, _ = precision_recall_curve(y, predictions[column])
        ax.step(recall, precision, where="post", label=f"{label} (AP {scores['average_precision']:.3f})",
                color=color, linestyle=style, linewidth=1.8)
    ax.axhline(y.mean(), color="#757D86", linewidth=1, linestyle=(0, (5, 4)),
               label=f"Validation prevalence ({y.mean():.3f})")
    ax.set(title=f"Precision–recall | matched validation, n = {len(y):,}",
           xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(axis="y", alpha=0.65)
    ax.legend(loc="lower left", fontsize=8.5)
    return fig


def _reliability(calibration: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(6.6, 4.9), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="#757D86", linestyle=(0, (5, 4)), linewidth=1, label="Ideal")
    for model, (label, color, style) in _MODELS.items():
        group = "benchmark" if model == "persistence" else PRIMARY_GROUP
        bins = calibration.loc[calibration["feature_group"].eq(group)
                               & calibration["model"].eq(model) & calibration["rows"].gt(0)]
        if model != "persistence":
            ax.plot(bins["mean_probability"], bins["observed_rate"], label=label, color=color,
                    linestyle=style, linewidth=1.6)
        ax.scatter(bins["mean_probability"], bins["observed_rate"],
                   s=8 + 11 * np.sqrt(bins["rows"]), color=color,
                   alpha=0.75, edgecolors="white", linewidths=0.6,
                   label=label if model == "persistence" else None)
    ax.set(title="Reliability | ten equal-width probability bins",
           xlabel="Mean predicted probability", ylabel="Observed conflict rate",
           xlim=(-0.04, 1.04), ylim=(-0.04, 1.04), aspect="equal")
    ax.grid(alpha=0.65)
    ax.legend(loc="lower right", fontsize=8.5, markerscale=0.65)
    fig.supxlabel("Marker area increases with bin support. Empty bins are omitted.", fontsize=8.5)
    return fig


def _global_shap(summary: pd.DataFrame, rows: int) -> Figure:
    fig = Figure(figsize=(6.6, 3.55), layout="constrained")
    ax = fig.subplots()
    labels = summary["feature"].map(_FEATURE_NAMES)
    bars = ax.barh(labels, summary["mean_abs_shap_log_odds"], color="#0072B2", height=0.63)
    ax.invert_yaxis()
    ax.margins(x=0.16)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax.set(title=f"XGBoost global SHAP | matched validation, n = {rows:,}",
           xlabel="Mean absolute SHAP contribution (log-odds)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.65)
    return fig


def _local_shap(cases: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(7.2, 6.55), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    fig.suptitle("XGBoost local SHAP | two validation risk percentiles", fontsize=13)
    width = len(_FEATURE_NAMES)
    endpoints = []
    for ax, (percentile, case) in zip(axes, cases.groupby("risk_percentile"), strict=True):
        case = case.sort_values("shap_log_odds", key=abs, ascending=False, kind="stable")
        example = case.iloc[0]
        contributions = case["shap_log_odds"].to_numpy()
        starts = example["base_log_odds"] + np.r_[0.0, np.cumsum(contributions[:-1])]
        ends = starts + contributions
        final = example["prediction_log_odds"]
        endpoints.extend([*starts, *ends, final])
        levels = np.arange(width)
        ax.barh(levels, contributions, left=starts, height=0.55,
                color=np.where(contributions >= 0, "#0072B2", "#A44900"))
        for level, (end, change) in enumerate(zip(ends, contributions, strict=True)):
            ax.text(1.02, level, f"{change:+.3f}", va="center", ha="left", fontsize=9,
                    transform=ax.get_yaxis_transform())
            if level < width - 1:
                ax.vlines(end, level + 0.28, level + 0.72,
                          colors="#757D86", linewidth=0.8)
        ax.set_yticks(levels, case["feature"].map(_FEATURE_NAMES))
        ax.invert_yaxis()
        ax.axvline(example["base_log_odds"], color="#757D86", linestyle=":", linewidth=1.2)
        ax.axvline(final, color="#182330", linestyle="--", linewidth=1.2)
        ax.set_title(f"{percentile:.0%} risk percentile | {example['country_name']}, "
                     f"{example['target_year']} target | p = {example['predicted_probability']:.3f}",
                     loc="left", fontsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.65)
    low, high = min(endpoints), max(endpoints)
    pad = max(0.1, 0.06 * (high - low))
    axes[-1].set_xlim(low - pad, high + pad)
    axes[-1].set_xlabel("Cumulative model contribution (log-odds)")
    fig.supxlabel("Dotted line marks the base margin. Dashed line marks the predicted margin.", fontsize=8.5)
    return fig


def write_figures(directory: Path, predictions: pd.DataFrame, metrics: dict,
                  calibration: pd.DataFrame, global_shap: pd.DataFrame, local_shap: pd.DataFrame) -> None:
    directory.mkdir()
    with rc_context(_STYLE):
        _save(_precision_recall(predictions, metrics), directory, "precision-recall")
        _save(_reliability(calibration), directory, "reliability")
        _save(_global_shap(global_shap, len(predictions)), directory, "shap-global")
        _save(_local_shap(local_shap), directory, "shap-local")
