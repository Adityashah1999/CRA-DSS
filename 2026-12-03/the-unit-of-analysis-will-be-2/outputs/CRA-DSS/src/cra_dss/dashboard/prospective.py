"""Display provisional Phase 6 outputs alongside the frozen historical dashboard."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from cra_dss.dashboard.artifacts import FEATURE_LABELS, RF, ValidationRun
from cra_dss.dashboard.charts import BLUE, _style, map_chart, probability_history
from cra_dss.prospective.results import load_results
from cra_dss.prospective.spec import (
    DISCLAIMER, FEATURE_ORDER, FORECAST_FILE, LOWER, PROBABILITY, UPPER,
)

TAB_NAME = "2027 Experimental Forecast"


def _contribution_chart(frame: pd.DataFrame, label: str):
    plot = frame.assign(pct_points=frame["contribution"] * 100)
    return _style(alt.Chart(plot).mark_bar(color=BLUE).encode(
        x=alt.X("pct_points:Q", title=label, scale=alt.Scale(zero=True)),
        y=alt.Y("Feature:N", title=None, sort=alt.SortField("magnitude", order="descending")),
        tooltip=["Feature:N", alt.Tooltip("pct_points:Q", title="Percentage points", format=".2f")],
    ).properties(height=162))


@st.fragment
def show_prospective(directory: Path, historical: ValidationRun | None) -> None:
    st.subheader(TAB_NAME)
    st.warning(DISCLAIMER)
    try:
        results = load_results(directory)
    except (OSError, KeyError, TypeError, ValueError):
        st.info("The verified Phase 6 forecast files are unavailable.")
        return
    rows, manifest = results.rows, results.manifest
    coverage = manifest["coverage"]
    st.caption(
        f"Provisional · 2026 origin · Inputs available through {manifest['as_of']} · "
        f"Created {manifest['forecast_created_at_utc'][:10]} UTC"
    )
    selection, downloads = st.columns([2, 1], vertical_alignment="bottom")
    country = selection.selectbox(
        "2027 forecast country", rows["country_id"].tolist(),
        format_func=rows.set_index("country_id")["country_name"].__getitem__, key="phase6_country",
    )
    downloads.download_button(
        "Download forecast CSV", results.download, file_name=FORECAST_FILE, mime="text/csv",
        on_click="ignore",
    )
    row = rows.loc[rows["country_id"].eq(country)].iloc[0]
    scored = pd.notna(row[PROBABILITY])
    probability, category, uncertainty = st.columns([1.3, 0.8, 1.2])
    probability.metric("Estimated 2027 conflict probability", f"{row[PROBABILITY]:.2%}" if scored else "Unavailable")
    category.metric("Descriptive category", row["risk_category"])
    uncertainty.metric("90% bootstrap range", f"{row[LOWER]:.2%} to {row[UPPER]:.2%}" if scored else "Unavailable")
    st.caption(
        f"Random Forest · {manifest['model']['version']} · {coverage['scored']} of "
        f"{coverage['eligible']} roster countries scored. The range reflects variation under "
        "country-cluster resampling of the training cohort."
    )
    if not scored:
        reasons = (
            f"{FEATURE_LABELS[feature]} ({reason.replace('_', ' ')})"
            for feature, reason in (item.split("=", 1) for item in row["missing_inputs"].split("|"))
        )
        st.warning("Forecast unavailable. Missing inputs include " + ", ".join(reasons) + ".")

    map_column, history_column = st.columns([1.55, 1])
    with map_column:
        st.markdown("#### 2027 probability map")
        chart, mapped = map_chart(rows.rename(columns={PROBABILITY: RF}), country, prospective=True)
        st.altair_chart(chart, width="stretch", theme=None)
        for col, label, color in zip(st.columns(4),
                                     ("Low <20%", "Moderate 20–<50%", "High ≥50%", "Unavailable"),
                                     ("green", "orange", "red", "gray"), strict=True):
            col.badge(label, color=color)
        st.caption(f"{mapped} scored countries mapped · Natural Earth geometry. Hover for saved probabilities.")
    with history_column:
        st.markdown("#### Historical comparison")
        if pd.isna(row["lag_activity"]):
            st.write("2025 UCDP state-based conflict activity is unavailable.")
        else:
            activity = "recorded" if row["lag_activity"] == 1 else "absent in the release"
            st.write(f"2025 UCDP state-based conflict activity was {activity}.")
        st.caption("2014–2018 retrospective Random Forest validation probabilities")
        if historical is not None:
            history = historical.rows.loc[historical.rows["country_id"].eq(country)]
            if history[RF].notna().any():
                st.altair_chart(probability_history(history, list(range(2014, 2019)), 2027),
                                width="stretch", theme=None)
            else:
                st.info("No scored retrospective validation years for this country.")

    st.markdown("#### Random Forest feature attributions")
    global_column, local_column = st.columns(2)
    with global_column:
        summary = results.global_scores.assign(Feature=lambda table: table["feature"].map(FEATURE_LABELS))
        summary = summary.assign(contribution=summary["mean_abs_shap"], magnitude=summary["mean_abs_shap"])
        st.altair_chart(_contribution_chart(summary, "Mean absolute SHAP contribution (percentage points)"),
                        width="stretch", theme=None)
    with local_column:
        if scored:
            point = results.local.loc[results.local["country_id"].eq(country)].iloc[0]
            local = point[list(FEATURE_ORDER)].astype(float).rename(index=FEATURE_LABELS)
            bars = local.rename_axis("Feature").rename("contribution").reset_index()
            bars["magnitude"] = bars["contribution"].abs()
            st.altair_chart(_contribution_chart(bars, "Country SHAP contribution (percentage points)"),
                            width="stretch", theme=None)
            st.caption(f"Random Forest baseline {point['base_probability']:.2%}. "
                       f"The contributions sum to the country probability with that baseline.")
        else:
            st.info("Local Random Forest explanation unavailable for this country.")
    st.caption("TreeSHAP describes fitted model associations. Causal and intervention claims require independent evidence.")
    with st.expander("Data sources and forecast limitations"):
        st.markdown(
            "**Conflict history** · 2025 [UCDP v26.1](https://ucdp.uu.se/downloads/) · CC BY 4.0\n\n"
            "**Socioeconomic indicators** · 2024 GDP per capita and population, "
            "[World Bank WDI](https://data.worldbank.org/) snapshot 2026-11-11 · CC BY 4.0 with dataset terms\n\n"
            "**Governance indicators** · 2024 Electoral Democracy Index and Judicial Constraints on the "
            "Executive Index, [V-Dem Core v16](https://doi.org/10.23696/vdemds26) · CC BY-SA 4.0"
        )
        st.write(
            "The 2025 UCDP roster defines coverage. Complete inputs are required and geography can limit map display. "
            "Data revisions, shared regional shocks and changes in 2027 can affect accuracy. "
            "The 2014–2018 validation and Phase 1 2020–2025 test blocks have already been examined. "
            "2027 outcomes remain unobserved."
        )
        st.warning("Use country-level estimates with independent human review. "
                   "Decisions about people, interventions or resource allocation require additional evidence.")
