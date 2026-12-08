"""Streamlit view of the fixed-vintage CRA-DSS validation release."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from cra_dss.dashboard.artifacts import (
    DOCS, FEATURE_GROUP_LABELS, FEATURE_LABELS, RF, Reference, ValidationRun,
    comparison_metrics, load_reference, load_validation, local_explanation, risk_band,
)
from cra_dss.dashboard.bundle import load_bundle
from cra_dss.dashboard.charts import (
    global_shap_chart, local_shap_chart, map_chart, metric_chart, observed_history, probability_history,
)
from cra_dss.dashboard.review import show_review


def _sidebar(reference: Reference, run: ValidationRun | None, *, deployed: bool,
             prospective: bool = False) -> tuple[int | None, int | None]:
    with st.sidebar:
        st.header("CRA-DSS")
        st.caption("Conflict Risk Assessment and Decision Support System")
        st.divider()
        if prospective:
            st.markdown("#### Historical validation")
        country_id = target_year = None
        if run is not None:
            labels = run.rows.groupby("country_id")["country_name"].last().sort_values(key=lambda x: x.str.casefold())
            ids = labels.index.tolist()
            example = reference.local_examples.loc[reference.local_examples["risk_percentile"].idxmax()]
            first_year, last_year = reference.manifest["target_year_bounds"]["validation"]
            default_id = int(example["country_id"])
            country_id = st.selectbox(
                "Country", ids, index=ids.index(default_id) if default_id in ids else 0,
                format_func=labels.__getitem__, key="country",
            )
            target_year = st.selectbox(
                "Target year", range(first_year, last_year + 1),
                index=int(example["target_year"]) - first_year,
                help="The end-of-year forecast origin is one calendar year earlier.", key="target_year",
            )
        elif not deployed:
            st.caption("Reference summary. Load local validation artifacts to select a country and year.")

        st.divider()
        st.markdown("#### Data vintage")
        sources = reference.manifest["input"]
        ucdp = sources["ucdp_sources"]["armed_conflict"]["version"]
        wdi = sources["indicator_sources"]["log_population"]["release"]
        vdem = sources["indicator_sources"]["vdem"]
        st.markdown(f"**UCDP** · v{ucdp}\n\n**World Bank WDI** · {wdi}\n\n"
                    f"**V-Dem** · {vdem['version']} ({vdem['release_month']})")
        st.caption("The source releases postdate the validation forecast origins.")
        st.markdown("#### Model version")
        st.write(reference.model_version)
        st.caption("Random Forest leads the full-feature validation comparison. TreeSHAP describes the XGBoost fit.")
        if deployed:
            with st.expander("Data sources and license"):
                st.markdown(
                    "Observed conflict and study coverage · [Uppsala Conflict Data Program](https://ucdp.uu.se/downloads/)\n\n"
                    "Socioeconomic inputs · World Bank [GDP per capita](https://data.worldbank.org/indicator/NY.GDP.PCAP.KD)"
                    " and [population](https://data.worldbank.org/indicator/SP.POP.TOTL)\n\n"
                    "Governance inputs · [Coppedge et al., V-Dem v16](https://doi.org/10.23696/vdemds26)\n\n"
                    "CRA-DSS derived data bundle · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)"
                )
    return country_id, target_year


def _show_country(reference: Reference, run: ValidationRun | None, country_id: int | None,
                  target_year: int | None, *, deployed: bool) -> None:
    if run is None:
        if deployed:
            st.info("Country-year probabilities and the map are unavailable because the deployment bundle could not be verified.")
        else:
            st.info(
                "Country forecasts and the risk map require the local Phase 2 panel and Phase 3 "
                "predictions. See Run Phase 4 in the project README for the launch command."
            )
        st.write("The Model validation and XGBoost SHAP tabs contain the verified reference summaries.")
        return

    country = run.rows.loc[run.rows["country_id"].eq(country_id)]
    name = country["country_name"].iloc[-1]
    case = country.loc[country["target_year"].eq(target_year)]
    probability = case[RF].iloc[0] if len(case) else None
    band = risk_band(probability)
    st.subheader(f"{name} · {target_year}")
    st.caption(f"Random Forest · Full feature set · {reference.model_version}")
    metrics = (
        ("Conflict probability", f"{probability:.2%}" if band != "Unavailable" else "Unavailable"),
        ("Risk band", band),
        ("Forecast origin", str(target_year - 1)),
        ("Target year", str(target_year)),
    )
    for column, (label, value) in zip(st.columns([1.35, 1.15, 1, 1]), metrics, strict=True):
        column.metric(label, value, border=True)
    if len(case):
        outcome = "Conflict recorded" if case["target"].iloc[0] == 1 else "No conflict recorded"
        st.caption(f"Observed UCDP target-year outcome · {outcome}")
    if band == "Unavailable":
        missing = case["missing_inputs"].iloc[0] if len(case) else ""
        reason = f"Missing inputs include {missing}." if missing else "There is no scored row for this country-year."
        st.warning(f"Random Forest probability unavailable. {reason}")

    map_column, trends = st.columns([1.55, 1], gap="medium")
    with map_column.container(border=True):
        st.markdown(f"### Conflict probability map · {target_year}")
        yearly = run.rows.loc[run.rows["target_year"].eq(target_year)]
        chart, mapped = map_chart(yearly, country_id)
        st.altair_chart(chart, width="stretch", theme=None)
        legend = st.columns([1, 1.35, 1, 1.13])
        for column, (label, color) in zip(
            legend, (("Lower <20%", "green"), ("Moderate 20–<50%", "orange"),
                     ("Higher ≥50%", "red"), ("Unavailable", "gray")), strict=True,
        ):
            column.badge(label, color=color)
        st.caption(
            f"{yearly[RF].notna().sum()} of {len(yearly)} eligible countries scored · "
            f"{mapped} scored countries mapped. Bands are descriptive, and dots mark small states."
        )
        st.caption("Made with Natural Earth. Generalized boundaries are for geographic context.")

    with trends.container(border=True):
        st.markdown("### Historical profile")
        st.caption("Random Forest probabilities by target year")
        start, end = reference.manifest["target_year_bounds"]["validation"]
        st.altair_chart(probability_history(country, list(range(start, end + 1)), target_year),
                        width="stretch", theme=None)
        missing_years = sorted(set(range(start, end + 1)) - set(country.loc[country[RF].notna(), "target_year"]))
        if missing_years:
            st.caption("Probability unavailable in " + ", ".join(map(str, missing_years)) + ".")
        st.caption("Observed UCDP occurrence in the study panel")
        start = reference.manifest["target_year_bounds"]["train"][0]
        history = run.outcomes.loc[run.outcomes["country_id"].eq(country_id)]
        st.altair_chart(observed_history(history, range(start, end + 1)), width="stretch", theme=None)
        st.caption("Red · Conflict recorded   |   Teal · No conflict recorded   |   Grey · No study row")


@st.fragment
def _show_validation(reference: Reference) -> None:
    st.subheader("Matched chronological validation")
    val = reference.metrics["validation"]
    train = reference.metrics["train"]
    st.caption(f"{train['rows']:,} training rows · {val['rows']:,} validation rows · {val['positives']} validation positives")
    group = st.selectbox("Feature set", list(FEATURE_GROUP_LABELS), format_func=FEATURE_GROUP_LABELS.__getitem__)
    frame = comparison_metrics(reference, group)
    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        st.markdown("### Average Precision")
        st.caption("Higher scores indicate better ranking of active conflict years.")
        st.altair_chart(metric_chart(frame, "average_precision", "Average Precision", 1),
                        width="stretch", theme=None)
    with right.container(border=True):
        st.markdown("### Brier score")
        st.caption("Lower scores indicate lower mean squared probability error.")
        st.altair_chart(metric_chart(frame, "brier_score", "Brier score", 0.2),
                        width="stretch", theme=None)
    columns = {"average_precision": "Average Precision", "brier_score": "Brier score",
               "expected_calibration_error": "Calibration error (ECE)", "mean_probability": "Mean probability"}
    display = frame.set_index("Forecast")[list(columns)].rename(columns=columns)
    st.table(display.map("{:.4f}".format), border="horizontal")
    st.caption("The benchmarks and learners use the same validation rows. The 2020–2025 test years are outside this release.")
    with st.expander("Reliability diagram · full feature set"):
        st.image(str(DOCS / "phase3-reference" / "figures" / "reliability.svg"),
                 caption="Phase 3 probability calibration by fixed-width bin.")


def _show_local(label: str, base: float, margin: float, probability: float, contributions: pd.Series) -> None:
    st.write(label)
    st.metric("XGBoost probability", f"{probability:.2%}")
    st.altair_chart(local_shap_chart(contributions), width="stretch", theme=None)
    st.caption(f"Base margin {base:+.3f} · Predicted margin {margin:+.3f} log-odds")


def _show_shap(reference: Reference, run: ValidationRun | None, country_id: int | None,
               target_year: int | None) -> None:
    st.subheader("XGBoost explanations")
    st.caption(
        "This tab explains the full-feature XGBoost fit. The country assessment and map use "
        "Random Forest. SHAP describes contributions to the fitted model in log-odds."
    )
    global_column, local_column = st.columns(2, gap="medium")
    with global_column.container(border=True):
        st.markdown("### Global importance")
        st.caption(f"Mean absolute XGBoost contribution on {reference.shap_checks['rows']:,} validation rows.")
        st.altair_chart(global_shap_chart(reference.global_shap), width="stretch", theme=None)
    with local_column.container(border=True):
        st.markdown("### Local explanation")
        row = local_explanation(run, country_id, target_year) if run is not None else None
        if row is not None:
            name = run.rows.loc[run.rows["country_id"].eq(country_id), "country_name"].iloc[-1]
            _show_local(f"{name} · {target_year} target", row["base_log_odds"], row["prediction_log_odds"],
                        row["predicted_probability"], row[list(FEATURE_LABELS)])
        else:
            if run is not None:
                st.info(run.shap_notice or "An XGBoost explanation is unavailable for the selected country-year.")
            examples = dict(tuple(reference.local_examples.groupby("risk_percentile")))
            example_key = st.selectbox(
                "Published XGBoost example", list(examples),
                format_func=lambda k: f"{examples[k]['country_name'].iloc[0]} · {examples[k]['target_year'].iloc[0]}",
            )
            example = examples[example_key]
            case = example.iloc[0]
            st.caption(f"Phase 3 published case at the {example_key:.0%} predicted risk percentile.")
            _show_local(f"{case['country_name']} · {case['target_year']} target", case["base_log_odds"],
                        case["prediction_log_odds"], case["predicted_probability"],
                        example.set_index("feature")["shap_log_odds"])
    st.caption("Correlated inputs may share attribution. Intervention effects require independent evidence.")


def _local_run(reference: Reference) -> ValidationRun | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-run", type=Path, help="Completed Phase 2 run directory.")
    parser.add_argument("--phase3-run", type=Path, help="Completed Phase 3 validation run directory.")
    options = parser.parse_args()
    if options.phase2_run is not None and options.phase3_run is not None:
        try:
            return load_validation(options.phase2_run, options.phase3_run, reference)
        except FileNotFoundError as error:
            st.warning(f"A local run file is missing ({Path(error.filename).name}). Showing the reference summaries.")
        except (OSError, KeyError, ValueError) as error:
            st.warning(f"Country-year artifacts failed verification. {error}")
    elif options.phase2_run is not None or options.phase3_run is not None:
        st.warning("Supply both local run folders to enable country-year views.")
    return None


def main(*, deployment_bundle: Path | None = None, forecast_directory: Path | None = None) -> None:
    st.set_page_config(page_title="CRA-DSS · Retrospective conflict risk", layout="wide", initial_sidebar_state="expanded")
    deployed = deployment_bundle is not None
    scope = "Fixed-vintage retrospective research demonstration" if deployed else "Fixed-vintage retrospective analysis"
    if forecast_directory is not None:
        scope = "Experimental research demonstration"
    st.badge(scope, color="blue")
    st.title("Country-year conflict risk assessment")
    availability = "No live forecasting" if deployed else "Real-time performance unverified"
    if forecast_directory is not None:
        availability = "Separate provisional 2027 experiment"
    st.caption(f"Next-year state-based armed conflict occurrence · Validation targets 2014–2018 · {availability}")
    try:
        reference = load_reference()
    except (OSError, KeyError, ValueError):
        st.error("The checked-in Phase 3 reference files could not be loaded. Open the app from the complete project checkout.")
        return
    if deployment_bundle is None:
        run = _local_run(reference)
    else:
        try:
            run = load_bundle(deployment_bundle, reference)
        except (BadZipFile, OSError, KeyError, TypeError, ValueError):
            run = None

    country_id, target_year = _sidebar(
        reference, run, deployed=deployed, prospective=forecast_directory is not None,
    )
    labels = ["Country overview", "Model validation", "XGBoost SHAP", "Human review"]
    if forecast_directory is not None:
        from cra_dss.dashboard.prospective import TAB_NAME, show_prospective

        labels.append(TAB_NAME)
    overview, models, explanations, review, *forecast = st.tabs(labels)
    with overview:
        _show_country(reference, run, country_id, target_year, deployed=deployed)
    with models:
        _show_validation(reference)
    with explanations:
        _show_shap(reference, run, country_id, target_year)
    with review:
        show_review(country_id, target_year)
    if forecast:
        with forecast[0]:
            show_prospective(forecast_directory, run)


if __name__ == "__main__":
    main()
