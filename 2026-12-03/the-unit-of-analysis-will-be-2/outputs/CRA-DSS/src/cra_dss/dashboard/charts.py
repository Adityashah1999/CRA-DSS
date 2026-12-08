"""Read-only visualizations of the verified evaluation outputs."""

import json
from pathlib import Path

import altair as alt
import pandas as pd

from cra_dss.dashboard.artifacts import FEATURE_LABELS, FORECAST_LABELS, RF, risk_band

INK = "#142C3B"
BLUE = "#16647A"
RISK_BANDS = ("Lower", "Moderate", "Higher", "Unavailable")
RISK_COLORS = ("#9ACCCA", "#EABD75", "#B4513E", "#E4EAEF")
MODEL_COLORS = ("#16647A", "#4E6EA9", "#718498", "#A9B6C0", "#C2CBD2")


def _style(chart):
    return chart.configure_view(stroke=None).configure_axis(
        labelColor=INK, titleColor=INK, gridColor="#EBEFF3", domainColor="#CED8E0",
    ).configure_legend(labelColor=INK, titleColor=INK, orient="bottom")


def map_chart(yearly: pd.DataFrame, selected_id: int, *,
              prospective: bool = False) -> tuple[alt.LayerChart, int]:
    """Colour Natural Earth features by the available Random Forest probability."""
    geography = json.loads(Path(__file__).with_name("world-map.json").read_bytes())
    mapped_rows = yearly.dropna(subset=["wb_code"]).drop_duplicates("wb_code", keep=False)
    by_code = mapped_rows.set_index("wb_code").to_dict("index")
    bands = ("Low", "Moderate", "High", "Unavailable") if prospective else RISK_BANDS
    band_labels = dict(zip(RISK_BANDS, bands, strict=True))
    polygons, points = [], []
    scored = 0
    for feature in geography["features"]:
        row = by_code.get(feature["id"], {})
        probability = row.get(RF)
        band = band_labels[risk_band(probability)]
        props = {
            "country": row.get("country_name", feature["properties"]["name"]),
            "band": band,
            "probability": f"{probability:.2%}" if band != "Unavailable" else "Unavailable",
            "selected": row.get("country_id") == selected_id,
        }
        scored += int(band != "Unavailable")
        if feature["geometry"]["type"] == "Point":
            longitude, latitude = feature["geometry"]["coordinates"]
            points.append({**props, "longitude": longitude, "latitude": latitude})
        else:
            polygons.append({**feature, "properties": props})

    scale = alt.Scale(domain=list(bands), range=list(RISK_COLORS))
    polygon_layer = alt.Chart().mark_geoshape().encode(
        color=alt.Color("properties.band:N", scale=scale, legend=None),
        stroke=alt.condition("datum.properties.selected", alt.value(INK), alt.value("#FFFFFF")),
        strokeWidth=alt.condition("datum.properties.selected", alt.value(1.5), alt.value(0.55)),
        tooltip=[
            alt.Tooltip("properties.country:N", title="Country"),
            alt.Tooltip("properties.probability:N", title="Random Forest probability"),
            alt.Tooltip("properties.band:N", title="Risk band"),
        ],
    )
    point_layer = alt.Chart(pd.DataFrame(points)).mark_circle(opacity=1, stroke="#FFFFFF").encode(
        longitude="longitude:Q",
        latitude="latitude:Q",
        color=alt.Color("band:N", scale=scale, legend=None),
        size=alt.condition("datum.selected", alt.value(82), alt.value(36)),
        tooltip=[
            alt.Tooltip("country:N", title="Country"),
            alt.Tooltip("probability:N", title="Random Forest probability"),
            alt.Tooltip("band:N", title="Risk band"),
        ],
    )
    scope = "provisional 2027" if prospective else "retrospective"
    chart = (polygon_layer + point_layer).project(type="equalEarth").properties(
        height=315, description=f"World map of {scope} Random Forest probability categories",
    )
    # Altair copies chart data during composition. Attach the geometry after styling the map.
    chart = _style(chart)
    chart.layer[0].data = alt.Data(values=polygons)
    return chart, scored


def probability_history(rows: pd.DataFrame, years: list[int], selected_year: int):
    series = pd.DataFrame({"target_year": years}).merge(rows[["target_year", RF]], how="left")
    series["segment"] = series[RF].isna().cumsum()
    available = series.dropna(subset=[RF])
    base = alt.Chart(available).encode(
        x=alt.X("target_year:Q", title="Target year", scale=alt.Scale(domain=[years[0] - 0.2, years[-1] + 0.2]),
                axis=alt.Axis(values=years, format="d", grid=False)),
        y=alt.Y(f"{RF}:Q", title="Probability", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", tickCount=3)),
        tooltip=[alt.Tooltip("target_year:Q", title="Target year", format="d"),
                 alt.Tooltip(f"{RF}:Q", title="Random Forest probability", format=".2%")],
    )
    lines = base.mark_line(color=BLUE, strokeWidth=2).encode(detail="segment:N")
    points = base.mark_point(filled=True, color=BLUE, opacity=1).encode(
        size=alt.condition(alt.datum.target_year == selected_year, alt.value(105), alt.value(48)),
    )
    return _style((lines + points).properties(height=124))


def observed_history(rows: pd.DataFrame, years: range):
    series = pd.DataFrame({"target_year": list(years)}).merge(rows[["target_year", "target"]], how="left")
    series["record"] = "UCDP"
    series["next_year"] = series["target_year"] + 1
    series["Observed UCDP outcome"] = series["target"].map(
        {0: "No conflict recorded", 1: "Conflict recorded"},
    ).fillna("No study row")
    chart = alt.Chart(series).mark_rect(stroke="#FFFFFF", strokeWidth=1).encode(
        x=alt.X("target_year:Q", title=None,
                scale=alt.Scale(domain=[years.start, years.stop], nice=False),
                axis=alt.Axis(values=[years.start, 2000, 2010, years.stop - 1],
                              format="d", grid=False, ticks=False)),
        x2="next_year:Q",
        y=alt.Y("record:N", title=None, axis=None),
        color=alt.Color(
            "Observed UCDP outcome:N", legend=None,
            scale=alt.Scale(
                domain=["Conflict recorded", "No conflict recorded", "No study row"],
                range=["#B4513E", "#A9CFCF", "#E4EAEF"],
            ),
        ),
        tooltip=[alt.Tooltip("target_year:O", title="Year"), "Observed UCDP outcome:N"],
    ).properties(height=57, width="container")
    return _style(chart)


def metric_chart(frame: pd.DataFrame, metric: str, label: str, upper: float):
    model_order = list(FORECAST_LABELS.values())
    bars = alt.Chart(frame).mark_bar(size=19, cornerRadiusEnd=3).encode(
        y=alt.Y("Forecast:N", sort=model_order, title=None, axis=alt.Axis(ticks=False, labelLimit=240)),
        x=alt.X(f"{metric}:Q", title=label, scale=alt.Scale(domain=[0, upper])),
        color=alt.Color("Forecast:N", legend=None, scale=alt.Scale(domain=model_order, range=MODEL_COLORS)),
        tooltip=["Forecast:N", alt.Tooltip(f"{metric}:Q", title=label, format=".4f")],
    ).properties(height=175)
    return _style(bars)


def global_shap_chart(summary: pd.DataFrame):
    frame = summary.assign(Feature=summary["feature"].map(FEATURE_LABELS))
    chart = alt.Chart(frame).mark_bar(color=BLUE, size=20, cornerRadiusEnd=3).encode(
        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X("mean_abs_shap_log_odds:Q", title="Mean absolute contribution (log-odds)"),
        tooltip=["Feature:N", alt.Tooltip("mean_abs_shap_log_odds:Q", title="Mean |SHAP|", format=".3f")],
    ).properties(height=180)
    return _style(chart)


def local_shap_chart(contributions: pd.Series):
    frame = contributions.rename_axis("feature").rename("contribution").reset_index()
    frame["Feature"] = frame["feature"].map(FEATURE_LABELS)
    frame["magnitude"] = frame["contribution"].abs()
    frame["Direction"] = frame["contribution"].ge(0).map({True: "Raises the margin", False: "Lowers the margin"})
    chart = alt.Chart(frame).mark_bar(cornerRadius=2).encode(
        y=alt.Y("Feature:N", sort=alt.SortField("magnitude", order="descending"), title=None,
                axis=alt.Axis(labelLimit=240)),
        x=alt.X("contribution:Q", title="Signed contribution (log-odds)", scale=alt.Scale(zero=True)),
        color=alt.Color("Direction:N", title=None, scale=alt.Scale(
            domain=["Raises the margin", "Lowers the margin"], range=["#B4513E", BLUE])),
        tooltip=["Feature:N", alt.Tooltip("contribution:Q", title="Contribution", format="+.3f")],
    ).properties(height=190)
    return _style(chart)
