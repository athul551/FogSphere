"""FOG INTELLIGENCE — terminal-style Streamlit dashboard.

Renders the fog-risk dashboard using live weather conditions, station-history
features, and the saved model bundle. Live-weather handling and risk bands
come from the shared ``prediction`` package so this dashboard and the FastAPI
service stay consistent.
"""

import joblib
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from pathlib import Path

from prediction.features import (
    LiveConditions,
    build_live_prediction_row,
    compass,
    summarize_conditions,
)
from prediction.predict import predict_fog
from prediction.risk import RISK_DISCLAIMER, age_text, data_freshness, risk_advisory
from prediction.model_compat import ModelCompatibilityError, validate_model_compatibility
from training.feature_engineering import build_forecast_dataset
from training.preprocess import load_observations

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "weather_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "fog_forecast.joblib"
LIVE_WEATHER_URL = "https://wttr.in"

# --------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------

CSS = """
<style>
:root {
  --tbg: #0a0f0d;
  --tpanel: #0f1513;
  --tborder: #22302a;
  --taccent: #4ade80;
  --tcyan: #67e8f9;
  --tamber: #fbbf24;
  --tred: #f87171;
  --tdim: #6b7280;
  --ttext: #d1d5db;
}
html, body, .stApp, [class*="st-"], [data-testid="stSidebar"] * {
  font-family: "JetBrains Mono", "Fira Code", "Cascadia Mono", "Consolas", "Courier New", monospace;
}
[data-testid="stAppViewContainer"] { background: var(--tbg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0c1210; border-right: 1px solid var(--tborder); }
[data-testid="stSidebar"] hr { border-color: var(--tborder); }
.block-container { padding-top: 1.4rem; }
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--tpanel);
  border: 1px solid var(--tborder) !important;
  border-radius: 6px;
  padding: 0.2rem 0.6rem 0.4rem;
}
[data-testid="stVerticalBlockBorderWrapper"] > div { gap: 0.2rem; }

.tpanel {
  background: var(--tpanel);
  border: 1px solid var(--tborder);
  border-radius: 6px;
  padding: 14px 18px 16px;
  margin-bottom: 14px;
}
.tpanel-title {
  font-size: 12px;
  letter-spacing: 3px;
  text-transform: uppercase;
  color: var(--tcyan);
  border-bottom: 1px dashed var(--tborder);
  padding-bottom: 6px;
  margin-bottom: 10px;
}
.tpanel-title.center { text-align: center; border-bottom: none; padding-bottom: 0; margin-bottom: 0; }
.tpanel-title.center .big {
  display: block;
  font-size: 30px;
  letter-spacing: 8px;
  color: var(--taccent);
  font-weight: 700;
  margin-top: 2px;
}
.tpanel-title.center .sub {
  display: block;
  letter-spacing: 2px;
  color: var(--ttext);
  font-size: 12px;
  margin-top: 4px;
}
.tpanel-body { color: var(--ttext); font-size: 13px; }

.metric-box {
  background: #0c120f;
  border: 1px solid var(--tborder);
  border-radius: 4px;
  padding: 12px 14px;
  text-align: center;
}
.metric-label { color: var(--tdim); font-size: 11px; letter-spacing: 2px; }
.metric-value { color: var(--taccent); font-size: 30px; font-weight: 700; margin: 4px 0 2px; }
.metric-sub { color: var(--ttext); font-size: 12px; }
.metric-box.small .metric-value { font-size: 22px; }

.chip {
  display: inline-block;
  padding: 2px 12px;
  border-radius: 10px;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 1px;
}
.chip.VERYLOW { color: #4ade80; background: rgba(74, 222, 128, 0.12); }
.chip.LOW { color: #a3e635; background: rgba(163, 230, 53, 0.12); }
.chip.MODERATE { color: #fbbf24; background: rgba(251, 191, 36, 0.12); }
.chip.HIGH { color: #fb923c; background: rgba(251, 146, 60, 0.12); }
.chip.CRITICAL { color: #ef4444; background: rgba(239, 68, 68, 0.16); }

.gauge { padding: 6px 4px 0; }
.gauge-labels { display: flex; justify-content: space-between; font-size: 11px; letter-spacing: 2px; color: var(--tdim); }
.gauge-track {
  position: relative;
  height: 8px;
  margin: 6px 0 10px;
  border-radius: 4px;
  background: linear-gradient(to right, #4ade80 0%, #fbbf24 55%, #f87171 100%);
}
.gauge-marker {
  position: absolute;
  top: -4px;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: #e5e7eb;
  border: 3px solid var(--tbg);
  transform: translateX(-50%);
  box-shadow: 0 0 8px rgba(74, 222, 128, 0.7);
}
.note { color: var(--tdim); font-size: 11px; }
.sim-result {
  text-align: center;
  padding: 10px 12px;
  border: 1px solid var(--tborder);
  border-radius: 4px;
  background: #0c120f;
}
.sim-result .val { font-size: 26px; font-weight: 700; color: var(--taccent); }
.advisory { font-size: 13px; color: var(--ttext); }
.advisory .warn { color: var(--tamber); }
"""


def panel(title: str, inner_html: str, icon: str = "") -> None:
    st.markdown(f'<div class="tpanel"><div class="tpanel-title">{icon} {title}</div>'
                f'<div class="tpanel-body">{inner_html}</div></div>', unsafe_allow_html=True)


def header_panel(location: str, stamp: str) -> None:
    st.markdown(
        f'<div class="tpanel"><div class="tpanel-title center">'
        f'🌫️ FOG INTELLIGENCE'
        f'<span class="big">{location}</span>'
        f'<span class="sub">{stamp}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def chart_panel(title: str, fig: go.Figure, icon: str = "", note: str = "") -> None:
    with st.container(border=True):
        note_html = f' <span class="note">{note}</span>' if note else ""
        st.markdown(f'<div class="tpanel-title">{icon} {title}{note_html}</div>', unsafe_allow_html=True)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def chip(level: str) -> str:
    key = str(level).replace(" ", "").upper()
    if key not in {"VERYLOW", "LOW", "MODERATE", "HIGH", "CRITICAL"}:
        key = "VERYLOW"
    return f'<span class="chip {key}">{level}</span>'


def metric_box(label: str, value: str, sub: str = "", small: bool = False) -> str:
    cls = "metric-box small" if small else "metric-box"
    return (f'<div class="{cls}"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f'<div class="metric-sub">{sub}</div></div>')


def style_fig(fig: go.Figure, height: int = 250) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Consolas, monospace", color="#9ca3af", size=12),
        margin=dict(l=10, r=10, t=10, b=10),
        height=height,
        showlegend=False,
    )
    fig.update_xaxes(gridcolor="#1b2420", linecolor="#22302a")
    fig.update_yaxes(gridcolor="#1b2420", linecolor="#22302a")
    return fig


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

@st.cache_data
def load_data() -> pd.DataFrame:
    observations, _ = load_observations(DATA_PATH)
    return build_forecast_dataset(observations)


@st.cache_resource
def load_bundle() -> dict:
    bundle = joblib.load(MODEL_PATH)
    validate_model_compatibility(bundle)
    return bundle


def select_reference_observation(
    station_data: pd.DataFrame, forecast_time: pd.Timestamp
) -> pd.DataFrame:
    """Select a past observation matching today's calendar conditions."""
    available = station_data[station_data["DATE"] < forecast_time.normalize()].copy()
    if available.empty:
        raise ValueError("No historical observations are available for this station")

    same_calendar_day = available[
        (available["DATE"].dt.month == forecast_time.month)
        & (available["DATE"].dt.day == forecast_time.day)
    ].copy()
    candidates = same_calendar_day if not same_calendar_day.empty else available
    if same_calendar_day.empty:
        target_day = forecast_time.dayofyear
        day_distance = (candidates["DATE"].dt.dayofyear - target_day).abs()
        candidates = candidates.assign(
            day_distance=day_distance.clip(upper=366 - day_distance)
        )
    else:
        candidates = candidates.assign(day_distance=0)

    candidates = candidates.assign(
        hour_distance=(candidates["DATE"].dt.hour - forecast_time.hour).abs()
    )
    return (
        candidates.sort_values(["day_distance", "hour_distance", "DATE"],
                               ascending=[True, True, False])
        .iloc[[0]]
        .drop(columns=["day_distance", "hour_distance"])
    )


@st.cache_data(ttl=600)
def load_live_weather(latitude: float, longitude: float) -> dict:
    """Read current weather from wttr.in for the selected station."""
    response = requests.get(
        f"{LIVE_WEATHER_URL}/{latitude},{longitude}",
        params={"format": "j1"},
        headers={"User-Agent": "FogSphere/1.0"},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    conditions = payload.get("current_condition")
    if not conditions:
        raise ValueError("Live weather response did not contain current conditions")
    current = conditions[0]
    temperature = float(current["temp_C"])
    humidity = float(current["humidity"])
    relative_humidity = humidity / 100
    gamma = (
        17.625 * temperature / (243.04 + temperature)
        + np.log(relative_humidity)
    )
    dew_point = 243.04 * gamma / (17.625 - gamma)
    return {
        "time": pd.Timestamp.now().floor("h"),
        "temperature": temperature,
        "relative_humidity": humidity,
        "dew_point_temperature": dew_point,
        "wind_speed": float(current["windspeedKmph"]) / 3.6,
        "wind_direction": float(current["winddirDegree"]),
        "station_level_pressure": float(current["pressure"]),
        "visibility": float(current["visibility"]) * 1000,
    }


def build_live_conditions(latitude: float, longitude: float) -> LiveConditions:
    """Fetch live weather for a coordinate and normalize it."""

    response = requests.get(
        f"{LIVE_WEATHER_URL}/{latitude},{longitude}",
        params={"format": "j1"},
        headers={"User-Agent": "FogSphere/1.0"},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    current = payload.get("current_condition", [None])[0]
    if current is None:
        raise ValueError("Live weather response did not contain current conditions")
    from prediction.features import conditions_from_provider

    observed_at = pd.Timestamp.now(tz="UTC").floor("h")
    provider_payload = {
        "temperature": current.get("temp_C"),
        "relative_humidity": current.get("humidity"),
        "wind_speed": float(current["windspeedKmph"]) / 3.6,
        "wind_direction": current.get("winddirDegree"),
        "pressure": current.get("pressure"),
        "visibility": float(current["visibility"]) * 1000,
        "cloud_cover": current.get("cloudcover"),
        "precipitation": current.get("precipMM"),
        "observed_at": observed_at.isoformat(),
    }
    return conditions_from_provider(provider_payload, "wttr.in")


@st.cache_data
def feature_contributions(_bundle_key: str) -> dict:
    """Aggregate model feature importances into human-readable groups."""
    bundle = load_bundle()
    rf = bundle["models"][bundle["horizons"][0]].named_steps["model"]
    importance = dict(zip(bundle["features"], rf.feature_importances_))
    groups = [
        ("Temperature", ["temperature"]),
        ("Dew point depression", ["dew_point_depression"]),
        ("Temp/dew difference", ["temp_dew_difference"]),
        ("Humidity", ["relative_humidity"]),
        ("Wind", ["wind_speed", "wind_direction"]),
        ("Pressure", ["station_level_pressure"]),
        ("Elevation", ["ELEVATION"]),
        ("Time of day", ["hour", "hour_sin", "hour_cos"]),
        ("Season", ["month", "month_sin", "month_cos", "day", "day_of_year", "year"]),
        ("Humidity × temp", ["humidity_temp"]),
        ("Location", ["LATITUDE", "LONGITUDE"]),
    ]
    contributions = {}
    for label, bases in groups:
        total = sum(value for feature, value in importance.items()
                    if feature in bases or any(feature.startswith(base + "_") for base in bases))
        if total > 0:
            contributions[label] = total
    return dict(sorted(contributions.items(), key=lambda item: item[1], reverse=True))


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------

st.set_page_config(page_title="FOG INTELLIGENCE", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

try:
    data = load_data()
    bundle = load_bundle()
except (OSError, EOFError, ValueError, KeyError, ImportError, AttributeError,
        pickle.UnpicklingError, ModelCompatibilityError) as error:
    st.error(f"Dashboard data is unavailable: {error}")
    st.stop()

stations = sorted(data["Station_name"].dropna().unique())
station = st.sidebar.selectbox("📍 Location", stations,
                               index=stations.index("KODAIKANAL") if "KODAIKANAL" in stations else 0)
station_data = data[data["Station_name"] == station].copy()
station_data = station_data.sort_values("DATE")

try:
    latitude = float(station_data["LATITUDE"].iloc[-1])
    longitude = float(station_data["LONGITUDE"].iloc[-1])
    conditions = build_live_conditions(latitude, longitude)
    row, forecast_time = build_live_prediction_row(station_data, conditions)
except (ValueError, KeyError, requests.RequestException) as error:
    st.error(f"Live weather is unavailable: {error}")
    st.stop()

freshness = data_freshness(conditions.observed_at)
stamp = forecast_time.strftime("%d %b %Y · %H:%M").upper()
st.sidebar.markdown(
    f"**Live conditions:** {stamp} · {freshness['label']} ({age_text(freshness['age_minutes'])})"
)

predictions = {h: predict_fog(row, station, h, bundle) for h in bundle["horizons"]}
p1 = predictions[1]

# --- Header ---------------------------------------------------------------
header_panel(station, stamp)

# --- Headline metrics -----------------------------------------------------
visibility_value = row["visibility"].iloc[0]
if pd.isna(visibility_value):
    visibility_text, visibility_band = "—", "N/A"
    vis_percentile = None
else:
    visibility_text = f"{visibility_value:g}"
    history = station_data["visibility"].dropna()
    vis_percentile = float((history <= visibility_value).mean() * 100)
    visibility_band = "HIGH" if vis_percentile < 25 else "MODERATE" if vis_percentile < 50 else "LOW"

prediction_status = p1.get("status") or "ok"
fog_probability = p1.get("fog_probability")
risk_level_value = p1.get("risk")
predicted_fog = p1.get("predicted_fog")
threshold_value = p1.get("threshold")

if prediction_status != "ok" or fog_probability is None:
    status = (
        "INSUFFICIENT HISTORY"
        if prediction_status == "insufficient_history"
        else "OUT OF DISTRIBUTION"
        if prediction_status == "out_of_distribution"
        else "UNAVAILABLE"
    )
    status_icon = "🔴"
else:
    status = "FOG LIKELY" if predicted_fog else "NO FOG"
    status_icon = "🟠" if predicted_fog else "🟢"

columns = st.columns(3)
columns[0].markdown(
    metric_box("FOG RISK", f"{fog_probability:.0%}" if fog_probability is not None else "—", chip(risk_level_value) if risk_level_value else chip("VERY LOW"), small=True),
    unsafe_allow_html=True,
)
columns[1].markdown(
    metric_box("VISIBILITY", visibility_text, chip(visibility_band) + ' <span class="note">encoded units</span>', small=True),
    unsafe_allow_html=True,
)
columns[2].markdown(
    metric_box("STATUS", f"{status_icon} {status}", f"next-observation threshold {f'{threshold_value:.0%}' if threshold_value is not None else 'n/a'}", small=True),
    unsafe_allow_html=True,
)

# --- Timeline -------------------------------------------------------------
timeline = go.Figure(go.Scatter(
    x=[f"{(forecast_time.hour + h) % 24:02d}:00" for h in bundle["horizons"]],
    y=[float(predictions[h]["fog_probability"]) if predictions[h]["fog_probability"] is not None else 0.0 for h in bundle["horizons"]],
    mode="lines+markers",
    line=dict(color="#4ade80", width=2),
    marker=dict(size=9, color="#67e8f9"),
))
timeline.add_hline(y=float(p1.get("threshold") or 0.0), line_dash="dot", line_color="#6b7280")
chart_panel("FOG RISK TIMELINE", style_fig(timeline, 240), icon="📈",
            note="horizon = next 1 / 3 / 6 observations · dashed line = decision threshold")

# --- Weather conditions ---------------------------------------------------
conditions_summary = summarize_conditions(conditions)
temp = row["temperature"].iloc[0]
humidity = row["relative_humidity"].iloc[0]
dew_point = row["dew_point_temperature"].iloc[0]
wind_speed = row["wind_speed"].iloc[0]
wind_dir = compass(row["wind_direction"].iloc[0])
elevation = row["ELEVATION"].iloc[0]

def fmt(value):
    return "—" if pd.isna(value) else f"{value:g}"
weather_row1 = st.columns(3)
weather_row1[0].markdown(metric_box("🌡 Temperature", f"{fmt(temp)}°C", "air temperature", small=True), unsafe_allow_html=True)
weather_row1[1].markdown(metric_box("💧 Humidity", f"{fmt(humidity)}%", "relative humidity", small=True), unsafe_allow_html=True)
weather_row1[2].markdown(metric_box("🌫 Dew Point", f"{fmt(dew_point)}°C", "dew point temperature", small=True), unsafe_allow_html=True)
weather_row2 = st.columns(3)
weather_row2[0].markdown(metric_box("💨 Wind", f"{fmt(wind_speed)} m/s", "wind speed", small=True), unsafe_allow_html=True)
weather_row2[1].markdown(metric_box("🧭 Direction", wind_dir, f"{fmt(row['wind_direction'].iloc[0])}°", small=True), unsafe_allow_html=True)
elevation_text = "—" if pd.isna(elevation) else f"{elevation:,.0f}"
weather_row2[2].markdown(metric_box("⛰ Elevation", f"{elevation_text} m", "station elevation", small=True), unsafe_allow_html=True)

# --- Why this prediction --------------------------------------------------
contributions = feature_contributions(str(MODEL_PATH))
if contributions:
    top = dict(list(contributions.items())[:6])
    importance_fig = px.bar(
        x=list(top.values()), y=list(top.keys()), orientation="h",
        labels={"x": "Model contribution", "y": ""},
        color_discrete_sequence=["#4ade80"],
    )
    importance_fig.update_traces(marker_line_width=0)
    chart_panel("WHY THIS PREDICTION", style_fig(importance_fig, 250), icon="🔬",
                note="aggregated random-forest feature importances (model-level)")

# --- Historical analysis --------------------------------------------------
fog_frequency = float(station_data["fog"].mean() * 100)
fog_events = int(station_data["fog"].sum())
analysis_columns = st.columns(2)
analysis_columns[0].markdown(metric_box("FOG FREQUENCY", f"{fog_frequency:.1f}%",
                                        "of historical observations", small=True), unsafe_allow_html=True)
analysis_columns[1].markdown(metric_box("FOG EVENTS", f"{fog_events:,}",
                                        f"station record · {len(station_data):,} observations", small=True), unsafe_allow_html=True)

month_name = pd.Timestamp(2024, int(row["month"].iloc[0]), 1).strftime("%B")
yearly = station_data[station_data["month"] == row["month"].iloc[0]].groupby("year")["fog"].mean()
monthly = station_data.groupby("month")["fog"].mean()
if len(yearly) >= 2:
    trend_title = f"FOG FREQUENCY BY YEAR · {month_name.upper()}"
    trend = go.Figure(go.Scatter(x=yearly.index, y=yearly.values, mode="lines+markers",
                                 line=dict(color="#67e8f9", width=2), marker=dict(size=7, color="#4ade80")))
else:
    trend_title = "FOG FREQUENCY BY MONTH"
    trend = go.Figure(go.Scatter(x=monthly.index, y=monthly.values, mode="lines+markers",
                                 line=dict(color="#67e8f9", width=2), marker=dict(size=7, color="#4ade80")))
chart_panel(trend_title, style_fig(trend, 230), icon="📊")

# --- Visibility risk gauge ------------------------------------------------
if vis_percentile is None:
    panel("VISIBILITY RISK", '<span class="note">No recorded visibility for this observation.</span>', icon="👁")
else:
    position = max(4, min(96, 100 - vis_percentile))
    gauge = (
        f'<div class="gauge"><div class="gauge-labels"><span>LOW</span><span>HIGH</span></div>'
        f'<div class="gauge-track"><div class="gauge-marker" style="left:{position}%"></div></div>'
        f'<div style="text-align:center">{chip(visibility_band)}'
        f' <span class="note">visibility at the {vis_percentile:.0f}th percentile of this station\'s record</span></div></div>'
    )
    panel("VISIBILITY RISK", gauge, icon="👁")

# --- Risk map -------------------------------------------------------------
latest = data.sort_values("DATE").groupby(["STATION", "Station_name"], as_index=False).tail(1).copy()
latest["fog_probability"] = latest.apply(
    lambda item: predict_fog(item.to_frame().T, item["Station_name"], 1, bundle)["fog_probability"],
    axis=1,
)
map_fig = px.scatter_map(
    latest, lat="LATITUDE", lon="LONGITUDE", size="fog_probability", color="fog_probability",
    color_continuous_scale=["#4ade80", "#fbbf24", "#f87171"],
    range_color=(0, latest["fog_probability"].max()),
    hover_name="Station_name", zoom=5, height=340,
)
map_fig.update_layout(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#9ca3af", size=12),
    margin=dict(l=0, r=0, t=0, b=0),
)
chart_panel("RISK MAP", map_fig, icon="🗺️")

# --- What-if simulator ----------------------------------------------------
with st.container(border=True):
    st.markdown('<div class="tpanel-title">🔬 WHAT-IF SIMULATOR <span class="note">Simulation</span></div>', unsafe_allow_html=True)
    sim_columns = st.columns(3)
    new_humidity = sim_columns[0].slider("💧 Humidity (%)", 0, 100,
                                         int(humidity) if not pd.isna(humidity) else 50)
    new_temperature = sim_columns[1].slider("🌡 Temperature (°C)", -10.0, 40.0,
                                            float(temp) if not pd.isna(temp) else 20.0, 0.5)
    new_wind = sim_columns[2].slider("💨 Wind speed (m/s)", 0.0, 25.0,
                                     float(wind_speed) if not pd.isna(wind_speed) else 3.0, 0.1)

    from prediction.features import apply_overrides

    simulated = apply_overrides(
        row,
        {"temperature": new_temperature, "relative_humidity": new_humidity, "wind_speed": new_wind},
    )
    simulated_result = predict_fog(simulated, station, 1, bundle)

    st.markdown(
        f'<div class="sim-result"><div class="metric-label">SIMULATED FOG RISK · NEXT OBSERVATION</div>'
        f'<div class="val">{simulated_result["fog_probability"]:.0%}</div>'
        f'{chip(simulated_result["risk"])}</div>'
        f'<div class="note" style="margin-top:6px">Original risk {p1["fog_probability"]:.0%} · '
        f'Dew point, station-history lags, and all other conditions stay fixed '
        f'at the {stamp} observation. This does not alter the production model.</div>',
        unsafe_allow_html=True,
    )

# --- Travel advisory ------------------------------------------------------
advisory_html = (
    f'<div class="advisory"><b>{chip(p1["risk"])}</b> {risk_advisory(p1["risk"])}'
    f'<div class="note" style="margin-top:6px">{RISK_DISCLAIMER}</div></div>'
)
panel("⚠️ TRAVEL ADVISORY", advisory_html, icon="⚠️")

# --- Footer ---------------------------------------------------------------
panel("", f'<span class="note">Live-condition fog-risk estimate using wttr.in weather and station-history features. '
           f'Fog probability is a model estimate, not a guaranteed probability. '
           f'Model test ROC-AUC {bundle["metrics"][1]["test"]["roc_auc"]:.2f} (next-observation horizon). '
           f'GHCNh visibility values are encoded; units are not established by this repository.</span>')
