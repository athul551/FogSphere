"""Shared helpers to combine live weather with station-history features.

Both the Streamlit dashboard and the FastAPI service build model input rows
through this module so live predictions behave identically everywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from prediction.risk import parse_timestamp

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two WGS84 points."""

    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


@dataclass(frozen=True)
class LiveConditions:
    """Normalized current-weather observation from any provider.

    ``observed_at`` must be an ISO-8601 string or datetime in UTC. Missing
    measurements are ``None``; nothing here is ever fabricated.
    """

    temperature: float | None
    dew_point: float | None
    relative_humidity: float | None
    wind_speed: float | None
    wind_direction: float | None
    pressure: float | None
    visibility: float | None
    cloud_cover: float | None
    precipitation: float | None
    observed_at: datetime
    provider: str
    raw: dict | None = None

    def to_dict(self) -> dict:
        base = {
            "temperature": self.temperature,
            "dew_point": self.dew_point,
            "relative_humidity": self.relative_humidity,
            "wind_speed": self.wind_speed,
            "wind_direction": self.wind_direction,
            "pressure": self.pressure,
            "visibility": self.visibility,
            "cloud_cover": self.cloud_cover,
            "precipitation": self.precipitation,
            "observed_at": self.observed_at.isoformat() if self.observed_at else None,
            "provider": self.provider,
        }
        return {key: value for key, value in base.items() if value is not None}


def compute_dew_point(temperature_c: float, relative_humidity: float) -> float:
    """Magnus formula dew point when the provider does not supply one."""

    rh = max(1e-3, min(100.0, relative_humidity)) / 100.0
    gamma = (
        17.625 * temperature_c / (243.04 + temperature_c)
        + np.log(rh)
    )
    return float(243.04 * gamma / (17.625 - gamma))


def conditions_from_provider(payload: dict, provider: str) -> LiveConditions:
    """Build LiveConditions from a provider payload with sensible coercion.

    The input payload uses keys ``temperature``, ``dew_point``,
    ``relative_humidity`` (0-100), ``wind_speed`` (m/s), ``wind_direction``
    (degrees), ``pressure`` (hPa), ``visibility`` (metres), ``cloud_cover`` (%),
    ``precipitation`` (mm), ``observed_at`` (ISO timestamp). Missing or null
    fields stay ``None`` — they are never imputed here.
    """

    def _num(key: str) -> float | None:
        value = payload.get(key)
        if value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    temperature = _num("temperature")
    humidity = _num("relative_humidity")
    dew_point = _num("dew_point")
    if dew_point is None and temperature is not None and humidity is not None:
        dew_point = compute_dew_point(temperature, humidity)

    observed_at = parse_timestamp(payload.get("observed_at"))
    if observed_at is None:
        # Providers must supply a timestamp for operational freshness claims.
        # Using the local fetch time would fabricate an observation timestamp.
        raise ValueError("Live or forecast conditions require an observed_at timestamp")

    return LiveConditions(
        temperature=temperature,
        dew_point=dew_point,
        relative_humidity=humidity,
        wind_speed=_num("wind_speed"),
        wind_direction=_num("wind_direction"),
        pressure=_num("pressure"),
        visibility=_num("visibility"),
        cloud_cover=_num("cloud_cover"),
        precipitation=_num("precipitation"),
        observed_at=observed_at,
        provider=provider,
    )


def forecast_entry_to_conditions(entry: dict, observed_at: datetime, provider: str) -> LiveConditions:
    """Build LiveConditions from a provider forecast entry (same keys as above)."""

    return conditions_from_provider(
        {**entry, "observed_at": observed_at.isoformat()},
        provider,
    )


def build_live_prediction_row(
    station_data: pd.DataFrame,
    conditions: LiveConditions,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Apply live conditions to the latest station row while retaining lags.

    Station-history lag features come from the station's most recent engineered
    row (they describe recent observed evolution, not the live values). Live
    measurements overwrite the current-value columns, and calendar features are
    recomputed for the observation time.
    """

    row = station_data.sort_values("DATE").iloc[[-1]].copy()
    forecast_time = pd.Timestamp(conditions.observed_at).tz_localize(None)
    row["DATE"] = forecast_time
    row["temperature"] = conditions.temperature
    row["relative_humidity"] = conditions.relative_humidity
    if conditions.dew_point is not None:
        row["dew_point_temperature"] = conditions.dew_point
    row["dew_point_depression"] = (
        row["temperature"] - row["dew_point_temperature"]
    )
    row["wind_speed"] = conditions.wind_speed
    row["wind_direction"] = conditions.wind_direction
    row["station_level_pressure"] = conditions.pressure
    row["visibility"] = conditions.visibility
    row["year"] = forecast_time.year
    row["month"] = forecast_time.month
    row["day"] = forecast_time.day
    row["hour"] = forecast_time.hour
    row["day_of_year"] = forecast_time.dayofyear
    row["month_sin"] = np.sin(2 * np.pi * row["month"] / 12)
    row["month_cos"] = np.cos(2 * np.pi * row["month"] / 12)
    row["hour_sin"] = np.sin(2 * np.pi * row["hour"] / 24)
    row["hour_cos"] = np.cos(2 * np.pi * row["hour"] / 24)
    row["temp_dew_difference"] = row["temperature"] - row["dew_point_temperature"]
    row["humidity_temp"] = row["relative_humidity"] * row["temperature"]
    return row, forecast_time


def apply_overrides(row: pd.DataFrame, overrides: dict[str, float]) -> pd.DataFrame:
    """Apply what-if simulator overrides to an engineered row and recompute derivatives."""

    simulated = row.copy()

    def _scalar(value, default):
        if value is not None:
            source = value
        elif isinstance(default, pd.Series):
            source = default.iloc[0]
        else:
            source = default
        if source is None or (isinstance(source, float) and pd.isna(source)):
            return None
        return float(source)

    temperature = _scalar(overrides.get("temperature"), row["temperature"])
    humidity = _scalar(overrides.get("relative_humidity"), row["relative_humidity"])
    wind_speed = _scalar(overrides.get("wind_speed"), row["wind_speed"])
    pressure = _scalar(
        overrides.get("station_level_pressure", overrides.get("pressure")),
        row["station_level_pressure"],
    )
    dew_point = _scalar(overrides.get("dew_point"), row["dew_point_temperature"])

    if overrides.get("relative_humidity") is not None and overrides.get("dew_point") is None:
        # Keep humidity/dew-point physically consistent when only humidity moves.
        if temperature is not None and humidity is not None:
            dew_point = compute_dew_point(temperature, humidity)

    simulated["temperature"] = temperature
    simulated["relative_humidity"] = humidity
    simulated["wind_speed"] = wind_speed
    simulated["station_level_pressure"] = pressure
    if dew_point is not None:
        simulated["dew_point_temperature"] = dew_point
    simulated["dew_point_depression"] = simulated["temperature"] - simulated["dew_point_temperature"]
    simulated["temp_dew_difference"] = simulated["temperature"] - simulated["dew_point_temperature"]
    simulated["humidity_temp"] = simulated["relative_humidity"] * simulated["temperature"]
    return simulated


def summarize_conditions(conditions: LiveConditions | None) -> dict[str, Any]:
    """UI-friendly current-conditions dict with Unavailable placeholders."""

    def show(value: float | None, unit: str = "") -> str:
        if value is None:
            return "Unavailable"
        return f"{value:g}{unit}"

    if conditions is None:
        return {
            "temperature": "Unavailable",
            "relative_humidity": "Unavailable",
            "dew_point": "Unavailable",
            "dew_point_depression": "Unavailable",
            "wind_speed": "Unavailable",
            "wind_direction": "Unavailable",
            "pressure": "Unavailable",
            "visibility": "Unavailable",
            "cloud_cover": "Unavailable",
            "observed_at": None,
            "provider": None,
        }

    return {
        "temperature": show(conditions.temperature, "°C"),
        "relative_humidity": show(conditions.relative_humidity, "%"),
        "dew_point": show(conditions.dew_point, "°C"),
        "dew_point_depression": show(
            None if conditions.temperature is None or conditions.dew_point is None
            else conditions.temperature - conditions.dew_point, "°C"
        ),
        "wind_speed": show(conditions.wind_speed, " m/s"),
        "wind_direction": show(conditions.wind_direction, "°"),
        "pressure": show(conditions.pressure, " hPa"),
        "visibility": show(conditions.visibility, " m"),
        "cloud_cover": show(conditions.cloud_cover, "%"),
        "observed_at": conditions.observed_at.isoformat(),
        "provider": conditions.provider,
    }


def compass(degrees: float | None) -> str:
    if degrees is None or pd.isna(degrees):
        return "—"
    points = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return points[int((degrees % 360) / 45) % 8]
