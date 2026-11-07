"""Load saved fog models and produce horizon predictions.

Prediction results carry an explicit ``status``:

- ``ok``: model produced a calibrated probability from sufficient history.
- ``insufficient_history``: not enough station history / live observations exist
  to build trustworthy lag features; no probability is produced.
- ``out_of_distribution``: location or weather conditions fall outside the ranges
  observed during training; the probability is withheld.

Every prediction includes model version, data timestamp, station distance, feature
freshness, and prediction confidence so callers can reason about trust without
parsing prose.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from prediction.features import haversine_km
from prediction.risk import risk_level

try:
    from training.feature_engineering import LAG_COLUMNS
except ModuleNotFoundError:
    from feature_engineering import LAG_COLUMNS


OK_STATUS = "ok"
INSUFFICIENT_HISTORY_STATUS = "insufficient_history"
OUT_OF_DISTRIBUTION_STATUS = "out_of_distribution"

CORE_CONDITION_COLUMNS = (
    "temperature",
    "dew_point_temperature",
    "relative_humidity",
    "wind_speed",
    "station_level_pressure",
)


def load_model(path: str | Path = "model/fog_forecast.joblib") -> dict:
    """Load a saved fog model bundle."""

    return joblib.load(path)


def _max_lag() -> int:
    return max(
        (int(str(lag).replace("h", "")) for lags in LAG_COLUMNS.values() for lag in lags),
        default=1,
    )


def _has_sufficient_history(
    weather_data: pd.DataFrame,
    features: list[str],
    context: dict | None = None,
) -> tuple[bool, str]:
    """Check that history and live conditions are sufficient to predict.

    A prediction is withheld when model features are absent, when the station
    history is too short to cover the longest lag the model consumes, or when the
    live conditions needed by the model are entirely missing. Partially missing
    lags fall back to the fitted median imputation, exactly as during training.
    """

    missing_columns = [column for column in features if column not in weather_data.columns]
    if missing_columns:
        return False, f"Missing model features: {', '.join(missing_columns)}"
    history_rows = (context or {}).get("history_rows")
    max_lag = _max_lag()
    if history_rows is not None and int(history_rows) <= max_lag:
        return False, (
            f"Insufficient station history: {int(history_rows)} usable observations "
            f"available, at least {max_lag + 1} required for the longest lag feature."
        )
    for column in CORE_CONDITION_COLUMNS:
        if column in weather_data.columns and weather_data[column].isna().all():
            return False, f"Missing weather conditions for: {column}"
    return True, "ok"


def _feature_freshness(context: dict | None) -> dict:
    """Describe how fresh the inputs feeding the model are."""

    max_lag = _max_lag()
    latest_age_hours: float | None = None
    status = "unknown"
    observed_at = (context or {}).get("observed_at")
    if observed_at is not None:
        stamp = observed_at if isinstance(observed_at, pd.Timestamp) else pd.Timestamp(observed_at)
        if stamp.tzinfo is not None:
            stamp = stamp.tz_localize(None)
        latest_age_hours = float((pd.Timestamp.now() - stamp).total_seconds() / 3600.0)
        status = "fresh" if latest_age_hours <= 24 else "stale"
    return {
        "max_lag_hours": int(max_lag),
        "latest_observation_age_hours": round(float(latest_age_hours), 2) if latest_age_hours is not None else None,
        "status": status,
    }


OOD_PHYSICAL_FEATURES: tuple[str, ...] = (
    "LATITUDE",
    "LONGITUDE",
    "ELEVATION",
    "temperature",
    "dew_point_temperature",
    "dew_point_depression",
    "relative_humidity",
    "wind_speed",
    "wind_direction",
    "station_level_pressure",
)


def _out_of_distribution(row: dict, model_bundle: dict) -> str | None:
    """Return a human-readable reason when inputs fall outside training data."""

    training_context = model_bundle.get("training_context") or {}
    ranges = training_context.get("feature_ranges") or {}
    stations = training_context.get("stations") or []
    latitude = row.get("LATITUDE")
    longitude = row.get("LONGITUDE")
    if latitude is None or longitude is None or not stations:
        return None
    nearest_distance = min(
        (
            (haversine_km(float(latitude), float(longitude), float(station["latitude"]), float(station["longitude"])), station)
            for station in stations
        ),
        key=lambda pair: pair[0],
    )[0]
    if float(nearest_distance) > 250.0:
        return f"Location is {float(nearest_distance):.0f} km from the nearest training station (limit 250 km)."
    for column in OOD_PHYSICAL_FEATURES:
        bounds = ranges.get(column)
        if not bounds:
            continue
        value = row.get(column)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        low, high = float(bounds.get("min") or -np.inf), float(bounds.get("max") or np.inf)
        if float(value) < low or float(value) > high:
            return f"Observation value for {column} is outside the training range."
    return None


def _calibrated_confidence(pipeline, rows: pd.DataFrame, features: list[str]) -> float:
    estimator = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline
    calibrators = getattr(estimator, "calibrated_classifiers_", None)
    if not calibrators:
        probabilities = pipeline.predict_proba(rows[features])[:, 1]
        return float(np.mean([float(value) for value in probabilities])) if len(probabilities) else 0.0
    fold_probabilities = [float(np.mean(estimator.predict_proba(rows[features])[:, 1])) for estimator in calibrators]
    return float(np.mean(fold_probabilities)) if fold_probabilities else 0.0


def predict_fog(
    weather_data: pd.DataFrame,
    location: str,
    horizon: int,
    model_bundle: dict,
    context: dict | None = None,
) -> dict:
    """Predict fog probability for one engineered row, including station-history lags."""

    if horizon not in model_bundle["horizons"]:
        raise ValueError(f"Unsupported horizon {horizon}; choose from {model_bundle['horizons']}")
    features = list(model_bundle["features"])
    context = context or {}
    status = OK_STATUS
    insufficient_reason: str | None = None
    ood_reason: str | None = None
    probability: float | None = None
    confidence: float | None = None
    threshold: float | None = None
    risk: str | None = None
    predicted_fog: bool | None = None

    sufficient, reason = _has_sufficient_history(weather_data, features, context)
    if not sufficient:
        status = INSUFFICIENT_HISTORY_STATUS
        insufficient_reason = reason
    else:
        prediction_row = {column: weather_data[column].iloc[0] for column in features}
        ood_reason = _out_of_distribution(prediction_row, model_bundle)
        if ood_reason is not None:
            status = OUT_OF_DISTRIBUTION_STATUS
        else:
            pipeline = model_bundle["models"][horizon]
            probabilities = pipeline.predict_proba(weather_data[features])[:, 1]
            probability = float(probabilities[0])
            confidence = _calibrated_confidence(pipeline, weather_data, features)
            threshold = float(model_bundle["thresholds"][int(horizon)])
            risk = risk_level(probability)
            predicted_fog = bool(probability >= threshold)

    return {
        "location": location,
        "horizon_hours": int(horizon),
        "status": status,
        "fog_probability": float(probability) if probability is not None else None,
        "risk": risk,
        "predicted_fog": predicted_fog,
        "predicted_class": ("FOG" if predicted_fog else "NO FOG") if predicted_fog is not None else None,
        "threshold": threshold,
        "interpretation": (
            "Model-estimated fog probability from historical-condition features"
            if status == OK_STATUS
            else f"Prediction withheld: {insufficient_reason or 'insufficient history'}"
        ),
        "model_version": model_bundle.get("model_version"),
        "data_timestamp": model_bundle.get("trained_at"),
        "dataset_version": model_bundle.get("dataset_version"),
        "confidence": float(confidence) if confidence is not None else None,
        "station_distance_km": context.get("station_distance_km"),
        "feature_freshness": _feature_freshness(context),
        "insufficient_reason": insufficient_reason,
        "ood_reason": ood_reason,
    }
