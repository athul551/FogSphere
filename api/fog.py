"""Fog prediction service: model loading, live prediction, localized risk.

Flow for a user location:

    nearby GHCNh stations (Haversine)
        -> live weather per station (WeatherProvider, cached)
        -> feature rows (live conditions + station-history lags)
        -> saved ML model per horizon (1/3/6 observations ahead)
        -> inverse-distance-weighted localized risk estimate

Visibility is never a model feature (it can leak the fog label). Station
lag features come from each station's historical record, exactly matching
training semantics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from prediction.features import (
    LiveConditions,
    apply_overrides,
    build_live_prediction_row,
    conditions_from_provider,
    forecast_entry_to_conditions,
)
from prediction.predict import predict_fog
from prediction.risk import data_freshness, risk_advisory, risk_level, visibility_risk_level
from training.feature_engineering import build_forecast_dataset
from training.preprocess import load_observations

logger = logging.getLogger("api.fog")


class ModelUnavailableError(RuntimeError):
    """Raised when the saved model bundle cannot be loaded."""


@dataclass
class StationHistory:
    """Engineered feature history for one GHCNh station."""

    station_id: str
    name: str
    data: pd.DataFrame  # engineered rows for this station only


class FogService:
    def __init__(self, settings, weather_service, station_store):
        self.settings = settings
        self.weather = weather_service
        self.stations = station_store
        self._bundle = None
        self._history: dict[str, StationHistory] | None = None

    # ------------------------------------------------------------------ model
    @property
    def bundle(self) -> dict:
        if self._bundle is None:
            try:
                self._bundle = joblib.load(self.settings.model_path)
            except Exception as error:
                raise ModelUnavailableError(
                    f"Saved fog model could not be loaded: {error}"
                ) from error
        return self._bundle

    @property
    def horizons(self) -> list[int]:
        return list(self.bundle["horizons"])

    def model_info(self) -> dict:
        bundle = self.bundle
        metrics = {
            str(horizon): {
                "validation_threshold": bundle["thresholds"][horizon],
                **{f"test_{key}": round(value, 4) if isinstance(value, float) else value
                   for key, value in bundle["metrics"][horizon]["test"].items()},
            }
            for horizon in bundle["horizons"]
        }
        return {
            "model_version": bundle["model_version"],
            "algorithm": "RandomForestClassifier (balanced class weights, median imputation)",
            "trained_at": bundle["trained_at"],
            "visibility_used_as_feature": bundle["visibility_used_as_feature"],
            "horizons": bundle["horizons"],
            "thresholds": {str(k): v for k, v in bundle["thresholds"].items()},
            "metrics": metrics,
            "split": bundle["split"],
        }

    # --------------------------------------------------------------- history
    @property
    def history(self) -> dict[str, StationHistory]:
        """Engineered per-station history, loaded once from the dataset."""

        if self._history is None:
            observations, _ = load_observations(self.settings.dataset_path)
            engineered = build_forecast_dataset(observations)
            self._history = {}
            for (station_id, name), group in engineered.groupby(["STATION", "Station_name"]):
                self._history[station_id] = StationHistory(
                    station_id=station_id,
                    name=name,
                    data=group.sort_values("DATE"),
                )
        return self._history

    def station_history(self, station_id: str) -> StationHistory | None:
        return self.history.get(station_id)

    # ------------------------------------------------------------ predictions
    def predict_station(
        self,
        station: dict,
        conditions: LiveConditions,
        horizon: int = 1,
    ) -> dict:
        """Run the model for one station using live conditions."""

        history = self.station_history(station["station_id"])
        if history is None:
            # No GHCNh training history for this station: build a row from live
            # values with missing lags, which the pipeline's imputer handles.
            row = self._row_without_history(station, conditions)
            forecast_time = pd.Timestamp(conditions.observed_at).tz_localize(None)
        else:
            row, forecast_time = build_live_prediction_row(history.data, conditions)

        result = predict_fog(row, station["name"], horizon, self.bundle)
        return {
            "station": station,
            "conditions": conditions,
            "prediction": result,
            "feature_row": row,
            "forecast_time": forecast_time,
            "has_history": history is not None,
        }

    def _row_without_history(self, station: dict, conditions: LiveConditions) -> pd.DataFrame:
        """Feature row for stations absent from the training dataset.

        Current-value and calendar features come from live conditions; lag
        columns are NaN and imputed by the fitted pipeline exactly as in
        training. Station geography comes from the GHCNh catalogue.
        """

        elevation = station.get("elevation") or 0.0
        stamp = pd.Timestamp(conditions.observed_at).tz_localize(None)
        base = {
            "LATITUDE": station["latitude"],
            "LONGITUDE": station["longitude"],
            "ELEVATION": elevation,
            "temperature": conditions.temperature,
            "dew_point_temperature": conditions.dew_point,
            "dew_point_depression": (
                conditions.temperature - conditions.dew_point
                if conditions.temperature is not None and conditions.dew_point is not None
                else None
            ),
            "relative_humidity": conditions.relative_humidity,
            "wind_speed": conditions.wind_speed,
            "wind_direction": conditions.wind_direction,
            "station_level_pressure": conditions.pressure,
            "month": stamp.month,
            "hour": stamp.hour,
            "year": stamp.year,
            "day": stamp.day,
            "day_of_year": stamp.dayofyear,
            "month_sin": np.sin(2 * np.pi * stamp.month / 12),
            "month_cos": np.cos(2 * np.pi * stamp.month / 12),
            "hour_sin": np.sin(2 * np.pi * stamp.hour / 24),
            "hour_cos": np.cos(2 * np.pi * stamp.hour / 24),
            "temp_dew_difference": (
                conditions.temperature - conditions.dew_point
                if conditions.temperature is not None and conditions.dew_point is not None
                else None
            ),
            "humidity_temp": (
                conditions.relative_humidity * conditions.temperature
                if conditions.relative_humidity is not None and conditions.temperature is not None
                else None
            ),
        }
        frame = pd.DataFrame([base])
        for feature in self.bundle["features"]:
            if feature not in frame:
                frame[feature] = np.nan
        return frame

    def nearby_predictions(
        self,
        latitude: float,
        longitude: float,
        radius_km: float | None = None,
        limit: int | None = None,
    ) -> dict:
        """Predict fog for every nearby station and fuse a localized risk."""

        radius = self.settings.default_radius_km if radius_km is None else radius_km
        limit = self.settings.max_stations if limit is None else limit
        nearby = self.stations.nearby(
            latitude, longitude,
            radius_km=radius, limit=limit,
            min_results=self.settings.min_stations,
        )
        if not nearby:
            raise LookupError(
                f"No GHCNh weather stations found within {radius:.0f} km of this location."
            )
        nearest_station = nearby[0]

        # Fetch live weather for all stations concurrently (bounded thread pool)
        # so multi-station latency stays close to a single provider round-trip.
        from concurrent.futures import ThreadPoolExecutor

        def _fetch(station: dict) -> tuple[dict, LiveConditions | None, str, Exception | None]:
            try:
                conditions, note = self.weather.latest_available(
                    station["latitude"], station["longitude"]
                )
                return station, conditions, note, None
            except Exception as error:
                return station, None, str(error), error

        with ThreadPoolExecutor(max_workers=min(8, len(nearby))) as executor:
            fetched = list(executor.map(_fetch, nearby))

        results: list[dict] = []
        errors: list[str] = []
        for station, conditions, note, error in fetched:
            if error is not None or conditions is None:
                errors.append(f"{station['name']}: {note}")
                continue
            try:
                entry = self.predict_station(station, conditions, horizon=1)
                entry["weather_note"] = note
                results.append(entry)
            except Exception as predict_error:
                logger.warning("Prediction failed for %s: %s", station["name"], predict_error)
                errors.append(f"{station['name']}: {predict_error}")

        if not results:
            raise LookupError(
                "Nearby stations were found but live weather is unavailable for all of them: "
                + "; ".join(errors)
            )

        localized = self._localized_risk(results, latitude, longitude)
        return {
            "latitude": latitude,
            "longitude": longitude,
            "radius_km": radius,
            "nearest_station": nearest_station,
            "stations": results,
            "localized": localized,
            "partial_errors": errors,
        }

    def _localized_risk(self, results: list[dict], latitude: float, longitude: float) -> dict:
        """Inverse-distance weighting of per-station fog probabilities.

        weight_i = 1 / (distance_i + epsilon)^p, normalized to sum to 1.
        ``epsilon`` (km) avoids infinite weights for co-located stations and
        ``p`` (IDW power) controls how quickly influence decays with distance.
        """

        distances = np.array(
            [entry["station"]["distance_km"] for entry in results], dtype=float
        )
        probabilities = np.array(
            [entry["prediction"]["fog_probability"] for entry in results], dtype=float
        )
        epsilon = self.settings.idw_epsilon_km
        power = self.settings.idw_power
        weights = 1.0 / np.power(distances + epsilon, power)
        weights /= weights.sum()
        localized_probability = float(np.dot(weights, probabilities))

        nearest = min(results, key=lambda entry: entry["station"]["distance_km"])
        threshold = nearest["prediction"]["threshold"]
        level = risk_level(localized_probability)
        return {
            "method": (
                "inverse-distance weighting of station fog probabilities "
                f"(power={power:g}, epsilon={epsilon:g} km); spatial estimate, not a direct observation"
            ),
            "fog_probability": localized_probability,
            "risk_level": level,
            "predicted_class": "FOG" if localized_probability >= threshold else "NO FOG",
            "model_threshold": threshold,
            "visibility_risk": visibility_risk_level(localized_probability),
            "visibility_risk_note": (
                "Reduced-visibility risk band derived from fog probability. "
                "The model does not predict exact visibility distance."
            ),
            "advisory": risk_advisory(level),
            "contributing_stations": [
                {
                    "station_id": entry["station"]["station_id"],
                    "name": entry["station"]["name"],
                    "distance_km": entry["station"]["distance_km"],
                    "weight": round(float(w), 4),
                    "fog_probability": entry["prediction"]["fog_probability"],
                    "risk_level": entry["prediction"]["risk"],
                }
                for entry, w in zip(results, weights)
            ],
        }

    # --------------------------------------------------------------- timeline
    def timeline(
        self,
        latitude: float,
        longitude: float,
        radius_km: float | None = None,
        horizon_hours: int = 6,
    ) -> dict:
        """Hourly fog-risk projection for the next hours.

        Two data modes, labelled explicitly in the response:

        - ``forecast``: provider hourly forecast entries exist for the window;
          each hour is predicted with weather-forecast-based features.
        - ``current_conditions_projection``: no provider forecast available;
          current live conditions are held constant and only calendar
          features evolve. Labelled as a projection, never as a forecast.
        """

        radius = self.settings.default_radius_km if radius_km is None else radius_km
        nearby = self.stations.nearby(
            latitude, longitude, radius_km=radius,
            limit=self.settings.max_stations, min_results=self.settings.min_stations,
        )
        if not nearby:
            raise LookupError(f"No weather stations found within {radius:.0f} km.")

        station = nearby[0]
        history = self.station_history(station["station_id"])
        base_conditions, note = self.weather.latest_available(
            station["latitude"], station["longitude"]
        )
        if base_conditions is None:
            raise LookupError(note or "Live weather unavailable for timeline.")

        try:
            forecast_entries = self.weather.forecast(station["latitude"], station["longitude"])
        except Exception as error:
            logger.warning("Forecast unavailable for timeline: %s", error)
            forecast_entries = []

        steps: list[dict] = []
        mode = "current_conditions_projection"
        if forecast_entries:
            mode = "forecast"
            for entry in forecast_entries[:horizon_hours]:
                conditions = forecast_entry_to_conditions(
                    entry, entry["observed_at"], self.weather.provider.name
                )
                predicted = self._predict_for_time(station, history, conditions, horizon=1)
                steps.append(
                    {
                        "time": entry["observed_at"].isoformat(),
                        "fog_probability": predicted["fog_probability"],
                        "risk_level": predicted["risk"],
                        "data_mode": "forecast",
                        "chance_of_fog_provider": _maybe_int(entry.get("chance_of_fog")),
                    }
                )
        else:
            now = base_conditions.observed_at
            for offset in range(1, horizon_hours + 1):
                when = now.replace(minute=0, second=0, microsecond=0) + pd.Timedelta(hours=offset)
                shifted = LiveConditions(
                    temperature=base_conditions.temperature,
                    dew_point=base_conditions.dew_point,
                    relative_humidity=base_conditions.relative_humidity,
                    wind_speed=base_conditions.wind_speed,
                    wind_direction=base_conditions.wind_direction,
                    pressure=base_conditions.pressure,
                    visibility=base_conditions.visibility,
                    cloud_cover=base_conditions.cloud_cover,
                    precipitation=base_conditions.precipitation,
                    observed_at=when.to_pydatetime() if hasattr(when, "to_pydatetime") else when,
                    provider=base_conditions.provider,
                )
                predicted = self._predict_for_time(station, history, shifted, horizon=1)
                steps.append(
                    {
                        "time": shifted.observed_at.isoformat(),
                        "fog_probability": predicted["fog_probability"],
                        "risk_level": predicted["risk"],
                        "data_mode": "current_conditions_projection",
                    }
                )

        localized = self._timeline_localized(steps, latitude, longitude, station)
        return {
            "latitude": latitude,
            "longitude": longitude,
            "station": {k: v for k, v in station.items()},
            "mode": mode,
            "mode_label": (
                "Weather forecast based prediction"
                if mode == "forecast"
                else "Current-condition projection (no forecast data available; "
                     "current weather held constant, time features evolve)"
            ),
            "horizon_hours": horizon_hours,
            "steps": steps,
            "localized": localized,
            "weather_note": note,
        }

    def _predict_for_time(
        self, station: dict, history: StationHistory | None, conditions: LiveConditions, horizon: int
    ) -> dict:
        if history is None:
            row = self._row_without_history(station, conditions)
        else:
            row, _ = build_live_prediction_row(history.data, conditions)
        return predict_fog(row, station["name"], horizon, self.bundle)

    def _timeline_localized(self, steps: list[dict], latitude: float, longitude: float, station: dict) -> dict:
        peak = max(steps, key=lambda s: s["fog_probability"])
        return {
            "peak_time": peak["time"],
            "peak_probability": peak["fog_probability"],
            "peak_risk_level": peak["risk_level"],
            "nearest_station": station["name"],
            "note": "Timeline uses the nearest station; localized map risk averages nearby stations.",
        }

    # --------------------------------------------------------------- simulator
    def simulate(
        self,
        latitude: float,
        longitude: float,
        overrides: dict,
        radius_km: float | None = None,
    ) -> dict:
        """What-if simulation: re-run the model with adjusted weather values."""

        radius = self.settings.default_radius_km if radius_km is None else radius_km
        nearby = self.stations.nearby(
            latitude, longitude, radius_km=radius, limit=1, min_results=1
        )
        if not nearby:
            raise LookupError(f"No weather stations found within {radius:.0f} km.")
        station = nearby[0]
        conditions, note = self.weather.latest_available(station["latitude"], station["longitude"])
        if conditions is None:
            raise LookupError(note or "Live weather unavailable for simulation.")

        history = self.station_history(station["station_id"])
        if history is None:
            base_row = self._row_without_history(station, conditions)
        else:
            base_row, _ = build_live_prediction_row(history.data, conditions)

        original = predict_fog(base_row, station["name"], 1, self.bundle)
        simulated_row = apply_overrides(base_row, overrides)
        simulated = predict_fog(simulated_row, station["name"], 1, self.bundle)

        return {
            "station": {k: v for k, v in station.items()},
            "original": {
                "fog_probability": original["fog_probability"],
                "risk_level": original["risk"],
            },
            "simulated": {
                "fog_probability": simulated["fog_probability"],
                "risk_level": simulated["risk"],
            },
            "overrides_applied": overrides,
            "note": "Simulation only — the production model is not altered.",
            "weather_note": note,
        }

    # ----------------------------------------------------------- explainability
    def feature_importance(self) -> dict:
        """Model-level feature importance, aggregated into readable groups."""

        bundle = self.bundle
        rf = bundle["models"][bundle["horizons"][0]].named_steps["model"]
        importance = dict(zip(bundle["features"], rf.feature_importances_))
        groups = [
            ("Temperature", ["temperature"]),
            ("Dew point depression", ["dew_point_depression"]),
            ("Temp/dew difference", ["temp_dew_difference"]),
            ("Humidity", ["relative_humidity"]),
            ("Dew point", ["dew_point_temperature"]),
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
            total = sum(
                value for feature, value in importance.items()
                if feature in bases or any(feature.startswith(base + "_") for base in bases)
            )
            if total > 0:
                contributions[label] = round(float(total), 4)
        ordered = dict(sorted(contributions.items(), key=lambda item: item[1], reverse=True))
        return {
            "kind": "model-level feature importance",
            "model": "RandomForestClassifier",
            "horizon": bundle["horizons"][0],
            "groups": ordered,
            "top_features": {
                feature: round(float(value), 4)
                for feature, value in sorted(
                    ((f, v) for f, v in importance.items()),
                    key=lambda pair: pair[1], reverse=True,
                )[:12]
            },
            "explanation": (
                "Global RandomForest importances show which features the model relies on "
                "across the whole training set, not the exact reason for one individual prediction."
            ),
        }


def _maybe_int(value) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
