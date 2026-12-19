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

Predictions return an explicit ``status`` of ``ok``, ``insufficient_history``,
or ``out_of_distribution``. When history or conditions are insufficient, or the
inputs fall outside the training distribution, no probability is produced.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from prediction.model_compat import (
    ModelCompatibilityError,
    validate_model_compatibility,
)
from prediction.features import (
    LiveConditions,
    apply_overrides,
    build_live_prediction_row,
    forecast_entry_to_conditions,
)
from prediction.predict import INSUFFICIENT_HISTORY_STATUS, OK_STATUS, predict_fog
from prediction.risk import risk_advisory, risk_level, visibility_risk_level
from api.weather import WeatherProviderError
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
                bundle = joblib.load(self.settings.model_path)
            except (OSError, EOFError, ValueError, ImportError, AttributeError) as error:
                raise ModelUnavailableError(
                    f"Saved fog model could not be loaded: {error}"
                ) from error
            try:
                validate_model_compatibility(bundle)
            except ModelCompatibilityError as error:
                raise ModelUnavailableError(str(error)) from error
            self._bundle = bundle
        return self._bundle

    @property
    def horizons(self) -> list[int]:
        return [int(horizon) for horizon in self.bundle["horizons"]]

    def model_info(self) -> dict:
        bundle = self.bundle
        horizons_payload = {}
        for horizon in bundle["horizons"]:
            horizons_payload[str(horizon)] = {
                "validation": bundle["metrics"][horizon]["validation"],
                "test": bundle["metrics"][horizon]["test"],
                "confidence_intervals": bundle["metrics"][horizon]["confidence_intervals"],
                "algorithm": bundle["metrics"][horizon].get("algorithm"),
                "calibration": bundle["metrics"][horizon].get("calibration"),
                "test_rows": bundle["metrics"][horizon]["test_rows"],
                "test_fog_rows": bundle["metrics"][horizon]["test_fog_rows"],
            }
        return {
            "model_version": bundle["model_version"],
            "sklearn_version": bundle.get("sklearn_version"),
            "algorithm": bundle.get("algorithm"),
            "trained_at": bundle.get("trained_at"),
            "data_timestamp": bundle.get("trained_at"),
            "dataset_version": bundle.get("dataset_version"),
            "horizons": bundle["horizons"],
            "features": bundle.get("features") or [],
            "thresholds": {str(key): float(value) for key, value in bundle["thresholds"].items()},
            "metrics": horizons_payload,
            "split": bundle.get("split") or {},
            "calibration": bundle.get("calibration") or {},
            "target_semantics": bundle.get("target_semantics"),
            "candidate_selection": bundle.get("candidate_selection"),
            "visibility_used_as_feature": bundle.get("visibility_used_as_feature", False),
            "lag_semantics": bundle.get("lag_semantics"),
        }

    # --------------------------------------------------------------- history
    @property
    def history(self) -> dict[str, StationHistory]:
        """Engineered per-station history, loaded once from the dataset."""

        if self._history is None:
            observations, _ = load_observations(self.settings.dataset_path)
            engineered = build_forecast_dataset(
                observations,
                horizons=tuple(int(horizon) for horizon in self.bundle["horizons"]),
            )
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
            # No GHCNh training history for this station: refuse to invent a
            # prediction from weak inputs instead of imputing missing lags.
            return {
                "station": station,
                "conditions": conditions,
                "prediction": self._withheld_prediction(
                    station, horizon, INSUFFICIENT_HISTORY_STATUS,
                    f"No GHCNh training history is available for station {station.get('station_id')}.",
                ),
                "forecast_time": pd.Timestamp(conditions.observed_at).tz_localize(None),
                "has_history": False,
            }
        row, forecast_time = build_live_prediction_row(history.data, conditions)
        context = {
            "station_distance_km": station.get("distance_km"),
            "observed_at": conditions.observed_at,
            "history_rows": int(len(history.data)),
        }
        result = predict_fog(row, station["name"], horizon, self.bundle, context=context)
        return {
            "station": station,
            "conditions": conditions,
            "prediction": result,
            "feature_row": row,
            "forecast_time": forecast_time,
            "has_history": True,
        }

    def _withheld_prediction(
        self, station: dict, horizon: int, status: str, reason: str
    ) -> dict:
        return {
            "location": station.get("name"),
            "horizon_observations": int(horizon),
            # Deprecated compatibility alias; this is an observation step, not wall-clock time.
            "horizon_hours": int(horizon),
            "horizon_deprecated_alias": True,
            "status": status,
            "fog_probability": None,
            "risk": None,
            "predicted_fog": None,
            "predicted_class": None,
            "threshold": None,
            "interpretation": f"Prediction withheld: {reason}",
            "model_version": self.bundle.get("model_version"),
            "data_timestamp": self.bundle.get("trained_at"),
            "dataset_version": self.bundle.get("dataset_version"),
            "confidence": None,
            "station_distance_km": station.get("distance_km"),
            "feature_freshness": {"max_lag_hours": 24, "latest_observation_age_hours": None, "status": "unknown"},
            "insufficient_reason": reason if status == INSUFFICIENT_HISTORY_STATUS else None,
            "ood_reason": None if status == INSUFFICIENT_HISTORY_STATUS else reason,
        }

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
            latitude, longitude, radius_km=radius, limit=limit,
            min_results=self.settings.min_stations,
        )
        if not nearby:
            raise LookupError(f"No GHCNh weather stations found within {radius:.0f} km of this location.")
        nearest_station = nearby[0]

        from concurrent.futures import ThreadPoolExecutor

        def _fetch(
            station: dict,
        ) -> tuple[dict, LiveConditions | None, str, WeatherProviderError | None]:
            try:
                conditions, note = self.weather.latest_available(
                    station["latitude"], station["longitude"]
                )
                return station, conditions, note, None
            except WeatherProviderError as error:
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
            except (ValueError, KeyError, ModelUnavailableError) as predict_error:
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
        """Inverse-distance weighting of per-station fog probabilities."""

        usable = [
            entry for entry in results
            if entry["prediction"].get("status") == OK_STATUS
            and entry["prediction"].get("fog_probability") is not None
        ]
        if not usable:
            return {
                "method": "inverse-distance weighting of station fog probabilities",
                "fog_probability": None,
                "risk_level": None,
                "predicted_class": None,
                "model_threshold": None,
                "visibility_risk": None,
                "visibility_risk_note": None,
                "advisory": None,
                "contributing_stations": [],
                "status": "insufficient_history",
                "note": "No nearby station had sufficient history to produce a trusted fog probability.",
            }

        distances = np.array(
            [entry["station"]["distance_km"] for entry in usable], dtype=float
        )
        probabilities = np.array(
            [entry["prediction"]["fog_probability"] for entry in usable], dtype=float
        )
        epsilon = self.settings.idw_epsilon_km
        power = self.settings.idw_power
        weights = 1.0 / np.power(distances + epsilon, power)
        weights /= weights.sum()
        localized_probability = float(np.dot(weights, probabilities))

        nearest = min(usable, key=lambda entry: entry["station"]["distance_km"])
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
                for entry, w in zip(usable, weights)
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
        """Hourly fog-risk projection for the next hours."""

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
        except WeatherProviderError as error:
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
                        "status": predicted["status"],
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
                        "status": predicted["status"],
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
        context = {
            "station_distance_km": station.get("distance_km"),
            "observed_at": conditions.observed_at,
            "history_rows": int(len(history.data)) if history is not None else 0,
        }
        if history is None:
            return self._withheld_prediction(
                station, horizon, INSUFFICIENT_HISTORY_STATUS,
                f"No GHCNh training history is available for station {station.get('station_id')}.",
            )
        row, _ = build_live_prediction_row(history.data, conditions)
        return predict_fog(row, station["name"], horizon, self.bundle, context=context)

    def prediction_history(self, station_id: str, horizon: int = 1) -> dict:
        """Return historical prediction-vs-observation points for one station."""

        history = self.station_history(station_id)
        if history is None or history.data.empty:
            return {
                "station_id": station_id,
                "horizon": int(horizon),
                "available": False,
                "message": f"No GHCNh training history is available for station {station_id}.",
            }
        target = f"fog_{horizon}h"
        frame = history.data.dropna(subset=[target])
        points: list[dict] = []
        pipeline = self.bundle["models"][horizon]
        features = self.bundle["features"]
        for _, row in frame.iterrows():
            probability = float(pipeline.predict_proba(pd.DataFrame([row.to_dict()], columns=features))[0][1])
            predicted = bool(probability >= float(self.bundle["thresholds"][horizon]))
            points.append(
                {
                    "date": str(row["DATE"]),
                    "fog_probability": probability,
                    "fog_observed": int(row[target]),
                    "predicted_fog": predicted,
                    "threshold": float(self.bundle["thresholds"][horizon]),
                }
            )
        return {
            "station_id": station_id,
            "horizon": int(horizon),
            "available": True,
            "points": points,
            "n_points": len(points),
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
            latitude,
            longitude,
            radius_km=radius,
            limit=max(self.settings.max_stations, 1),
            min_results=1,
        )
        if not nearby:
            raise LookupError(f"No weather stations found within {radius:.0f} km.")
        station = next(
            (candidate for candidate in nearby if self.station_history(candidate["station_id"])),
            None,
        )
        if station is None:
            raise LookupError(
                f"No station with prediction history was found within {radius:.0f} km."
            )
        conditions, note = self.weather.latest_available(station["latitude"], station["longitude"])
        if conditions is None:
            raise LookupError(note or "Live weather unavailable for simulation.")

        history = self.station_history(station["station_id"])
        context = {
            "station_distance_km": station.get("distance_km"),
            "observed_at": conditions.observed_at,
            "history_rows": int(len(history.data)) if history is not None else 0,
        }
        base_frame, _ = build_live_prediction_row(history.data, conditions)
        base = predict_fog(base_frame, station["name"], 1, self.bundle, context=context)

        if base.get("status") != OK_STATUS:
            return {
                "station": {k: v for k, v in station.items()},
                "original": {"fog_probability": None, "risk_level": None, "status": base.get("status")},
                "simulated": {"fog_probability": None, "risk_level": None, "status": base.get("status")},
                "overrides_applied": overrides,
                "note": "Simulation only — the production model is not altered.",
                "weather_note": note,
                "status": base.get("status"),
            }

        simulated_frame = apply_overrides(build_live_prediction_row(history.data, conditions)[0], overrides)
        simulated = predict_fog(simulated_frame, station["name"], 1, self.bundle, context=context)
        return {
            "station": {k: v for k, v in station.items()},
            "original": {"fog_probability": base["fog_probability"], "risk_level": base["risk"], "status": base["status"]},
            "simulated": {"fog_probability": simulated["fog_probability"], "risk_level": simulated["risk"], "status": simulated["status"]},
            "overrides_applied": overrides,
            "note": "Simulation only — the production model is not altered.",
            "weather_note": note,
            "status": "ok" if simulated["status"] == OK_STATUS else simulated["status"],
        }

    # ----------------------------------------------------------- explainability
    def feature_importance(self) -> dict:
        """Model-level feature importance, aggregated into readable groups."""

        bundle = self.bundle
        rf = bundle["models"][bundle["horizons"][0]].named_steps["model"]
        # CalibratedClassifierCV wraps the fitted RandomForest. sklearn's
        # calibrated_classifiers_ contains one fitted estimator per fold.
        calibrated = getattr(rf, "calibrated_classifiers_", None)
        estimators = [getattr(classifier, "estimator", None) for classifier in calibrated or []]
        fitted_importances = [
            estimator.feature_importances_
            for estimator in estimators
            if hasattr(estimator, "feature_importances_")
        ]
        if fitted_importances:
            feature_importances = np.mean(fitted_importances, axis=0)
        elif hasattr(rf, "feature_importances_"):
            feature_importances = rf.feature_importances_
        else:
            raise ModelUnavailableError("The loaded model does not expose feature importances.")
        importance = dict(zip(bundle["features"], feature_importances))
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
                    ((f, v) for f, v in importance.items()), key=lambda pair: pair[1], reverse=True,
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
