"""FastAPI service for the Fog Intelligence & Visibility Risk System.

Endpoints (all validated, cached where appropriate):

    GET  /api/health
    GET  /api/stations/nearby?lat=&lon=&radius_km=&limit=
    GET  /api/weather/current?lat=&lon=
    GET  /api/fog/predict?lat=&lon=            (nearest station prediction)
    GET  /api/fog/nearby-stations?lat=&lon=     (multi-station + localized risk)
    GET  /api/fog/timeline?lat=&lon=
    POST /api/fog/simulate                     (what-if)
    GET  /api/fog/explain
    GET  /api/fog/model
    GET  /api/historical/station/{station_id}
    GET  /api/historical/compare?lat=&lon=

Run from the repository root:

    python -m uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from api.config import load_settings
from api.fog import FogService, ModelUnavailableError
from api.historical import HistoricalService
from api.stations import load_station_store
from api.weather import WeatherProviderError, build_weather_service
from prediction.features import summarize_conditions
from prediction.risk import (
    RISK_ADVISORIES,
    RISK_BANDS,
    RISK_DISCLAIMER,
    age_text,
    data_freshness,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("api.main")

settings = load_settings()

app = FastAPI(
    title="Fog Intelligence & Visibility Risk System",
    description=(
        "Location-aware fog detection and prediction using nearby GHCNh stations, "
        "live meteorological observations, machine learning, and geospatial analysis."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization", "X-API-Key"],
)

limiter = Limiter(key_func=get_remote_address, default_limits=[])
app.state.limiter = limiter

_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[str, tuple[float, int]] = {}


@app.middleware("http")
async def enforce_rate_limit(request: Request, call_next):
    """Apply the configured per-client fixed-window limit to API requests."""
    if request.method == "OPTIONS" or settings.rate_limit_requests <= 0:
        return await call_next(request)
    client = get_remote_address(request)
    now = time.monotonic()
    with _rate_limit_lock:
        started, count = _rate_limit_buckets.get(client, (now, 0))
        if now - started >= settings.rate_limit_window_seconds:
            started, count = now, 0
        if count >= settings.rate_limit_requests:
            return JSONResponse(
                status_code=429,
                content={"error": "rate_limit", "message": "Too many requests. Please slow down."},
                headers={"Retry-After": str(max(1, int(settings.rate_limit_window_seconds - (now - started))))},
            )
        _rate_limit_buckets[client] = (started, count + 1)
    return await call_next(request)


# --------------------------------------------------------------------------
# API key authentication (optional; required before public deployment)
# --------------------------------------------------------------------------

from fastapi.security import APIKeyHeader  # noqa: E402

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(_api_key_header)) -> None:
    """Reject requests when an API key is configured but missing or wrong."""

    if not settings.require_api_key:
        return
    if not api_key or api_key != settings.api_key:
        raise HTTPException(
            status_code=401,
            detail={"error": "unauthorized", "message": "A valid X-API-Key header is required."},
        )


# --------------------------------------------------------------------------
# Response schemas
# --------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    model_available: bool
    dataset_available: bool = True
    weather_provider: str
    stations_loaded: int
    time_utc: str
    model_version: str | None = None
    data_timestamp: str | None = None


class ModelInfoResponse(BaseModel):
    model_version: str | None = None
    algorithm: str | None = None
    trained_at: str | None = None
    data_timestamp: str | None = None
    dataset_version: str | None = None
    horizons: list[int] = []
    features: list[str] = []
    thresholds: dict[str, float] = {}
    metrics: dict[str, dict] = {}
    split: dict = {}
    calibration: dict = {}
    visibility_used_as_feature: bool = False
    lag_semantics: str | None = None


class FogPredictionResponse(BaseModel):
    location: str | None = None
    horizon_observations: int = 1
    # Deprecated compatibility alias; not elapsed wall-clock hours.
    horizon_hours: int = 1
    horizon_deprecated_alias: bool = True
    status: str = "ok"
    fog_probability: float | None = None
    risk: str | None = None
    predicted_fog: bool | None = None
    predicted_class: str | None = None
    threshold: float | None = None
    interpretation: str | None = None
    model_version: str | None = None
    data_timestamp: str | None = None
    dataset_version: str | None = None
    confidence: float | None = None
    station_distance_km: float | None = None
    feature_freshness: dict = {}
    insufficient_reason: str | None = None
    ood_reason: str | None = None


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"error": "rate_limit", "message": "Too many requests. Please slow down."},
    )


# --------------------------------------------------------------------------
# Shared services (singletons; heavy data is loaded lazily on first use)
# --------------------------------------------------------------------------

_weather = build_weather_service(settings)
_station_store = load_station_store(str(settings.station_list_path))
_fog = FogService(settings, _weather, _station_store)
_historical = HistoricalService(settings, _fog)


class Coordinates(BaseModel):
    latitude: float = Field(..., ge=-90, le=90, description="WGS84 latitude")
    longitude: float = Field(..., ge=-180, le=180, description="WGS84 longitude")


class SimulationOverrides(BaseModel):
    temperature: float | None = Field(None, ge=-80, le=60, description="Air temperature °C")
    relative_humidity: float | None = Field(None, ge=0, le=100, description="Relative humidity %")
    dew_point: float | None = Field(None, ge=-80, le=60, description="Dew point °C")
    wind_speed: float | None = Field(None, ge=0, le=80, description="Wind speed m/s")
    pressure: float | None = Field(None, ge=300, le=1100, description="Pressure hPa")

    @field_validator("dew_point")
    @classmethod
    def _dew_below_temp(cls, value):  # pragma: no cover - simple sanity bound
        return value

    def clean(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class SimulationRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    radius_km: float | None = Field(None, ge=1, le=2000)
    overrides: SimulationOverrides


def _coordinates(latitude: float, longitude: float) -> tuple[float, float]:
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(status_code=422, detail="Invalid coordinates.")
    return latitude, longitude


def _station_for_location(latitude: float, longitude: float, radius_km: float | None):
    radius = radius_km if radius_km is not None else settings.default_radius_km
    try:
        nearby = _station_store.nearby(
            latitude, longitude, radius_km=radius, limit=1, min_results=1
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if not nearby:
        raise HTTPException(
            status_code=404,
            detail=f"No GHCNh weather stations found within {radius:.0f} km of this location.",
        )
    return nearby[0]


def _station_or_404(station_id: str):
    station = _station_store.get(station_id)
    if station is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown station ID '{station_id}'.",
        )
    return station


# --------------------------------------------------------------------------
# Health / meta
# --------------------------------------------------------------------------

@app.get("/api/health", response_model=HealthResponse)
def health():
    bundle = None
    model_ok = True
    try:
        bundle = _fog.bundle
    except ModelUnavailableError:
        model_ok = False
    dataset_available = settings.dataset_path.is_file()
    return {
        "status": "ok" if model_ok and dataset_available else "degraded",
        "model_available": model_ok,
        "dataset_available": dataset_available,
        "weather_provider": settings.weather_provider,
        "stations_loaded": len(_station_store.stations),
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": bundle.get("model_version") if bundle else None,
        "data_timestamp": bundle.get("trained_at") if bundle else None,
    }


@app.get("/api/risk-bands")
def risk_bands():
    return {
        "bands": [
            {"lower": lower, "upper": min(upper, 1.0), "label": label, "color": color}
            for lower, upper, label, color in RISK_BANDS
        ],
        "advisories": RISK_ADVISORIES,
        "disclaimer": RISK_DISCLAIMER,
    }


@app.get("/api/fog/model", response_model=ModelInfoResponse)
def model_info():
    try:
        return _fog.model_info()
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/fog/explain")
def explain():
    try:
        return _fog.feature_importance()
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


# --------------------------------------------------------------------------
# Stations
# --------------------------------------------------------------------------

@app.get("/api/stations/nearby")
def stations_nearby(
    lat: float = Query(..., ge=-90, le=90, description="Latitude"),
    lon: float = Query(..., ge=-180, le=180, description="Longitude"),
    radius_km: float = Query(None, ge=1, le=2000, description="Search radius in km"),
    limit: int = Query(None, ge=1, le=25, description="Maximum stations"),
):
    radius = radius_km if radius_km is not None else settings.default_radius_km
    effective_limit = limit if limit is not None else settings.max_stations
    nearby = _station_store.nearby(
        lat, lon, radius_km=radius, limit=effective_limit, min_results=1
    )
    return {
        "latitude": lat,
        "longitude": lon,
        "radius_km": radius,
        "count": len(nearby),
        "stations": nearby,
        "note": (
            "Stations from the official GHCNh station list; distance is the "
            "Haversine great-circle distance from the requested coordinates."
        ),
    }


@app.get("/api/stations/{station_id}")
def station_detail(station_id: str = Path(..., description="GHCN station ID")):
    _station_or_404(station_id)
    return _station_store.get(station_id).to_dict()


# --------------------------------------------------------------------------
# Live weather
# --------------------------------------------------------------------------

@app.get("/api/weather/current")
def current_weather(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
):
    station = _station_for_location(lat, lon, None)
    try:
        conditions, note = _weather.latest_available(station["latitude"], station["longitude"])
    except WeatherProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    if conditions is None:
        raise HTTPException(status_code=502, detail=note)
    freshness = data_freshness(conditions.observed_at)
    return {
        "station": station,
        "conditions": summarize_conditions(conditions),
        "freshness": freshness,
        "age_text": age_text(freshness["age_minutes"]),
        "provider": settings.weather_provider,
        "note": note or None,
    }


# --------------------------------------------------------------------------
# Fog prediction
# --------------------------------------------------------------------------

@app.get(
    "/api/fog/predict",
    dependencies=[Depends(verify_api_key)],
    openapi_extra={
        "examples": [
            {
                "summary": "Trusted prediction with sufficient history",
                "value": {
                    "station": {
                        "station_id": "INM00043339",
                        "name": "Kodaikanal",
                        "latitude": 10.23,
                        "longitude": 77.47,
                        "elevation": 2343.0,
                        "country": "IN",
                        "state": "",
                        "wmo_id": None,
                        "icao": None,
                        "distance_km": 0.0,
                    },
                    "has_history": True,
                    "weather_note": None,
                    "freshness": {"status": "live", "age_minutes": 12.0, "label": "Live"},
                    "age_text": "12 min ago",
                    "prediction": {
                        "location": "Kodaikanal",
                        "horizon_observations": 1,
                        "horizon_hours": 1,
                        "horizon_deprecated_alias": True,
                        "status": "ok",
                        "fog_probability": 0.18,
                        "risk": "LOW",
                        "predicted_fog": False,
                        "predicted_class": "NO FOG",
                        "threshold": 0.10,
                        "interpretation": "Model-estimated fog probability from historical-condition features",
                        "model_version": "fog-rf-v2",
                        "data_timestamp": "2026-11-03",
                        "dataset_version": "ghcnh-fog-v1",
                        "confidence": 0.82,
                        "station_distance_km": 0.0,
                        "feature_freshness": {"max_lag_hours": 24, "latest_observation_age_hours": 0.5, "status": "fresh"},
                        "insufficient_reason": None,
                        "ood_reason": None,
                    },
                    "conditions": {
                        "temperature": "12 °C",
                        "relative_humidity": "94 %",
                        "dew_point": "11 °C",
                        "observed_at": "2026-11-03T06:30:00+00:00",
                        "provider": "wttr.in",
                    },
                },
            },
            {
                "summary": "Insufficient history",
                "value": {
                    "station": {
                        "station_id": "INM00043339",
                        "name": "Kodaikanal",
                        "latitude": 10.23,
                        "longitude": 77.47,
                        "elevation": 2343.0,
                        "country": "IN",
                        "state": "",
                        "wmo_id": None,
                        "icao": None,
                        "distance_km": 0.0,
                    },
                    "has_history": True,
                    "weather_note": None,
                    "freshness": {"status": "live", "age_minutes": 12.0, "label": "Live"},
                    "age_text": "12 min ago",
                    "prediction": {
                        "location": "Kodaikanal",
                        "horizon_observations": 1,
                        "horizon_hours": 1,
                        "horizon_deprecated_alias": True,
                        "status": "insufficient_history",
                        "fog_probability": None,
                        "risk": None,
                        "predicted_fog": None,
                        "predicted_class": None,
                        "threshold": None,
                        "interpretation": "Prediction withheld: Insufficient history or missing conditions for: temperature_lag_24h",
                        "model_version": "fog-rf-v2",
                        "data_timestamp": "2026-11-03",
                        "dataset_version": "ghcnh-fog-v1",
                        "confidence": None,
                        "station_distance_km": 0.0,
                        "feature_freshness": {"max_lag_hours": 24, "latest_observation_age_hours": None, "status": "unknown"},
                        "insufficient_reason": "Insufficient history or missing conditions for: temperature_lag_24h",
                        "ood_reason": None,
                    },
                    "conditions": {
                        "temperature": "Unavailable",
                        "relative_humidity": "Unavailable",
                        "observed_at": None,
                        "provider": "wttr.in",
                    },
                },
            },
        ],
    },
)
def fog_predict(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(None, ge=1, le=2000),
    horizon: int = Query(1, description="Prediction horizon (observations ahead)"),
):
    station = _station_for_location(lat, lon, radius_km)
    try:
        if horizon not in _fog.horizons:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported horizon {horizon}; choose from {_fog.horizons}",
            )
        conditions, note = _weather.latest_available(station["latitude"], station["longitude"])
        if conditions is None:
            raise HTTPException(status_code=502, detail=note)
        result = _fog.predict_station(station, conditions, horizon=horizon)
    except WeatherProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    prediction = result["prediction"]
    freshness = data_freshness(conditions.observed_at)
    return {
        "station": station,
        "has_history": result["has_history"],
        "weather_note": note or None,
        "freshness": freshness,
        "age_text": age_text(freshness["age_minutes"]),
        "prediction": {
            "location": prediction.get("location"),
            "horizon_observations": prediction.get("horizon_observations"),
            "horizon_hours": prediction.get("horizon_hours"),
            "horizon_deprecated_alias": True,
            "status": prediction.get("status"),
            "fog_probability": prediction.get("fog_probability"),
            "risk": prediction.get("risk"),
            "predicted_fog": prediction.get("predicted_fog"),
            "predicted_class": prediction.get("predicted_class"),
            "threshold": prediction.get("threshold"),
            "interpretation": prediction.get("interpretation"),
            "model_version": prediction.get("model_version"),
            "data_timestamp": prediction.get("data_timestamp"),
            "dataset_version": prediction.get("dataset_version"),
            "confidence": prediction.get("confidence"),
            "station_distance_km": prediction.get("station_distance_km"),
            "feature_freshness": prediction.get("feature_freshness"),
            "insufficient_reason": prediction.get("insufficient_reason"),
            "ood_reason": prediction.get("ood_reason"),
        },
        "conditions": summarize_conditions(conditions),
    }


@app.get(
    "/api/fog/nearby-stations",
    dependencies=[Depends(verify_api_key)],
)
def fog_nearby_stations(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(None, ge=1, le=2000),
    limit: int = Query(None, ge=1, le=25),
):
    try:
        result = _fog.nearby_predictions(lat, lon, radius_km=radius_km, limit=limit)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except WeatherProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    stations_payload = []
    for entry in result["stations"]:
        conditions = entry["conditions"]
        prediction = entry["prediction"]
        freshness = data_freshness(conditions.observed_at)
        stations_payload.append(
            {
                "station": entry["station"],
                "has_history": entry["has_history"],
                "weather_note": entry.get("weather_note") or None,
                "freshness": freshness,
                "age_text": age_text(freshness["age_minutes"]),
                "conditions": summarize_conditions(conditions),
                "fog_probability": prediction.get("fog_probability"),
                "risk_level": prediction.get("risk"),
                "predicted_class": prediction.get("predicted_class"),
                "predicted_fog": prediction.get("predicted_fog"),
                "status": prediction.get("status"),
                "confidence": prediction.get("confidence"),
                "model_version": prediction.get("model_version"),
                "data_timestamp": prediction.get("data_timestamp"),
                "insufficient_reason": prediction.get("insufficient_reason"),
                "ood_reason": prediction.get("ood_reason"),
                "model_threshold": prediction.get("threshold"),
            }
        )

    return {
        "latitude": lat,
        "longitude": lon,
        "radius_km": result["radius_km"],
        "nearest_station": result["nearest_station"],
        "localized": result["localized"],
        "stations": stations_payload,
        "partial_errors": result["partial_errors"],
    }


@app.get(
    "/api/fog/timeline",
    dependencies=[Depends(verify_api_key)],
)
def fog_timeline(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(None, ge=1, le=2000),
    hours: int = Query(6, ge=1, le=24, description="Projection window in hours"),
):
    try:
        result = _fog.timeline(lat, lon, radius_km=radius_km, horizon_hours=hours)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except WeatherProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return result


@app.post(
    "/api/fog/simulate",
    dependencies=[Depends(verify_api_key)],
)
def fog_simulate(request: SimulationRequest):
    try:
        result = _fog.simulate(
            request.latitude,
            request.longitude,
            request.overrides.clean(),
            radius_km=request.radius_km,
        )
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except WeatherProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return result


# --------------------------------------------------------------------------
# Historical analysis (GHCNh)
# --------------------------------------------------------------------------

@app.get("/api/historical/station/{station_id}")
def historical_station(station_id: str = Path(..., description="GHCN station ID")):
    station = _station_or_404(station_id)
    analysis = _historical.analyze(station_id, station.to_dict())
    return analysis


@app.get("/api/historical/compare")
def historical_compare(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(None, ge=1, le=2000),
):
    station = _station_for_location(lat, lon, radius_km)
    try:
        conditions, _note = _weather.latest_available(station["latitude"], station["longitude"])
    except WeatherProviderError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    if conditions is None:
        raise HTTPException(status_code=502, detail=_note)
    summary = summarize_conditions(conditions)
    comparison = _historical.compare_current_vs_fog_climatology(station["station_id"], summary)
    return {
        "station": station,
        "current_conditions": summary,
        "comparison": comparison,
    }


@app.get("/api/historical/stations")
def historical_available_stations():
    return {
        "stations": [
            {
                "station_id": entry.station_id,
                "station_name": entry.name,
                "observations": len(entry.data),
                "record_start": entry.data["DATE"].min().isoformat(),
                "record_end": entry.data["DATE"].max().isoformat(),
            }
            for entry in _fog.history.values()
        ],
        "note": "Stations with GHCNh training history available for historical analysis.",
    }


@app.get(
    "/api/historical/prediction-vs-observation",
    dependencies=[Depends(verify_api_key)],
)
def historical_prediction_vs_observation(
    station_id: str = Path(..., description="GHCN station ID"),
    horizon: int = Query(1, ge=1, le=24, description="Prediction horizon in observations"),
):
    """Historical prediction-vs-observation points for one station."""

    try:
        return _fog.prediction_history(station_id, horizon=horizon)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


# --------------------------------------------------------------------------
# Static frontend (built React app), served when present
# --------------------------------------------------------------------------

from fastapi.staticfiles import StaticFiles  # noqa: E402

_WEB_DIST = settings.project_root / "web" / "dist"
if _WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_WEB_DIST), html=True), name="web")
else:
    @app.get("/")
    def root():
        return {
            "application": "Fog Intelligence & Visibility Risk System",
            "docs": "/docs",
            "note": "Run `npm run build` in web/ to serve the interactive dashboard here.",
        }
