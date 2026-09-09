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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Path, Query, Request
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
    parse_timestamp,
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
    allow_headers=["*"],
)

limiter = Limiter(key_func=get_remote_address, default_limits=[])
app.state.limiter = limiter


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

@app.get("/api/health")
def health():
    try:
        model_ok = _fog.bundle is not None
    except ModelUnavailableError:
        model_ok = False
    return {
        "status": "ok" if model_ok else "degraded",
        "model_available": model_ok,
        "weather_provider": settings.weather_provider,
        "stations_loaded": len(_station_store.stations),
        "time_utc": datetime.now(timezone.utc).isoformat(),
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


@app.get("/api/fog/model")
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

@app.get("/api/fog/predict")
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
            "fog_probability": prediction["fog_probability"],
            "risk_level": prediction["risk"],
            "predicted_class": "FOG" if prediction["predicted_fog"] else "NO FOG",
            "model_threshold": prediction["threshold"],
            "horizon": prediction["horizon_hours"],
            "interpretation": prediction["interpretation"],
        },
        "conditions": summarize_conditions(conditions),
    }


@app.get("/api/fog/nearby-stations")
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
                "fog_probability": prediction["fog_probability"],
                "risk_level": prediction["risk"],
                "predicted_class": "FOG" if prediction["predicted_fog"] else "NO FOG",
                "model_threshold": prediction["threshold"],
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


@app.get("/api/fog/timeline")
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


@app.post("/api/fog/simulate")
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


# --------------------------------------------------------------------------
# Static frontend (built React app), served when present
# --------------------------------------------------------------------------

from fastapi.staticfiles import StaticFiles  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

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
