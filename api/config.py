"""Runtime configuration for the fog intelligence API.

All settings can be overridden with environment variables (a local ``.env`` is
loaded when present). API keys are never hardcoded; they are read from the
environment only. When ``FOG_API_KEY`` is set, prediction endpoints require the
matching ``X-API-Key`` header.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # Optional dependency; the API works without it using process env vars.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Live weather provider selection (currently: "wttr.in").
    weather_provider: str = field(default_factory=lambda: os.getenv("WEATHER_PROVIDER", "wttr.in"))

    # Optional API keys for future providers (never required for wttr.in).
    open_weather_key: str = field(default_factory=lambda: os.getenv("OPENWEATHER_API_KEY", ""))
    weatherapi_key: str = field(default_factory=lambda: os.getenv("WEATHERAPI_KEY", ""))
    api_key: str = field(default_factory=lambda: os.getenv("FOG_API_KEY", ""))

    # Station search
    default_radius_km: float = field(default_factory=lambda: _env_float("STATION_RADIUS_KM", 100.0))
    max_stations: int = field(default_factory=lambda: _env_int("MAX_STATIONS", 8))
    min_stations: int = field(default_factory=lambda: _env_int("MIN_STATIONS", 1))

    # Caching (seconds)
    weather_cache_ttl: int = field(default_factory=lambda: _env_int("WEATHER_CACHE_TTL", 600))
    historical_cache_ttl: int = field(default_factory=lambda: _env_int("HISTORICAL_CACHE_TTL", 3600))

    # Rate limiting
    rate_limit_requests: int = field(default_factory=lambda: _env_int("RATE_LIMIT_REQUESTS", 60))
    rate_limit_window_seconds: int = field(default_factory=lambda: _env_int("RATE_LIMIT_WINDOW_SECONDS", 60))

    # Distance weighting for localized risk (IDW)
    idw_power: float = field(default_factory=lambda: _env_float("IDW_POWER", 1.0))
    idw_epsilon_km: float = field(default_factory=lambda: _env_float("IDW_EPSILON_KM", 1.0))

    # Paths
    project_root: Path = PROJECT_ROOT
    dataset_path: Path = PROJECT_ROOT / "data" / "processed" / "weather_dataset.csv"
    station_list_path: Path = PROJECT_ROOT / "data" / "stations" / "ghcnh-station-list.csv"
    model_path: Path = PROJECT_ROOT / "model" / "fog_forecast.joblib"

    # CORS: strict allow-list only (defaults are local development origins).
    allowed_origins: list = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        ]
    )

    # API key enforcement (optional; required before public deployment).
    require_api_key: bool = field(default_factory=lambda: bool(os.getenv("FOG_API_KEY", "")))


def load_settings() -> Settings:
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env")
    return Settings()
