"""Live weather abstraction with a pluggable provider registry.

``WeatherProvider`` defines the contract; ``WttrProvider`` implements it with
the free wttr.in service (no API key required). Additional providers can be
registered later (e.g. OpenWeather, WeatherAPI) via ``register_provider``.
Responses are cached per-coordinate for a configurable TTL so live weather is
not re-requested on every dashboard refresh.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

import requests

from prediction.features import LiveConditions, conditions_from_provider

logger = logging.getLogger("api.weather")

USER_AGENT = "FogIntelligence/2.0 (+https://github.com/fog-prediction)"
REQUEST_TIMEOUT = 15.0


class WeatherProviderError(RuntimeError):
    """Raised when a live-weather provider cannot be reached or parsed."""


class WeatherProvider(ABC):
    """Contract for live/current weather sources."""

    name: str = "unknown"

    @abstractmethod
    def current(self, latitude: float, longitude: float) -> LiveConditions:
        """Return the latest available observation for a coordinate."""

    @abstractmethod
    def forecast(self, latitude: float, longitude: float) -> list[dict]:
        """Return provider forecast entries, each with ``observed_at`` UTC.

        Entry keys mirror ``conditions_from_provider`` input:
        temperature, dew_point, relative_humidity, wind_speed, wind_direction,
        pressure, visibility, cloud_cover, precipitation.
        """


class WttrProvider(WeatherProvider):
    """wttr.in provider — current conditions plus a 3-day/3-hourly outlook."""

    name = "wttr.in"
    base_url = "https://wttr.in"

    def _fetch(self, latitude: float, longitude: float) -> dict:
        try:
            response = requests.get(
                f"{self.base_url}/{latitude},{longitude}",
                params={"format": "j1"},
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            raise WeatherProviderError(f"Live weather request failed: {error}") from error
        except ValueError as error:
            raise WeatherProviderError(f"Live weather response was not valid JSON: {error}") from error

    def current(self, latitude: float, longitude: float) -> LiveConditions:
        payload = self._fetch(latitude, longitude)
        conditions = payload.get("current_condition") or []
        if not conditions:
            raise WeatherProviderError("Live weather response did not contain current conditions")
        current = conditions[0]
        # wttr.in's current_condition payload is presented as the provider's
        # latest available observation, but it does not expose a reliable field
        # timestamp. Record the fetch time explicitly as an assessed timestamp.
        observed_at = datetime.now(timezone.utc)
        return conditions_from_provider(
            {
                "temperature": current.get("temp_C"),
                "relative_humidity": current.get("humidity"),
                "wind_speed": _kmph_to_ms(current.get("windspeedKmph")),
                "wind_direction": current.get("winddirDegree"),
                "pressure": current.get("pressure"),
                "visibility": _miles_to_m(current.get("visibilityMiles")),
                "cloud_cover": current.get("cloudcover"),
                "precipitation": current.get("precipMM"),
                "observed_at": observed_at.isoformat(),
            },
            self.name,
        )

    def forecast(self, latitude: float, longitude: float) -> list[dict]:
        payload = self._fetch(latitude, longitude)
        entries: list[dict] = []
        now = datetime.now(timezone.utc)
        for day in payload.get("weather", []):
            try:
                date = datetime.strptime(str(day.get("date", "")), "%Y-%m-%d").date()
            except ValueError:
                continue
            for hour_block in day.get("hourly", []):
                try:
                    hour = int(hour_block.get("time", "0")) // 100
                except (TypeError, ValueError):
                    hour = 0
                stamp = datetime(date.year, date.month, date.day, hour, tzinfo=timezone.utc)
                if stamp < now - timedelta(minutes=30):
                    continue
                entries.append(
                    {
                        "observed_at": stamp,
                        "temperature": hour_block.get("tempC"),
                        "dew_point": hour_block.get("DewPointC"),
                        "relative_humidity": hour_block.get("humidity"),
                        "wind_speed": _kmph_to_ms(hour_block.get("windspeedKmph")),
                        "wind_direction": hour_block.get("winddirDegree"),
                        "pressure": hour_block.get("pressure"),
                        "visibility": _miles_to_m(hour_block.get("visibilityMiles")),
                        "cloud_cover": hour_block.get("cloudcover"),
                        "precipitation": hour_block.get("precipMM"),
                        "chance_of_fog": hour_block.get("chanceoffog"),
                    }
                )
        return entries


def _kmph_to_ms(value) -> float | None:
    try:
        return float(value) / 3.6
    except (TypeError, ValueError):
        return None


def _miles_to_m(value) -> float | None:
    try:
        return float(value) * 1609.34
    except (TypeError, ValueError):
        return None


_REGISTRY: dict[str, Callable[[], WeatherProvider]] = {}


def register_provider(name: str, factory: Callable[[], WeatherProvider]) -> None:
    _REGISTRY[name.lower()] = factory


register_provider("wttr.in", WttrProvider)


@dataclass
class CachedEntry:
    value: LiveConditions
    fetched_at: float


class LiveWeatherService:
    """Facade combining the configured provider with a TTL cache.

    The cache is keyed by rounded coordinates (0.01 degrees ≈ 1.1 km) so the
    same station location always shares a cache slot, and cached values are
    only served while they are younger than the configured TTL.
    """

    def __init__(self, provider: WeatherProvider, ttl_seconds: int = 600):
        self.provider = provider
        self.ttl_seconds = ttl_seconds
        self._cache: dict[tuple[float, float], CachedEntry] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(latitude: float, longitude: float) -> tuple[float, float]:
        return (round(float(latitude), 2), round(float(longitude), 2))

    def current(self, latitude: float, longitude: float) -> LiveConditions:
        key = self._key(latitude, longitude)
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(key)
            if entry and now - entry.fetched_at < self.ttl_seconds:
                return entry.value
        conditions = self.provider.current(latitude, longitude)
        with self._lock:
            self._cache[key] = CachedEntry(conditions, time.monotonic())
        return conditions

    def latest_available(
        self, latitude: float, longitude: float, max_age_seconds: int = 6 * 3600
    ) -> tuple[LiveConditions | None, str]:
        """Return fresh conditions, or the newest cached observation with a note.

        Used for graceful degradation: if the live provider is unavailable the
        service returns the most recent cached observation (bounded by
        ``max_age_seconds``) together with a human-readable staleness note, or
        ``(None, note)`` when nothing acceptable exists.
        """
        try:
            return self.current(latitude, longitude), ""
        except WeatherProviderError as error:
            logger.warning("Live weather unavailable: %s", error)
        key = self._key(latitude, longitude)
        with self._lock:
            entry = self._cache.get(key)
            age = time.monotonic() - entry.fetched_at if entry else None
        if entry is None:
            return None, "Live weather data temporarily unavailable. No recent observation exists for this location."
        if age is not None and age > max_age_seconds:
            return None, "Live weather data temporarily unavailable and the last observation is too old to display."
        age_minutes = int(age // 60) if age is not None else 0
        return entry.value, (
            "Live weather data temporarily unavailable. Showing the latest available observation "
            f"({age_minutes} minutes old)."
        )

    def forecast(self, latitude: float, longitude: float) -> list[dict]:
        return self.provider.forecast(latitude, longitude)


def build_weather_service(settings) -> LiveWeatherService:
    provider_name = settings.weather_provider.lower()
    factory = _REGISTRY.get(provider_name)
    if factory is None:
        raise WeatherProviderError(
            f"Unknown weather provider '{settings.weather_provider}'. "
            f"Available: {sorted(_REGISTRY)}"
        )
    return LiveWeatherService(factory(), ttl_seconds=settings.weather_cache_ttl)
