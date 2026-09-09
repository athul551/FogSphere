"""GHCNh weather-station catalogue with fast nearby-station lookup.

Loads the official GHCNh station metadata once, then answers Haversine-based
"stations near me" queries. A coarse geographic bucket index avoids scanning
all ~39,000 stations for every request; the structure is intentionally simple
so it can later be replaced by PostgreSQL + PostGIS without changing callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from prediction.features import haversine_km

# Bucket size in degrees for the coarse spatial index.
BUCKET_DEGREES = 2.0


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    latitude: float
    longitude: float
    elevation: float | None
    country: str
    state: str
    wmo_id: str
    icao: str

    def to_dict(self) -> dict:
        return {
            "station_id": self.station_id,
            "name": self.name,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation": self.elevation,
            "country": self.country,
            "state": self.state,
            "wmo_id": self.wmo_id or None,
            "icao": self.icao or None,
        }


class StationStore:
    """In-memory station catalogue with a bucketed spatial index."""

    def __init__(self, stations: list[Station]):
        self.stations = stations
        self._by_id = {station.station_id: station for station in stations}
        self._buckets: dict[tuple[int, int], list[Station]] = {}
        for station in stations:
            key = self._bucket_key(station.latitude, station.longitude)
            self._buckets.setdefault(key, []).append(station)

    @staticmethod
    def _bucket_key(latitude: float, longitude: float) -> tuple[int, int]:
        return (int(latitude // BUCKET_DEGREES), int(longitude // BUCKET_DEGREES))

    def get(self, station_id: str) -> Station | None:
        return self._by_id.get(station_id)

    def nearby(
        self,
        latitude: float,
        longitude: float,
        radius_km: float = 100.0,
        limit: int = 8,
        min_results: int = 1,
    ) -> list[dict]:
        """Return stations sorted by distance, closest first.

        The search expands through neighbouring buckets until at least
        ``min_results`` stations inside the radius are found or the whole
        catalogue is covered. Each result includes the Haversine distance.
        """

        radius = max(1.0, min(2000.0, float(radius_km)))
        lat_span = radius / 111.0
        bucket_span = int(lat_span / BUCKET_DEGREES) + 1
        base = self._bucket_key(latitude, longitude)

        candidates: list[Station] = []
        seen_ids: set[str] = set()
        ring = 0
        while ring <= max(bucket_span, 1):
            for dlat in range(-ring, ring + 1):
                for dlon in range(-ring, ring + 1):
                    key = (base[0] + dlat, base[1] + dlon)
                    for station in self._buckets.get(key, ()):
                        if station.station_id not in seen_ids:
                            seen_ids.add(station.station_id)
                            candidates.append(station)
            inside = [
                station for station in candidates
                if haversine_km(latitude, longitude, station.latitude, station.longitude) <= radius
            ]
            if len(inside) >= min_results and ring >= bucket_span:
                break
            ring += 1
            if ring > 90:  # covers the whole globe with 2-degree buckets
                break

        scored = []
        for station in candidates:
            distance = haversine_km(latitude, longitude, station.latitude, station.longitude)
            if distance <= radius:
                scored.append((distance, station))
        scored.sort(key=lambda pair: pair[0])
        return [
            {**station.to_dict(), "distance_km": round(distance, 2)}
            for distance, station in scored[:limit]
        ]


@lru_cache(maxsize=1)
def load_station_store(station_list_path: str) -> StationStore:
    """Read the GHCNh station list CSV into a StationStore (cached)."""

    frame = pd.read_csv(
        station_list_path,
        dtype=str,
        keep_default_na=False,
        usecols=lambda column: column in {
            "GHCN_ID", "LATITUDE", "LONGITUDE", "ELEVATION", "STATE", "NAME", "WMO_ID", "ICAO", "ISO_CODE",
        },
    )
    stations: list[Station] = []
    for record in frame.to_dict(orient="records"):
        try:
            latitude = float(record.get("LATITUDE", ""))
            longitude = float(record.get("LONGITUDE", ""))
            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                continue
        except (TypeError, ValueError):
            continue
        elevation_raw = record.get("ELEVATION", "")
        try:
            elevation = float(elevation_raw) if elevation_raw not in ("", None) else None
        except (TypeError, ValueError):
            elevation = None
        name = str(record.get("NAME", "") or "").strip().title()
        if not name:
            continue
        stations.append(
            Station(
                station_id=str(record.get("GHCN_ID", "")).strip(),
                name=name,
                latitude=latitude,
                longitude=longitude,
                elevation=elevation,
                country=str(record.get("ISO_CODE", "") or "").strip(),
                state=str(record.get("STATE", "") or "").strip(),
                wmo_id=str(record.get("WMO_ID", "") or "").strip(),
                icao=str(record.get("ICAO", "") or "").strip(),
            )
        )
    if not stations:
        raise ValueError(f"No valid stations could be loaded from {station_list_path}")
    return StationStore(stations)
