"""Historical GHCNh analysis for stations with training data.

Clearly separated from live data: everything here derives from the checked-in
GHCNh training dataset (historical observations through the dataset's latest
timestamp), never from the live weather provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from training.feature_engineering import build_forecast_dataset
from training.preprocess import load_observations


@dataclass
class HistoricalAnalysis:
    station_id: str
    station_name: str
    payload: dict


class HistoricalService:
    def __init__(self, settings, fog_service):
        self.settings = settings
        self.fog = fog_service

    def _station_frame(self, station_id: str) -> pd.DataFrame | None:
        history = self.fog.station_history(station_id)
        return history.data if history else None

    def analyze(self, station_id: str, station_meta: dict | None = None) -> dict:
        frame = self._station_frame(station_id)
        if frame is None or frame.empty:
            return {
                "station_id": station_id,
                "available": False,
                "message": (
                    "No GHCNh training history is available for this station. "
                    "Historical analysis requires a station present in the processed dataset."
                ),
            }

        fog_rows = frame[frame["fog"] == 1]
        visibility = frame["visibility"].dropna()
        total = len(frame)
        fog_count = int(frame["fog"].sum())

        def _mean(column: str) -> float | None:
            if fog_rows.empty or column not in fog_rows:
                return None
            value = fog_rows[column].mean()
            return None if pd.isna(value) else round(float(value), 2)

        month_fog = (
            frame.groupby("month")["fog"].mean().mul(100).round(1).to_dict()
        )
        hour_fog = (
            frame.groupby("hour")["fog"].mean().mul(100).round(1).to_dict()
        )

        visibility_stats = None
        if not visibility.empty:
            visibility_stats = {
                "count": int(visibility.size),
                "mean": round(float(visibility.mean()), 2),
                "median": round(float(visibility.median()), 2),
                "min": round(float(visibility.min()), 2),
                "max": round(float(visibility.max()), 2),
                "note": "GHCNh encoded visibility values; units not established by this repository.",
            }

        latest_stamp = frame["DATE"].max()

        return {
            "station_id": station_id,
            "station_name": station_meta["name"] if station_meta else (
                self.fog.station_history(station_id).name if self.fog.station_history(station_id) else station_id
            ),
            "available": True,
            "data_kind": "historical (GHCNh observations; not live)",
            "record_start": frame["DATE"].min().isoformat(),
            "record_end": latest_stamp.isoformat(),
            "observations": total,
            "fog_events": fog_count,
            "fog_frequency_percent": round(100.0 * fog_count / total, 3) if total else 0.0,
            "avg_temperature_during_fog": _mean("temperature"),
            "avg_humidity_during_fog": _mean("relative_humidity"),
            "avg_wind_speed_during_fog": _mean("wind_speed"),
            "avg_dew_point_during_fog": _mean("dew_point_temperature"),
            "monthly_fog_frequency_percent": {int(k): v for k, v in month_fog.items()},
            "hourly_fog_frequency_percent": {int(k): v for k, v in hour_fog.items()},
            "visibility_statistics": visibility_stats,
        }

    def compare_current_vs_fog_climatology(
        self, station_id: str, conditions_summary: dict
    ) -> dict:
        """Compare live readings with the station's historical fog conditions."""

        frame = self._station_frame(station_id)
        if frame is None or frame.empty:
            return {"available": False}
        fog_rows = frame[frame["fog"] == 1]
        if fog_rows.empty:
            return {"available": False, "message": "No fog events recorded for this station."}

        def climatology(column: str) -> dict | None:
            if column not in fog_rows:
                return None
            series = fog_rows[column].dropna()
            if series.empty:
                return None
            return {
                "fog_mean": round(float(series.mean()), 2),
                "fog_min": round(float(series.min()), 2),
                "fog_max": round(float(series.max()), 2),
            }

        return {
            "available": True,
            "note": (
                "Live values are compared against this station's historical observations "
                "during recorded fog events (GHCNh)."
            ),
            "current": conditions_summary,
            "fog_climatology": {
                "temperature": climatology("temperature"),
                "relative_humidity": climatology("relative_humidity"),
                "wind_speed": climatology("wind_speed"),
                "dew_point_temperature": climatology("dew_point_temperature"),
                "dew_point_depression": climatology("dew_point_depression"),
            },
        }
