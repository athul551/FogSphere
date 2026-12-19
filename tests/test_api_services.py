import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.config import Settings
from api.stations import Station, StationStore
from prediction.features import (
    apply_overrides,
    conditions_from_provider,
    haversine_km,
)
from prediction.risk import data_freshness, risk_advisory, risk_level


class FakeSettings(Settings):
    def __init__(self):
        # Bypass frozen dataclass defaults with minimal test config.
        object.__setattr__(self, "weather_provider", "wttr.in")
        object.__setattr__(self, "default_radius_km", 100.0)
        object.__setattr__(self, "max_stations", 5)
        object.__setattr__(self, "min_stations", 1)
        object.__setattr__(self, "idw_power", 1.0)
        object.__setattr__(self, "idw_epsilon_km", 1.0)
        object.__setattr__(self, "weather_cache_ttl", 600)
        object.__setattr__(self, "historical_cache_ttl", 3600)


class HaversineTests(unittest.TestCase):
    def test_zero_distance(self):
        self.assertAlmostEqual(haversine_km(10, 20, 10, 20), 0.0, places=6)

    def test_known_distance(self):
        # One degree of latitude is ~111 km.
        distance = haversine_km(0, 0, 1, 0)
        self.assertTrue(110 < distance < 112, distance)


class RiskTests(unittest.TestCase):
    def test_bands(self):
        self.assertEqual(risk_level(0.05), "VERY LOW")
        self.assertEqual(risk_level(0.15), "LOW")
        self.assertEqual(risk_level(0.45), "MODERATE")
        self.assertEqual(risk_level(0.65), "HIGH")
        self.assertEqual(risk_level(0.85), "CRITICAL")

    def test_clamping(self):
        self.assertEqual(risk_level(-0.2), "VERY LOW")
        self.assertEqual(risk_level(1.7), "CRITICAL")

    def test_every_band_has_advisory(self):
        for band in ("VERY LOW", "LOW", "MODERATE", "HIGH", "CRITICAL"):
            self.assertTrue(risk_advisory(band))


class FreshnessTests(unittest.TestCase):
    def test_unavailable(self):
        result = data_freshness(None)
        self.assertEqual(result["status"], "unavailable")


class ConditionsTests(unittest.TestCase):
    def test_dew_point_computed_when_missing(self):
        conditions = conditions_from_provider(
            {
                "temperature": 20,
                "relative_humidity": 100,
                "observed_at": "2026-01-01T00:00:00+00:00",
            },
            "test",
        )
        self.assertAlmostEqual(conditions.dew_point, 20.0, places=1)

    def test_missing_values_stay_none(self):
        conditions = conditions_from_provider(
            {"temperature": 20, "observed_at": "2026-01-01T00:00:00+00:00"},
            "test",
        )
        self.assertIsNone(conditions.relative_humidity)
        self.assertIsNone(conditions.wind_speed)

    def test_summary_uses_unavailable(self):
        from prediction.features import summarize_conditions

        conditions = conditions_from_provider(
            {"observed_at": "2026-01-01T00:00:00+00:00"},
            "test",
        )
        summary = summarize_conditions(conditions)
        self.assertEqual(summary["temperature"], "Unavailable")


class StationStoreTests(unittest.TestCase):
    def _store(self):
        return StationStore(
            [
                Station("A", "Alpha", 10.0, 76.0, 100.0, "IN", "", "", ""),
                Station("B", "Beta", 10.5, 76.5, 200.0, "IN", "", "", ""),
                Station("C", "Gamma", -33.0, 151.0, None, "AU", "", "", ""),
            ]
        )

    def test_nearby_sorted_by_distance(self):
        store = self._store()
        nearby = store.nearby(10.1, 76.1, radius_km=200, limit=5)
        self.assertEqual([s["station_id"] for s in nearby], ["A", "B"])

    def test_nearby_respects_radius(self):
        store = self._store()
        nearby = store.nearby(10.1, 76.1, radius_km=50, limit=5)
        self.assertEqual([s["station_id"] for s in nearby], ["A"])

    def test_get_unknown(self):
        self.assertIsNone(self._store().get("Z"))

    def test_far_location_returns_empty(self):
        store = self._store()
        self.assertEqual(store.nearby(0.0, 0.0, radius_km=10), [])


class OverrideTests(unittest.TestCase):
    def _row(self):
        return pd.DataFrame(
            [
                {
                    "temperature": 25.0,
                    "relative_humidity": 60.0,
                    "wind_speed": 3.0,
                    "station_level_pressure": 1010.0,
                    "dew_point_temperature": 16.0,
                }
            ]
        )

    def test_dew_point_depression_recomputed(self):
        row = apply_overrides(self._row(), {"temperature": 18.0})
        self.assertAlmostEqual(row["dew_point_depression"].iloc[0], 2.0)
        self.assertAlmostEqual(row["temp_dew_difference"].iloc[0], 2.0)

    def test_humidity_moves_dew_point_consistently(self):
        row = apply_overrides(self._row(), {"relative_humidity": 100.0})
        self.assertAlmostEqual(row["dew_point_temperature"].iloc[0], row["temperature"].iloc[0], places=1)

    def test_pressure_override_uses_api_field_name(self):
        row = apply_overrides(self._row(), {"pressure": 1000.0})
        self.assertEqual(row["station_level_pressure"].iloc[0], 1000.0)

    def test_pressure_override_accepts_feature_name(self):
        row = apply_overrides(self._row(), {"station_level_pressure": 1005.0})
        self.assertEqual(row["station_level_pressure"].iloc[0], 1005.0)

    def test_temperature_and_humidity_override_recompute_derived_features(self):
        row = apply_overrides(
            self._row(),
            {"temperature": 18.0, "relative_humidity": 100.0},
        )
        self.assertAlmostEqual(row["dew_point_temperature"].iloc[0], 18.0, places=1)
        self.assertAlmostEqual(row["dew_point_depression"].iloc[0], 0.0, places=1)
        self.assertAlmostEqual(row["humidity_temp"].iloc[0], 1800.0)

    def test_combined_simulator_overrides_are_all_applied(self):
        row = apply_overrides(
            self._row(),
            {
                "temperature": 18.0,
                "relative_humidity": 75.0,
                "wind_speed": 5.0,
                "pressure": 1000.0,
            },
        )
        self.assertEqual(row["temperature"].iloc[0], 18.0)
        self.assertEqual(row["relative_humidity"].iloc[0], 75.0)
        self.assertEqual(row["wind_speed"].iloc[0], 5.0)
        self.assertEqual(row["station_level_pressure"].iloc[0], 1000.0)


if __name__ == "__main__":
    unittest.main()
