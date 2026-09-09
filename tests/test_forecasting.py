import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prediction.risk import risk_level
from training.feature_engineering import build_forecast_dataset, predictor_columns


class ForecastingTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for station, base in [("A", 0.0), ("B", 1000.0)]:
            for hour in range(8):
                rows.append({
                    "STATION": station,
                    "Station_name": station,
                    "DATE": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour),
                    "LATITUDE": 10,
                    "LONGITUDE": 76,
                    "ELEVATION": 10,
                    "temperature": base + hour,
                    "dew_point_temperature": base + hour - 1,
                    "relative_humidity": 80 + hour,
                    "wind_speed": 2,
                    "wind_direction": 90,
                    "station_level_pressure": 1000,
                    "fog": int(hour in (3, 6)),
                    "visibility": 10,
                })
        self.data = build_forecast_dataset(pd.DataFrame(rows))

    def test_lags_do_not_cross_station_boundaries(self):
        self.assertEqual(self.data.loc[self.data.STATION == "A", "temperature_lag_1h"].iloc[1], 0)
        self.assertEqual(self.data.loc[self.data.STATION == "B", "temperature_lag_1h"].iloc[1], 1000)

    def test_targets_are_future_observations(self):
        self.assertEqual(self.data.loc[self.data.STATION == "A", "fog_1h"].iloc[2], 1)

    def test_visibility_is_not_a_predictor(self):
        self.assertNotIn("visibility", predictor_columns())
        self.assertFalse(any(column.startswith("fog_") for column in predictor_columns()))

    def test_risk_bands(self):
        self.assertEqual(risk_level(0.00), "VERY LOW")
        self.assertEqual(risk_level(0.10), "LOW")
        self.assertEqual(risk_level(0.30), "MODERATE")
        self.assertEqual(risk_level(0.50), "HIGH")
        self.assertEqual(risk_level(0.70), "CRITICAL")
        self.assertEqual(risk_level(1.0), "CRITICAL")


if __name__ == "__main__":
    unittest.main()