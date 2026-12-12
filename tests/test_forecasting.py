import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prediction.risk import risk_level
from training.config import TrainingConfig
from training.feature_engineering import build_forecast_dataset, predictor_columns
from training.train import split_frame


def _frame() -> pd.DataFrame:
    rows = []
    for station, base in [("A", 0.0), ("B", 1000.0)]:
        for hour in range(8):
            rows.append({
                "STATION": station,
                "Station_name": station,
                "DATE": pd.Timestamp("2024-01-01") + pd.Timedelta(days=hour, hours=hour % 24),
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
    return build_forecast_dataset(pd.DataFrame(rows))


class ForecastingTests(unittest.TestCase):
    def setUp(self):
        self.data = _frame()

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


class LeakageTests(unittest.TestCase):
    def setUp(self):
        self.data = _frame()

    def test_no_future_observation_leaks_into_lag_features(self):
        # The row that predicts fog_1h at hour h may only use observations from hours < h.
        row = self.data.loc[self.data.STATION == "A"].sort_values("DATE").iloc[5]
        self.assertEqual(row["fog_1h"], 1)
        self.assertEqual(row["temperature_lag_1h"], 4)
        self.assertEqual(row["temperature_lag_3h"], 2)
        self.assertTrue(pd.isna(row["temperature_lag_6h"]))

    def test_mutating_future_data_cannot_change_past_features(self):
        source = self.data.drop(
            columns=["fog_1h", "fog_3h", "fog_6h"]
        ).copy()
        changed = source.copy()
        future_index = changed.index[
            (changed["STATION"] == "A") & (changed["DATE"] > pd.Timestamp("2024-01-05"))
        ]
        changed.loc[future_index, "temperature"] = -40_000
        original_features = build_forecast_dataset(source)
        changed_features = build_forecast_dataset(changed)
        past = original_features["DATE"] <= pd.Timestamp("2024-01-05")
        columns = predictor_columns()
        pd.testing.assert_frame_equal(
            original_features.loc[past, columns].reset_index(drop=True),
            changed_features.loc[past, columns].reset_index(drop=True),
        )

    def test_chronological_split_has_no_leakage(self):
        frame = self.data.copy()
        config = TrainingConfig(
            stations=("A",),
            horizons=(1,),
            train_start=date(2024, 1, 1),
            train_end=date(2024, 1, 1),
            validation_start=date(2024, 1, 3),
            validation_end=date(2024, 1, 3),
            test_start=date(2024, 1, 5),
            test_end=date(2024, 1, 8),
        )
        splits = split_frame(frame, config)
        self.assertFalse((splits["validation"]["DATE"] == pd.Timestamp("2024-01-02")).any())
        self.assertFalse((splits["test"]["DATE"] == pd.Timestamp("2024-01-04")).any())
        train_end = splits["train"]["DATE"].max()
        self.assertEqual(train_end, pd.Timestamp("2024-01-01"))
        self.assertTrue((splits["validation"]["DATE"].dt.date == date(2024, 1, 3)).all())
        self.assertTrue((splits["test"]["DATE"].dt.date >= date(2024, 1, 5)).all())


if __name__ == "__main__":
    unittest.main()
