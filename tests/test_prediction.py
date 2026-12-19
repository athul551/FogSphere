import sys
import unittest
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prediction.model_compat import ModelCompatibilityError, validate_model_compatibility
from prediction.predict import (
    INSUFFICIENT_HISTORY_STATUS,
    OUT_OF_DISTRIBUTION_STATUS,
    OK_STATUS,
    predict_fog,
)


def _bundle() -> dict:
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0, n_jobs=-1)),
        ]
    )
    return {
        "model_version": "test-bundle",
        "dataset_version": "test-dataset",
        "trained_at": "2026-01-01",
        "horizons": [1],
        "features": [
            "LATITUDE", "LONGITUDE", "ELEVATION", "temperature", "dew_point_temperature",
            "dew_point_depression", "relative_humidity", "wind_speed", "wind_direction",
            "station_level_pressure", "temperature_lag_1h", "relative_humidity_lag_1h",
            "wind_speed_lag_1h", "station_level_pressure_lag_1h", "dew_point_depression_lag_1h",
        ],
        "models": {1: pipeline},
        "thresholds": {1: 0.5},
        "training_context": {
            "feature_ranges": {"temperature": {"min": -40.0, "max": 50.0}},
            "stations": [{"station_id": "A", "latitude": 10.0, "longitude": 77.0}],
        },
    }


def _row() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [
                10.0, 77.0, 100.0, 12.0, 10.0, 2.0, 80.0, 2.0, 90.0, 1010.0,
                11.0, 82.0, 2.0, 1010.0, 2.0,
            ]
        ],
        columns=[
            "LATITUDE", "LONGITUDE", "ELEVATION", "temperature", "dew_point_temperature",
            "dew_point_depression", "relative_humidity", "wind_speed", "wind_direction",
            "station_level_pressure", "temperature_lag_1h", "relative_humidity_lag_1h",
            "wind_speed_lag_1h", "station_level_pressure_lag_1h", "dew_point_depression_lag_1h",
        ],
    )


class PredictionStatusTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("model", RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0, n_jobs=-1)),
            ]
        )
        self.bundle = _bundle()
        self.bundle["models"] = {1: self.pipeline}
        frame = pd.DataFrame(
            [
                [
                    10.0, 77.0, 100.0, 12.0, 10.0, 2.0, 80.0, 2.0, 90.0, 1010.0,
                    11.0, 82.0, 2.0, 1010.0, 2.0,
                ],
                [
                    10.0, 77.0, 100.0, 12.0, 10.0, 2.0, 80.0, 2.0, 90.0, 1010.0,
                    11.0, 82.0, 2.0, 1010.0, 2.0,
                ],
            ],
            columns=[
                "LATITUDE", "LONGITUDE", "ELEVATION", "temperature", "dew_point_temperature",
                "dew_point_depression", "relative_humidity", "wind_speed", "wind_direction",
                "station_level_pressure", "temperature_lag_1h", "relative_humidity_lag_1h",
                "wind_speed_lag_1h", "station_level_pressure_lag_1h", "dew_point_depression_lag_1h",
            ],
        )
        self.pipeline.fit(frame, [0, 1])

    def test_sufficient_history_returns_ok(self):
        result = predict_fog(_row(), "Test", 1, self.bundle, context={"history_rows": 30})
        self.assertEqual(result["status"], OK_STATUS)
        self.assertIsNotNone(result["fog_probability"])
        self.assertEqual(result["model_version"], "test-bundle")
        self.assertEqual(result["data_timestamp"], "2026-01-01")
        self.assertEqual(result["horizon_observations"], 1)
        self.assertEqual(result["horizon_hours"], 1)
        self.assertTrue(result["horizon_deprecated_alias"])
        self.assertIn("not N elapsed wall-clock hours", result["horizon_semantics"])
        self.assertEqual(result["dataset_version"], "test-dataset")
        self.assertIn("confidence", result)
        self.assertIn("feature_freshness", result)

    def test_insufficient_history_is_withheld(self):
        result = predict_fog(_row(), "Test", 1, self.bundle, context={"history_rows": 3})
        self.assertEqual(result["status"], INSUFFICIENT_HISTORY_STATUS)
        self.assertIsNone(result["fog_probability"])
        self.assertIsNotNone(result["insufficient_reason"])

    def test_out_of_distribution_is_withheld(self):
        row = _row()
        row.iloc[0, 0] = 19.0  # ~1000 km from the training station
        result = predict_fog(row, "Far", 1, self.bundle, context={"history_rows": 30})
        self.assertEqual(result["status"], OUT_OF_DISTRIBUTION_STATUS)
        self.assertIsNone(result["fog_probability"])
        self.assertIsNotNone(result["ood_reason"])

    def test_unsupported_horizon_raises(self):
        with self.assertRaises(ValueError):
            predict_fog(_row(), "Test", 24, self.bundle)


class ModelCompatibilityTests(unittest.TestCase):
    def test_exact_sklearn_version_is_required(self):
        import sklearn

        validate_model_compatibility({"sklearn_version": sklearn.__version__})
        with self.assertRaisesRegex(ModelCompatibilityError, "requires scikit-learn"):
            validate_model_compatibility({"sklearn_version": "0.0.0"})
        with self.assertRaisesRegex(ModelCompatibilityError, "no scikit-learn"):
            validate_model_compatibility({})


if __name__ == "__main__":
    unittest.main()
