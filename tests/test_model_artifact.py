"""Integration smoke tests for the checked-in Git LFS model bundle."""

from pathlib import Path
import unittest

import joblib

from prediction.model_compat import validate_model_compatibility


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "fog_forecast.joblib"


class ModelArtifactTests(unittest.TestCase):
    def test_saved_model_loads_and_matches_pinned_sklearn(self):
        self.assertTrue(MODEL_PATH.is_file(), "Git LFS model artifact is missing")
        self.assertGreater(MODEL_PATH.stat().st_size, 1_000_000, "Git LFS pointer was not downloaded")
        bundle = joblib.load(MODEL_PATH)
        validate_model_compatibility(bundle)
        self.assertEqual(bundle["horizons"], [1, 3, 6])
        self.assertEqual(set(bundle["models"]), {1, 3, 6})
        self.assertTrue(bundle["features"])
        self.assertEqual(bundle["model_version"], "fog-rf-v3")
        self.assertTrue(bundle["dataset_sha256"])
        self.assertTrue(all(
            bundle["metrics"][horizon]["calibration"]["calibrated"]
            for horizon in bundle["horizons"]
        ))
        self.assertTrue({
            "random_forest_calibrated",
            "logistic_regression_calibrated",
            "xgboost_balanced",
            "lightgbm_balanced",
        }.issubset({candidate["name"] for candidate in bundle["candidates"]}))


if __name__ == "__main__":
    unittest.main()
