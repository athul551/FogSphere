import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from training.metrics import choose_threshold, confidence_intervals, evaluate_metrics, threshold_sweep
from training.preprocess import validate_weather_frame
from training.train import station_heldout_splits, temporal_window_stats
from training.config import load_training_config


class PreprocessingTests(unittest.TestCase):
    def _write(self, frame: pd.DataFrame) -> str:
        handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
        frame.to_csv(handle, index=False)
        handle.close()
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        return handle.name

    def test_duplicate_timestamps_are_detected(self):
        path = self._write(
            pd.DataFrame(
                [
                    {"STATION": "A", "DATE": "2024-01-01 00:00:00", "temperature": 10.0, "fog": 0},
                    {"STATION": "A", "DATE": "2024-01-01 00:00:00", "temperature": 11.0, "fog": 0},
                ]
            )
        )
        report = validate_weather_frame(pd.read_csv(path))
        self.assertGreaterEqual(len(report["duplicate_timestamps"]), 1)

    def test_impossible_weather_readings_are_flagged(self):
        frame = pd.DataFrame(
            [
                {
                    "STATION": "A",
                    "DATE": "2024-01-01 00:00:00",
                    "temperature": 10.0,
                    "dew_point_temperature": 11.0,
                    "relative_humidity": 150.0,
                    "wind_speed": -2.0,
                    "station_level_pressure": 900.0,
                    "visibility": 10.0,
                }
            ]
        )
        report = validate_weather_frame(frame)
        flagged = {row["column"] for row in report["impossible_readings"]}
        self.assertIn("relative_humidity", flagged)
        self.assertIn("wind_speed", flagged)

    def test_impossible_values_are_masked_before_feature_engineering(self):
        frame = pd.DataFrame([
            {
                "STATION": "A",
                "DATE": "2024-01-01 00:00:00",
                "LATITUDE": 10.0,
                "LONGITUDE": 76.0,
                "temperature": 999.0,
                "dew_point_temperature": 8.0,
                "relative_humidity": 50.0,
                "fog": 0,
            }
        ])
        path = self._write(frame)
        from training.preprocess import load_observations

        loaded, report = load_observations(path)
        self.assertTrue(pd.isna(loaded.loc[0, "temperature"]))
        self.assertEqual(report.impossible_reading_rows, 1)
        self.assertEqual(report.duplicate_timestamp_rows, 0)

    def test_duplicate_load_rows_are_removed_and_counted(self):
        frame = pd.DataFrame([
            {"STATION": "A", "DATE": "2024-01-01 00:00:00", "fog": 0, "LATITUDE": 10.0, "LONGITUDE": 76.0, "temperature": 10.0, "dew_point_temperature": 8.0},
            {"STATION": "A", "DATE": "2024-01-01 00:00:00", "fog": 1, "LATITUDE": 10.0, "LONGITUDE": 76.0, "temperature": 11.0, "dew_point_temperature": 9.0},
        ])
        path = self._write(frame)
        from training.preprocess import load_observations

        loaded, report = load_observations(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(report.duplicate_timestamp_rows, 1)

    def test_unit_assumptions_are_recorded(self):
        report = validate_weather_frame(pd.DataFrame(columns=["STATION", "DATE"]))
        self.assertIn("visibility", report["units"])


class MetricsTests(unittest.TestCase):
    def test_threshold_sweep_scores_all_candidates(self):
        sweep = threshold_sweep([0, 0, 1, 1, 0, 0, 1], [0.1, 0.2, 0.9, 0.85, 0.3, 0.25, 0.8])
        self.assertEqual(len(sweep), 11)
        self.assertTrue(all("f1" in row for row in sweep))

    def test_choose_threshold_picks_highest_f1(self):
        choice = choose_threshold([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8])
        self.assertEqual(choice["threshold"], 0.25)

    def test_threshold_sweep_adapts_to_narrow_calibrated_scores(self):
        choice = choose_threshold(
            [0, 0, 0, 1],
            [0.011, 0.012, 0.013, 0.014],
            thresholds=(0.1, 0.2, 0.3),
        )
        self.assertEqual(choice["f1"], 1.0)
        self.assertGreater(choice["threshold"], 0.013)
        self.assertLessEqual(choice["threshold"], 0.014)

    def test_metrics_include_confusion_matrix(self):
        metrics = evaluate_metrics([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8], 0.5)
        self.assertIn("confusion_matrix", metrics)
        self.assertIn("pr_auc", metrics)
        self.assertIn("roc_auc", metrics)

    def test_confidence_intervals_are_bootstrapped(self):
        intervals = confidence_intervals([0, 0, 1, 1, 0, 0, 1, 1], [0.1, 0.2, 0.9, 0.85, 0.3, 0.25, 0.8, 0.75], 0.5)
        for key in ("precision", "recall", "f1", "pr_auc", "roc_auc"):
            self.assertIn(key, intervals)
            self.assertIn("lower", intervals[key])
            self.assertIn("upper", intervals[key])

    def test_station_heldout_splits_keep_complete_stations_separate(self):
        frame = pd.DataFrame([
            {"STATION": "A", "DATE": pd.Timestamp("2024-01-01")},
            {"STATION": "B", "DATE": pd.Timestamp("2024-01-02")},
        ])
        splits = station_heldout_splits(frame, ("B",))
        self.assertEqual(splits["training"]["STATION"].tolist(), ["A"])
        self.assertEqual(splits["heldout"]["STATION"].tolist(), ["B"])

    def test_temporal_window_stats_report_coverage(self):
        stats = temporal_window_stats(pd.DataFrame({"DATE": ["2024-01-01", "2024-01-03"]}))
        self.assertEqual(stats["rows"], 2)
        self.assertIsNotNone(stats["start"])
        self.assertIsNotNone(stats["end"])

    def test_split_dates_can_be_reproduced_from_environment(self):
        with patch.dict("os.environ", {"FOG_SPLIT_TRAIN_END": "2018-12-31"}):
            config = load_training_config()
        self.assertEqual(config.train_end.isoformat(), "2018-12-31")


if __name__ == "__main__":
    unittest.main()
