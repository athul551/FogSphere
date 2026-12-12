"""Print the untouched chronological test metrics saved with a model bundle."""

from __future__ import annotations

import argparse
import json

import joblib

from prediction.model_compat import validate_model_compatibility


def evaluate_model(model_path: str = "model/fog_forecast.joblib") -> dict:
    bundle = joblib.load(model_path)
    validate_model_compatibility(bundle)
    report = {
        "model_version": bundle["model_version"],
        "dataset_path": bundle["dataset_path"],
        "split": bundle["split"],
        "cleaning_report": bundle["cleaning_report"],
        "visibility_used_as_feature": bundle["visibility_used_as_feature"],
        "horizons": bundle["metrics"],
    }
    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model/fog_forecast.joblib")
    evaluate_model(parser.parse_args().model)
