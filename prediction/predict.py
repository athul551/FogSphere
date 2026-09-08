"""Load saved fog models and produce horizon predictions."""

from pathlib import Path

import joblib
import pandas as pd

try:
    from prediction.risk import risk_level
except ModuleNotFoundError:
    from risk import risk_level


def load_model(path: str | Path = "model/fog_forecast.joblib") -> dict:
    return joblib.load(path)


def predict_fog(weather_data: pd.DataFrame, location: str, horizon: int, model_bundle: dict) -> dict:
    """Predict from one already-engineered row, including station-history lags."""

    if horizon not in model_bundle["models"]:
        raise ValueError(f"Unsupported horizon {horizon}; choose from {model_bundle['horizons']}")
    features = model_bundle["features"]
    missing = [column for column in features if column not in weather_data]
    if missing:
        raise ValueError(f"Missing model features: {', '.join(missing)}")
    probability = float(model_bundle["models"][horizon].predict_proba(weather_data[features])[:, 1][0])
    threshold = float(model_bundle["thresholds"][horizon])
    return {"location": location, "horizon_hours": horizon, "fog_probability": probability,
            "risk": risk_level(probability), "predicted_fog": probability >= threshold,
            "threshold": threshold,
            "interpretation": "Model-estimated fog probability from historical-condition features"}
