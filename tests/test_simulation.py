from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from api.fog import FogService, StationHistory
from prediction.features import conditions_from_provider


def test_simulation_uses_nearest_station_with_training_history():
    stations = [
        {"station_id": "NO-HISTORY", "name": "Nearest", "latitude": 10.0, "longitude": 76.0, "distance_km": 1.0},
        {"station_id": "HAS-HISTORY", "name": "Supported", "latitude": 10.1, "longitude": 76.1, "distance_km": 5.0},
    ]
    history = StationHistory("HAS-HISTORY", "Supported", pd.DataFrame([{"DATE": "2025-01-01"}]))
    service = FogService(
        SimpleNamespace(default_radius_km=100, max_stations=8),
        Mock(),
        Mock(),
    )
    service._bundle = {}
    service.stations.nearby.return_value = stations
    service.weather.latest_available.return_value = (
        conditions_from_provider(
            {"temperature": 20, "observed_at": "2026-01-01T00:00:00+00:00"},
            "test",
        ),
        "",
    )
    service.station_history = lambda station_id: history if station_id == "HAS-HISTORY" else None

    with (
        patch(
            "api.fog.build_live_prediction_row",
            return_value=(pd.DataFrame([{}]), datetime.now(timezone.utc)),
        ),
        patch("api.fog.apply_overrides", return_value=pd.DataFrame([{}])),
        patch(
            "api.fog.predict_fog",
            side_effect=[
                {"status": "ok", "fog_probability": 0.2, "risk": "LOW"},
                {"status": "ok", "fog_probability": 0.3, "risk": "MODERATE"},
            ],
        ),
    ):
        result = service.simulate(10.0, 76.0, {"temperature": 22})

    assert result["station"]["station_id"] == "HAS-HISTORY"
    assert result["original"]["fog_probability"] == 0.2
    assert result["simulated"]["fog_probability"] == 0.3


def test_feature_importance_averages_calibrated_estimators():
    calibrated_model = SimpleNamespace(
        calibrated_classifiers_=[
            SimpleNamespace(estimator=SimpleNamespace(feature_importances_=[0.2])),
            SimpleNamespace(estimator=SimpleNamespace(feature_importances_=[0.6])),
        ]
    )
    service = FogService(None, None, None)
    service._bundle = {
        "models": {1: SimpleNamespace(named_steps={"model": calibrated_model})},
        "horizons": [1],
        "features": ["temperature"],
    }

    result = service.feature_importance()

    assert result["top_features"]["temperature"] == 0.4
