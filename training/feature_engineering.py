"""Station-aware lag, trend, and future-target construction."""

from __future__ import annotations

import pandas as pd

try:
    from training.preprocess import add_time_features
except ModuleNotFoundError:
    from preprocess import add_time_features


LAG_COLUMNS = {
    "temperature": [1, 3, 6, 12, 24],
    "relative_humidity": [1, 3, 6, 12, 24],
    "dew_point_depression": [1, 3, 6, 12],
    "wind_speed": [1, 3, 6],
    "station_level_pressure": [1, 3, 6],
}
TREND_COLUMNS = {
    "temperature": [1, 3, 6],
    "relative_humidity": [1, 3, 6],
    "station_level_pressure": [1, 3, 6],
    "dew_point_depression": [1, 3],
}
HORIZONS = (1, 3, 6)


def build_forecast_dataset(
    data: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Build station-isolated features and next-observation forecast targets.

    The source contains gaps and is not hourly for every station. Therefore lag N
    means N previous observations for that station, while the target is the Nth
    subsequent observation. This avoids inventing weather between measurements and
    is exposed in the training metadata.
    """

    result = add_time_features(data).sort_values(["STATION", "DATE"]).copy()
    if "dew_point_depression" not in result:
        result["dew_point_depression"] = (
            result["temperature"] - result["dew_point_temperature"]
        )
    grouped = result.groupby("STATION", sort=False)
    for column, lags in LAG_COLUMNS.items():
        for lag in lags:
            result[f"{column}_lag_{lag}h"] = grouped[column].shift(lag)
    for column, lags in TREND_COLUMNS.items():
        for lag in lags:
            result[f"{column}_change_{lag}h"] = result[column] - result[f"{column}_lag_{lag}h"]
    for horizon in horizons:
        result[f"fog_{horizon}h"] = grouped["fog"].shift(-horizon)
        result[f"fog_{horizon}h_target_date"] = grouped["DATE"].shift(-horizon)
    return result.reset_index(drop=True)


def predictor_columns() -> list[str]:
    """Return the stable predictor list; visibility and all target columns are excluded."""

    columns = [
        "LATITUDE", "LONGITUDE", "ELEVATION", "temperature",
        "dew_point_temperature", "dew_point_depression", "relative_humidity",
        "wind_speed", "wind_direction", "station_level_pressure", "month",
        "hour", "year", "day", "day_of_year", "month_sin", "month_cos",
        "hour_sin", "hour_cos", "temp_dew_difference", "humidity_temp",
    ]
    for source, lags in LAG_COLUMNS.items():
        columns.extend(f"{source}_lag_{lag}h" for lag in lags)
    for source, lags in TREND_COLUMNS.items():
        columns.extend(f"{source}_change_{lag}h" for lag in lags)
    return columns
