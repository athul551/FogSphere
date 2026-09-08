"""Load and clean GHCNh observations without leaking label information."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DATASET = Path("data/processed/weather_dataset.csv")
WEATHER_CODE_COLUMNS = [
    "pres_wx_MW1",
    "pres_wx_MW2",
    "pres_wx_MW3",
    "pres_wx_AU1",
    "pres_wx_AU2",
    "pres_wx_AU3",
]
NUMERIC_COLUMNS = [
    "LATITUDE",
    "LONGITUDE",
    "ELEVATION",
    "temperature",
    "dew_point_temperature",
    "station_level_pressure",
    "wind_direction",
    "wind_speed",
    "relative_humidity",
    "visibility",
]


@dataclass(frozen=True)
class CleaningReport:
    """Counts produced while preparing an observation table."""

    original_rows: int
    removed_rows: int
    duplicate_rows: int
    invalid_timestamp_rows: int
    invalid_coordinate_rows: int
    final_rows: int
    missing_values: dict[str, int]


def _derive_fog_label(data: pd.DataFrame) -> pd.Series:
    columns = [column for column in WEATHER_CODE_COLUMNS if column in data]
    if not columns:
        raise ValueError("Cannot derive fog: no present-weather columns are available")
    codes = data[columns].fillna("").astype(str).agg(" ".join, axis=1).str.upper()
    return codes.str.contains(r"(?:^|[\s;])FG(?::|\s|$)", regex=True, na=False).astype(int)


def load_observations(path: str | Path = DEFAULT_DATASET) -> tuple[pd.DataFrame, CleaningReport]:
    """Read observations, derive fog labels, and remove only invalid identity rows.

    Weather measurements remain missing here. Imputation belongs in the fitted model
    pipeline so validation and test statistics cannot influence training.
    """

    data = pd.read_csv(path)
    original_rows = len(data)
    if "DATE" not in data or "STATION" not in data:
        raise ValueError("Dataset must contain STATION and DATE columns")

    data["DATE"] = pd.to_datetime(data["DATE"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    if "fog" not in data:
        data["fog"] = _derive_fog_label(data)
    data["fog"] = pd.to_numeric(data["fog"], errors="coerce")

    invalid_timestamp = data["DATE"].isna()
    invalid_coordinates = (
        data["LATITUDE"].isna()
        | data["LONGITUDE"].isna()
        | ~data["LATITUDE"].between(-90, 90)
        | ~data["LONGITUDE"].between(-180, 180)
    ) if {"LATITUDE", "LONGITUDE"}.issubset(data.columns) else pd.Series(False, index=data.index)
    duplicate_mask = data.duplicated(["STATION", "DATE"], keep="first")
    invalid_identity = invalid_timestamp | invalid_coordinates | data["fog"].isna()
    data = data.loc[~(invalid_identity | duplicate_mask)].copy()
    data["fog"] = data["fog"].astype(int)
    data = data.sort_values(["STATION", "DATE"]).reset_index(drop=True)
    data["dew_point_depression"] = data["temperature"] - data["dew_point_temperature"]

    report = CleaningReport(
        original_rows=original_rows,
        removed_rows=original_rows - len(data),
        duplicate_rows=int(duplicate_mask.sum()),
        invalid_timestamp_rows=int(invalid_timestamp.sum()),
        invalid_coordinate_rows=int(invalid_coordinates.sum()),
        final_rows=len(data),
        missing_values=data.isna().sum().astype(int).to_dict(),
    )
    return data, report


def add_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features using only each observation's timestamp."""

    result = data.copy()
    result["year"] = result["DATE"].dt.year
    result["month"] = result["DATE"].dt.month
    result["day"] = result["DATE"].dt.day
    result["hour"] = result["DATE"].dt.hour
    result["day_of_year"] = result["DATE"].dt.dayofyear
    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)
    result["hour_sin"] = np.sin(2 * np.pi * result["hour"] / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["hour"] / 24)
    result["temp_dew_difference"] = result["temperature"] - result["dew_point_temperature"]
    result["humidity_temp"] = result["relative_humidity"] * result["temperature"]
    return result
