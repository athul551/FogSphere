"""Load, validate, and clean GHCNh observations without leaking label information."""

from __future__ import annotations

from dataclasses import dataclass, field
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

# Physically plausible bounds (with generous slack) used to flag impossible
# weather readings. Values outside these ranges are reported, never silently
# imputed into the training set.
IMPOSSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "ELEVATION": (-500.0, 9000.0),
    "temperature": (-90.0, 60.0),
    "dew_point_temperature": (-90.0, 60.0),
    "relative_humidity": (0.0, 100.0),
    "wind_speed": (0.0, 200.0),
    "wind_direction": (0.0, 360.0),
    "station_level_pressure": (100.0, 1100.0),
}

# Largest acceptable gap (hours) between consecutive observations of one station.
MAX_ACCEPTABLE_GAP_HOURS = 48

# Unit assumptions for GHCNh bulk files. Visibility units are encoded in the
# source and are not established here; wind speed/pressure conventions follow the
# GHCNh bulk-file documentation. These are recorded, not silently assumed.
UNIT_ASSUMPTIONS: dict[str, str] = {
    "temperature": "celsius",
    "dew_point_temperature": "celsius",
    "relative_humidity": "percent",
    "wind_speed": "m/s",
    "station_level_pressure": "hPa",
    "visibility": "encoded_unknown",
}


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
    impossible_reading_rows: int = 0
    station_gap_reports: list = field(default_factory=list)
    unit_assumptions: dict[str, str] = field(default_factory=dict)
    duplicate_timestamp_rows: int = 0


def _derive_fog_label(data: pd.DataFrame) -> pd.Series:
    columns = [column for column in WEATHER_CODE_COLUMNS if column in data]
    if not columns:
        raise ValueError("Cannot derive fog: no present-weather columns are available")
    codes = data[columns].fillna("").astype(str).agg(" ".join, axis=1).str.upper()
    return codes.str.contains(r"(?:^|[\s;])FG(?::|\s|$)", regex=True, na=False).astype(int)


def validate_weather_frame(data: pd.DataFrame) -> dict:
    """Run all data-quality checks and return a diagnostic report dictionary."""

    report: dict = {
        "original_rows": int(len(data)),
        "final_rows": int(len(data)),
        "missing_values": {},
        "impossible_readings": [],
        "duplicate_timestamps": [],
        "station_gaps": [],
        "units": dict(UNIT_ASSUMPTIONS),
    }

    frame = data.copy()

    missing: dict[str, int] = {}
    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            missing[column] = int(frame[column].isna().sum())
    report["missing_values"] = missing

    impossible_rows: list[dict] = []
    impossible_mask = pd.Series(False, index=frame.index)
    for column, (lower, upper) in IMPOSSIBLE_RANGES.items():
        if column not in frame.columns:
            continue
        invalid = frame[column].notna() & (
            (frame[column] < lower) | (frame[column] > upper)
        )
        impossible_mask |= invalid
        count = int(invalid.sum())
        if count:
            impossible_rows.extend(
                [
                    {
                        "station": str(row.get("STATION", "")),
                        "date": str(row.get("DATE", "")),
                        "column": column,
                        "value": None if pd.isna(row.get(column)) else float(row.get(column)),
                        "bounds": [lower, upper],
                    }
                    for _, row in frame.loc[invalid].head(20).iterrows()
                ]
            )
    dew_point_impossible = False
    if "dew_point_temperature" in frame.columns and "temperature" in frame.columns:
        dew_point_impossible = bool(
            (frame["dew_point_temperature"].notna()
             & frame["temperature"].notna()
             & (frame["dew_point_temperature"] > frame["temperature"])).any()
        )
        dew_point_mask = (
            frame["dew_point_temperature"].notna()
            & frame["temperature"].notna()
            & (frame["dew_point_temperature"] > frame["temperature"])
        )
        impossible_mask |= dew_point_mask
    if dew_point_impossible:
        impossible_rows.append(
            {
                "station": str(frame["STATION"].iloc[0]) if "STATION" in frame.columns else "",
                "date": str(frame["DATE"].iloc[0]) if "DATE" in frame.columns else "",
                "column": "dew_point_temperature",
                "value": None,
                "bounds": ["dew point must not exceed temperature"],
            }
        )
    report["impossible_readings"] = impossible_rows
    report["impossible_reading_rows"] = int(impossible_mask.sum())

    duplicates: list[dict] = []
    if {"STATION", "DATE"}.issubset(frame.columns):
        duplicated = frame[frame.duplicated(["STATION", "DATE"], keep=False)]
        for _, row in duplicated.head(20).iterrows():
            duplicates.append(
                {
                    "station": str(row.get("STATION", "")),
                    "date": str(row.get("DATE", "")),
                }
            )
    report["duplicate_timestamps"] = duplicates

    gaps: list[dict] = []
    if "STATION" in frame.columns and "DATE" in frame.columns:
        gap_hours: dict[str, float] = {}
        for station_id, group in frame.groupby("STATION", sort=False):
            stamps = pd.to_datetime(group["DATE"], errors="coerce").dropna().sort_values()
            if len(stamps) < 2:
                continue
            values = stamps.to_numpy(dtype="datetime64[ns]").astype("int64")
            deltas = np.diff(values) / 3.6e12  # nanoseconds -> hours
            worst = float(np.max(deltas)) if len(deltas) else 0.0
            gap_hours[str(station_id)] = worst
            if worst > MAX_ACCEPTABLE_GAP_HOURS:
                gaps.append(
                    {
                        "station": str(station_id),
                        "max_gap_hours": round(worst, 2),
                        "observations": int(len(stamps)),
                        "first": str(stamps.min()),
                        "last": str(stamps.max()),
                    }
                )
    report["station_gaps"] = gaps

    return report


def load_observations(path: str | Path = DEFAULT_DATASET) -> tuple[pd.DataFrame, CleaningReport]:
    """Read observations, validate them, derive fog labels, and drop invalid rows.

    Weather measurements remain missing here. Imputation belongs in the fitted
    model pipeline so validation and test statistics cannot influence training.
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

    validation = validate_weather_frame(data)
    for column, (lower, upper) in IMPOSSIBLE_RANGES.items():
        if column in data:
            invalid = data[column].notna() & ~data[column].between(lower, upper)
            data.loc[invalid, column] = np.nan
    if {"temperature", "dew_point_temperature"}.issubset(data.columns):
        invalid_dew_point = (
            data["temperature"].notna()
            & data["dew_point_temperature"].notna()
            & (data["dew_point_temperature"] > data["temperature"])
        )
        data.loc[invalid_dew_point, "dew_point_temperature"] = np.nan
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

    missing_values = data.isna().sum().astype(int).to_dict()
    report = CleaningReport(
        original_rows=original_rows,
        removed_rows=original_rows - len(data),
        duplicate_rows=int(duplicate_mask.sum()),
        invalid_timestamp_rows=int(invalid_timestamp.sum()),
        invalid_coordinate_rows=int(invalid_coordinates.sum()),
        final_rows=len(data),
        missing_values=missing_values,
        impossible_reading_rows=int(validation.get("impossible_reading_rows", 0)),
        station_gap_reports=list(validation.get("station_gaps", [])),
        unit_assumptions=dict(validation.get("units") or UNIT_ASSUMPTIONS),
        duplicate_timestamp_rows=int(duplicate_mask.sum()),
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
