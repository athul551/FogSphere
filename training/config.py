"""Reproducible training configuration.

Every training run must be driven by an explicit, versioned configuration so
that results can be reproduced and compared across runs. All values can be
overridden through the ``FOG_`` environment variables (for example
``FOG_TRAIN_STATIONS``, ``FOG_HORIZONS``, ``FOG_SPLIT_TRAIN_END``) or the CLI
arguments of :mod:`training.train`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


# GHCNh station identifiers used by the checked-in sample dataset.
DEFAULT_STATIONS: tuple[str, ...] = (
    "INM00043339",  # Kodaikanal
    "INM00043341",  # Valparai
    "INM00043335",  # Palakkad
    "INM00043352",  # Alappuzha
)

DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 6)

# Chronological splits, inclusive on both ends. Observations outside the
# windows are never used for training, threshold selection, or evaluation.
DEFAULT_TRAIN_START = date(1950, 1, 1)
DEFAULT_TRAIN_END = date(2020, 12, 31)
DEFAULT_VALIDATION_START = date(2021, 1, 1)
DEFAULT_VALIDATION_END = date(2023, 12, 31)
DEFAULT_TEST_START = date(2024, 1, 1)
DEFAULT_TEST_END = date(2026, 8, 31)

DEFAULT_MODEL_VERSION = "fog-rf-v3"
DEFAULT_DATASET_VERSION = "ghcnh-fog-v1"


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable, reproducible training configuration."""

    stations: tuple[str, ...] = DEFAULT_STATIONS
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    train_start: date = DEFAULT_TRAIN_START
    train_end: date = DEFAULT_TRAIN_END
    validation_start: date = DEFAULT_VALIDATION_START
    validation_end: date = DEFAULT_VALIDATION_END
    test_start: date = DEFAULT_TEST_START
    test_end: date = DEFAULT_TEST_END

    model_version: str = DEFAULT_MODEL_VERSION
    dataset_version: str = DEFAULT_DATASET_VERSION
    random_state: int = 42
    require_calibration: bool = True

    # Decision thresholds are swept on the validation split only.
    thresholds: tuple[float, ...] = tuple(round(value / 100, 2) for value in range(1, 100))

    # Bootstrap confidence-interval settings used for the reported metrics.
    ci_method: str = "bootstrap"
    ci_samples: int = 200
    ci_confidence_level: float = 0.95

    # Optional complete-station holdout used for geographic validation.
    heldout_stations: tuple[str, ...] = ()

    # Optional environment overrides (FOG_*). ``None`` means "use the default".
    station_env: str | None = "FOG_TRAIN_STATIONS"
    horizons_env: str | None = "FOG_HORIZONS"

    def station_ids(self) -> tuple[str, ...]:
        if self.station_env is None:
            return self.stations
        import os

        raw = os.getenv(self.station_env, "")
        if not raw.strip():
            return self.stations
        return tuple(
            station.strip().upper()
            for station in raw.split(",")
            if station.strip()
        )

    def horizon_values(self) -> tuple[int, ...]:
        if self.horizons_env is None:
            return self.horizons
        import os

        raw = os.getenv(self.horizons_env, "")
        if not raw.strip():
            return self.horizons
        horizons: list[int] = []
        for token in raw.split(","):
            try:
                horizon = int(token.strip())
            except (TypeError, ValueError):
                continue
            if horizon > 0 and horizon not in horizons:
                horizons.append(horizon)
        return tuple(horizons) if horizons else self.horizons


def load_training_config() -> TrainingConfig:
    """Load station, horizon, and explicit chronological-boundary overrides."""

    import os

    def date_setting(name: str, default: date) -> date:
        value = os.getenv(name)
        if not value:
            return default
        try:
            return date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}") from error

    heldout_stations = tuple(
        token.strip().upper()
        for token in os.getenv("FOG_HELDOUT_STATIONS", "").split(",")
        if token.strip()
    )

    return TrainingConfig(
        heldout_stations=heldout_stations,
        train_start=date_setting("FOG_SPLIT_TRAIN_START", DEFAULT_TRAIN_START),
        train_end=date_setting("FOG_SPLIT_TRAIN_END", DEFAULT_TRAIN_END),
        validation_start=date_setting("FOG_SPLIT_VALIDATION_START", DEFAULT_VALIDATION_START),
        validation_end=date_setting("FOG_SPLIT_VALIDATION_END", DEFAULT_VALIDATION_END),
        test_start=date_setting("FOG_SPLIT_TEST_START", DEFAULT_TEST_START),
        test_end=date_setting("FOG_SPLIT_TEST_END", DEFAULT_TEST_END),
    )


def split_bounds(config: TrainingConfig) -> dict[str, tuple[date, date]]:
    """Return the inclusive (start, end) date window for each split."""

    return {
        "train": (config.train_start, config.train_end),
        "validation": (config.validation_start, config.validation_end),
        "test": (config.test_start, config.test_end),
    }
