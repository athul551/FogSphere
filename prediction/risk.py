"""Centralized risk classification, advisories, and freshness helpers.

Used by the prediction package, the FastAPI service, and both dashboards so
risk terminology stays consistent everywhere. All bands are configurable via
``RISK_CONFIG``; thresholds are expressed as probability bounds.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

# (lower bound, upper bound, label, color hex) — ordered from lowest to highest.
RISK_BANDS: tuple[tuple[float, float, str, str], ...] = (
    (0.00, 0.10, "VERY LOW", "#22c55e"),
    (0.10, 0.30, "LOW", "#84cc16"),
    (0.30, 0.50, "MODERATE", "#eab308"),
    (0.50, 0.70, "HIGH", "#f97316"),
    (0.70, 1.01, "CRITICAL", "#ef4444"),
)

RISK_ADVISORIES: dict[str, str] = {
    "VERY LOW": "Normal visibility conditions based on available data.",
    "LOW": "Low fog risk. Normal caution advised.",
    "MODERATE": "Moderate fog risk. Visibility may deteriorate.",
    "HIGH": "High fog risk. Exercise caution in potentially fog-affected areas.",
    "CRITICAL": "Critical fog risk. Severe visibility reduction may occur.",
}

RISK_DISCLAIMER = (
    "This is an AI-based risk estimate and should not replace official weather "
    "or road-safety warnings."
)

# Data freshness thresholds (minutes) for the Live/Delayed/Unavailable indicator.
FRESHNESS_LIVE_MINUTES = 30
FRESHNESS_DELAYED_MINUTES = 180


def risk_level(probability: float) -> str:
    """Map a fog probability in [0, 1] to the centralized risk band label."""

    value = max(0.0, min(1.0, float(probability)))
    for lower, upper, label, _color in RISK_BANDS:
        if lower <= value < upper:
            return label
    return RISK_BANDS[-1][2]


def risk_color(level: str) -> str:
    for _lower, _upper, label, color in RISK_BANDS:
        if label == level:
            return color
    return RISK_BANDS[0][3]


def risk_advisory(level: str) -> str:
    return RISK_ADVISORIES.get(level, RISK_ADVISORIES[RISK_BANDS[0][2]])


def visibility_risk_level(fog_probability: float) -> str:
    """Visibility risk band derived from fog risk (no separate model exists)."""

    return risk_level(fog_probability)


def parse_timestamp(value: Any) -> datetime | None:
    """Parse ISO timestamps (possibly with ``Z`` suffix) into aware datetimes."""

    if value is None:
        return None
    if isinstance(value, datetime):
        stamp = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            stamp = datetime.fromisoformat(text)
        except ValueError:
            return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp


def data_freshness(observed_at: datetime | None, now: datetime | None = None) -> dict:
    """Classify an observation timestamp as live/delayed/unavailable."""

    reference = now or datetime.now(timezone.utc)
    if observed_at is None:
        return {"status": "unavailable", "age_minutes": None, "label": "Unavailable"}
    age = reference - observed_at
    age_minutes = max(0.0, age.total_seconds() / 60.0)
    if age_minutes <= FRESHNESS_LIVE_MINUTES:
        status, label = "live", "Live"
    elif age_minutes <= FRESHNESS_DELAYED_MINUTES:
        status, label = "delayed", "Delayed"
    else:
        status, label = "unavailable", "Unavailable"
    return {"status": status, "age_minutes": round(age_minutes, 1), "label": label}


def age_text(age_minutes: float | None) -> str:
    if age_minutes is None:
        return "unknown age"
    if age_minutes < 1:
        return "just now"
    if age_minutes < 90:
        return f"{int(round(age_minutes))} min ago"
    hours = age_minutes / 60.0
    if hours < 36:
        return f"{hours:.0f} h ago"
    return f"{hours / 24.0:.0f} days ago"
