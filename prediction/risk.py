"""Configurable interpretation of model-estimated fog probability."""

RISK_BANDS = ((0.20, "LOW"), (0.40, "MODERATE"), (0.60, "HIGH"), (0.80, "VERY HIGH"), (1.01, "EXTREME"))


def risk_level(probability: float) -> str:
    value = max(0.0, min(1.0, float(probability)))
    for upper_bound, label in RISK_BANDS:
        if value < upper_bound:
            return label
    return "EXTREME"