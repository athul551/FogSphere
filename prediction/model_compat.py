"""Runtime compatibility checks for serialized scikit-learn model bundles."""

from __future__ import annotations

from collections.abc import Mapping

import sklearn


class ModelCompatibilityError(RuntimeError):
    """Raised when a model bundle was serialized with another sklearn version."""


def validate_model_compatibility(bundle: Mapping) -> None:
    """Fail clearly instead of loading a model under an unknown sklearn version."""

    expected = bundle.get("sklearn_version")
    if not expected:
        raise ModelCompatibilityError(
            "The model bundle has no scikit-learn compatibility metadata. "
            "Retrain it with the pinned project dependencies."
        )
    actual = sklearn.__version__
    if actual != expected:
        raise ModelCompatibilityError(
            f"Model requires scikit-learn=={expected}, but runtime has scikit-learn=={actual}. "
            "Install the pinned project dependencies or retrain the model."
        )
