"""Metric computation, threshold selection, and confidence intervals."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_THRESHOLDS: tuple[float, ...] = (
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60,
)


def predict_labels(probabilities: Sequence[float], threshold: float) -> list[int]:
    """Binary labels for a threshold; probabilities >= threshold predict fog."""

    values = [float(value) for value in probabilities]
    return [1 if value >= threshold else 0 for value in values]


def threshold_sweep(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate precision/recall/F1 for each threshold."""

    candidates = sorted({
        float(value) for value in (thresholds if thresholds is not None else DEFAULT_THRESHOLDS)
    })
    results: list[dict[str, Any]] = []
    for threshold in candidates:
        labels = predict_labels(probabilities, threshold)
        results.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(list(y_true), labels, zero_division=0) or 0.0),
                "recall": float(recall_score(list(y_true), labels, zero_division=0) or 0.0),
                "f1": float(f1_score(list(y_true), labels, zero_division=0) or 0.0),
            }
        )
    return results


def choose_threshold(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Pick the threshold with the best validation F1 (ties broken by recall)."""

    configured = list(thresholds if thresholds is not None else DEFAULT_THRESHOLDS)
    base_sweep = threshold_sweep(y_true, probabilities, configured)
    base_best = max(base_sweep, key=lambda row: (row["f1"], row["recall"], -row["threshold"]))
    if base_best["f1"] >= 1.0:
        return {**base_best, "sweep": base_sweep}
    scores = np.asarray(list(probabilities), dtype=float)
    # Include score quantiles so calibration's often narrow probability range
    # doesn't get skipped by a coarse, fixed 0.01 probability grid.
    quantiles = np.quantile(scores, np.linspace(0.0, 1.0, 201)).tolist() if len(scores) else []
    sweep = base_sweep + threshold_sweep(y_true, probabilities, quantiles)
    best = max(sweep, key=lambda row: (row["f1"], row["recall"], -row["threshold"]))
    return {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "sweep": sweep,
    }


def evaluate_metrics(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """Full metric set for one (horizon, split) combination."""

    y_true_list = [int(value) for value in y_true]
    labels = predict_labels(probabilities, threshold)
    probabilities_array = np.asarray(list(probabilities), dtype=float)
    result: dict[str, Any] = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true_list, labels, zero_division=0) or 0.0),
        "recall": float(recall_score(y_true_list, labels, zero_division=0) or 0.0),
        "f1": float(f1_score(y_true_list, labels, zero_division=0) or 0.0),
        "pr_auc": float(average_precision_score(y_true_list, probabilities_array)),
        "brier_score": float(brier_score_loss(y_true_list, probabilities_array)),
        "accuracy": float(accuracy_score(y_true_list, labels)),
        "support": int(sum(y_true_list)),
        "predicted_fog": int(sum(labels)),
    }
    result["roc_auc"] = float(roc_auc_score(y_true_list, probabilities_array)) if len(set(y_true_list)) > 1 else None
    matrix = confusion_matrix(y_true_list, labels)
    result["confusion_matrix"] = {
        "true_negative": int(matrix[0][0]),
        "false_positive": int(matrix[0][1]),
        "false_negative": int(matrix[1][0]),
        "true_positive": int(matrix[1][1]),
    }
    return result


def _percentile_interval(samples: list[float], confidence_level: float) -> dict[str, float | None]:
    """Percentile bootstrap interval for a metric computed on bootstrap samples."""

    if not samples:
        return {"value": 0.0, "lower": None, "upper": None}
    ordered = sorted(samples)
    alpha = (1.0 - confidence_level) / 2.0
    lower = float(ordered[int(alpha * (len(ordered) - 1))]) if ordered else 0.0
    upper_index = min(len(ordered) - 1, int((1.0 - alpha) * (len(ordered) - 1)))
    upper = float(ordered[upper_index]) if ordered else 0.0
    return {"value": float(sum(ordered) / len(ordered)), "lower": lower, "upper": upper}


def confidence_intervals(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    threshold: float,
    n_bootstrap: int = 200,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap confidence intervals for precision, recall, and F1 at a threshold."""

    y_true_list = [int(value) for value in y_true]
    probabilities_list = [float(value) for value in probabilities]
    rng = np.random.default_rng(20240607)
    f1_samples: list[float] = []
    precision_samples: list[float] = []
    recall_samples: list[float] = []
    pr_auc_samples: list[float] = []
    roc_auc_samples: list[float] = []
    n = len(y_true_list)
    y_true_array = np.asarray(y_true_list, dtype=int)
    probabilities_array = np.asarray(probabilities_list, dtype=float)
    for _ in range(max(1, n_bootstrap)):
        index = rng.integers(0, n, size=n)
        if len(set(y_true_array[index].tolist())) < 2:
            continue
        sample_labels = (probabilities_array[index] >= threshold).astype(int)
        f1_samples.append(float(f1_score(y_true_array[index], sample_labels, zero_division=0) or 0.0))
        precision_samples.append(float(precision_score(y_true_array[index], sample_labels, zero_division=0) or 0.0))
        recall_samples.append(float(recall_score(y_true_array[index], sample_labels, zero_division=0) or 0.0))
        sample_probabilities = probabilities_array[index]
        pr_auc_samples.append(float(average_precision_score(y_true_array[index], sample_probabilities)))
        roc_auc_samples.append(float(roc_auc_score(y_true_array[index], sample_probabilities)))

    intervals = {
        "precision": _percentile_interval(precision_samples, confidence_level),
        "recall": _percentile_interval(recall_samples, confidence_level),
        "f1": _percentile_interval(f1_samples, confidence_level),
    }
    return {
        "threshold": float(threshold),
        "precision": intervals["precision"],
        "recall": intervals["recall"],
        "f1": intervals["f1"],
        "pr_auc": _percentile_interval(pr_auc_samples, confidence_level),
        "roc_auc": _percentile_interval(roc_auc_samples, confidence_level),
        "method": "bootstrap",
        "samples": int(n_bootstrap),
    }
