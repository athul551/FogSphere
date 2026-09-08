"""Train leakage-safe multi-horizon fog models."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

try:
    from training.feature_engineering import HORIZONS, build_forecast_dataset, predictor_columns
    from training.preprocess import DEFAULT_DATASET, load_observations
except ModuleNotFoundError:
    from feature_engineering import HORIZONS, build_forecast_dataset, predictor_columns
    from preprocess import DEFAULT_DATASET, load_observations


DEFAULT_MODEL_PATH = Path("model/fog_forecast.joblib")
THRESHOLDS = tuple(round(value, 2) for value in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])


def _chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = data.sort_values("DATE").reset_index(drop=True)
    train_end = int(len(ordered) * 0.70)
    validation_end = int(len(ordered) * 0.85)
    return ordered.iloc[:train_end], ordered.iloc[train_end:validation_end], ordered.iloc[validation_end:]


def _score_threshold(y_true: pd.Series, probabilities: pd.Series) -> dict:
    scores = []
    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)
        scores.append({
            "threshold": threshold,
            "precision": precision_score(y_true, predictions, zero_division=0),
            "recall": recall_score(y_true, predictions, zero_division=0),
            "f1": f1_score(y_true, predictions, zero_division=0),
        })
    return max(scores, key=lambda row: (row["f1"], row["recall"]))


def _metrics(y_true: pd.Series, probabilities: pd.Series, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    result = {
        "threshold": threshold,
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_true, probabilities),
    }
    result["roc_auc"] = roc_auc_score(y_true, probabilities) if y_true.nunique() > 1 else None
    return result


def train_model(dataset_path: str | Path = DEFAULT_DATASET, model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    observations, cleaning_report = load_observations(dataset_path)
    forecast_data = build_forecast_dataset(observations)
    features = predictor_columns()
    train_rows, validation_rows, test_rows = _chronological_split(forecast_data)
    models, thresholds, metrics = {}, {}, {}

    for horizon in HORIZONS:
        target = f"fog_{horizon}h"
        train_rows_h = train_rows.dropna(subset=[target])
        validation_rows_h = validation_rows.dropna(subset=[target])
        test_rows_h = test_rows.dropna(subset=[target])
        if train_rows_h[target].nunique() < 2:
            raise ValueError(f"Training target {target} does not contain both classes")
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(n_estimators=250, max_depth=16, min_samples_leaf=2,
                                               class_weight="balanced", random_state=42, n_jobs=-1)),
        ])
        pipeline.fit(train_rows_h[features], train_rows_h[target].astype(int))
        validation_probabilities = pipeline.predict_proba(validation_rows_h[features])[:, 1]
        threshold_result = _score_threshold(validation_rows_h[target].astype(int), validation_probabilities)
        test_probabilities = pipeline.predict_proba(test_rows_h[features])[:, 1]
        models[horizon] = pipeline
        thresholds[horizon] = threshold_result["threshold"]
        metrics[horizon] = {
            "validation": threshold_result,
            "test": _metrics(test_rows_h[target].astype(int), test_probabilities, thresholds[horizon]),
            "test_rows": len(test_rows_h),
            "test_fog_rows": int(test_rows_h[target].sum()),
        }
        print(f"{horizon}h: threshold={thresholds[horizon]:.2f} precision={metrics[horizon]['test']['precision']:.3f} "
              f"recall={metrics[horizon]['test']['recall']:.3f} f1={metrics[horizon]['test']['f1']:.3f} "
              f"pr_auc={metrics[horizon]['test']['pr_auc']:.3f}")

    bundle = {
        "models": models, "features": features, "thresholds": thresholds, "horizons": list(HORIZONS),
        "metrics": metrics, "split": {"train": len(train_rows), "validation": len(validation_rows), "test": len(test_rows)},
        "cleaning_report": cleaning_report.__dict__, "dataset_path": str(dataset_path),
        "trained_at": datetime.now(timezone.utc).isoformat(), "model_version": "forecast-rf-v1",
        "visibility_used_as_feature": False,
        "lag_semantics": "previous observations within station; source data is irregular",
    }
    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    print(f"Saved model bundle: {output_path}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATASET))
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()
    train_model(args.data, args.output)


if __name__ == "__main__":
    main()
