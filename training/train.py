"""Train leakage-safe multi-horizon fog models.

The pipeline is deliberately reproducible:

1. Load and validate observations, derive fog labels from GHCNh present-weather codes.
2. Build station-isolated lag/trend features and future-observation targets.
3. Split chronologically by configured dates (no random shuffling, no leakage).
4. Compare candidate models (calibrated Random Forest, Random Forest, logistic
   regression), pick the best on the validation split, sweep the decision threshold
   on the validation split, and report test-split metrics with confidence intervals.
5. Save the model, feature list, thresholds, metrics, and dataset version together.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from training.config import TrainingConfig, load_training_config, split_bounds
    from training.feature_engineering import build_forecast_dataset, predictor_columns
    from training.metrics import choose_threshold, confidence_intervals, evaluate_metrics
    from training.preprocess import DEFAULT_DATASET, load_observations
except ModuleNotFoundError:
    from config import TrainingConfig, load_training_config, split_bounds
    from feature_engineering import build_forecast_dataset, predictor_columns
    from metrics import choose_threshold, confidence_intervals, evaluate_metrics
    from preprocess import DEFAULT_DATASET, load_observations


DEFAULT_MODEL_PATH = Path("model/fog_forecast.joblib")


def _date_bound(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def split_frame(frame: pd.DataFrame, config: TrainingConfig) -> dict[str, pd.DataFrame]:
    """Split on the configured inclusive date windows; gaps are intentionally unused."""

    bounds = split_bounds(config)
    ordered = [bounds[key] for key in ("train", "validation", "test")]
    if any(start > end for start, end in ordered):
        raise ValueError("Each training split start date must be on or before its end date")
    if not (ordered[0][1] < ordered[1][0] and ordered[1][1] < ordered[2][0]):
        raise ValueError("Train, validation, and test date windows must be chronological and non-overlapping")
    stamps = pd.to_datetime(frame["DATE"], errors="coerce").dt.date
    train = frame[
        (stamps >= _date_bound(config.train_start))
        & (stamps <= _date_bound(config.train_end))
    ].copy()
    validation = frame[
        (stamps >= _date_bound(config.validation_start))
        & (stamps <= _date_bound(config.validation_end))
    ].copy()
    test = frame[
        (stamps >= _date_bound(config.test_start))
        & (stamps <= _date_bound(config.test_end))
    ].copy()
    return {"train": train, "validation": validation, "test": test}


def _split_target_rows(rows: pd.DataFrame, horizon: int, end_date: date) -> pd.DataFrame:
    """Exclude examples whose future label lies beyond that split's end boundary."""

    target = f"fog_{horizon}h"
    target_date = pd.to_datetime(rows[f"{target}_target_date"], errors="coerce").dt.date
    return rows.loc[rows[target].notna() & (target_date <= end_date)].copy()


def station_heldout_splits(frame: pd.DataFrame, heldout_stations: tuple[str, ...]) -> dict:
    """Reserve complete stations for independent geographic holdout validation."""

    heldout = tuple(str(station).upper() for station in heldout_stations)
    if not heldout:
        return {"training": frame, "heldout": frame.iloc[0:0].copy()}
    station_values = frame["STATION"].astype(str).str.upper()
    return {
        "training": frame.loc[~station_values.isin(heldout)].copy(),
        "heldout": frame.loc[station_values.isin(heldout)].copy(),
    }


def temporal_window_stats(frame: pd.DataFrame, date_column: str = "DATE") -> dict:
    """Summarize temporal coverage for audit and drift review."""

    stamps = pd.to_datetime(frame[date_column], errors="coerce")
    valid = stamps.dropna()
    if valid.empty:
        return {"start": None, "end": None, "rows": 0}
    return {"start": valid.min().isoformat(), "end": valid.max().isoformat(), "rows": int(len(valid))}


def _dataset_fingerprint(path: str | Path) -> str:
    """Return a stable SHA-256 of the exact dataset bytes used in this run."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=True)


def _candidate_pipelines(random_state: int = 42) -> list[dict]:
    """Candidate models to compare; tree boosters are included when installed."""

    rf = RandomForestClassifier(
        n_estimators=250, max_depth=16, min_samples_leaf=2, class_weight="balanced",
        random_state=random_state, n_jobs=-1,
    )
    candidates = [
        {
            "name": "random_forest_calibrated",
            "pipeline": Pipeline([
                ("imputer", _imputer()),
                ("model", CalibratedClassifierCV(
                    rf, method="sigmoid", cv=3, ensemble=False
                )),
            ]),
        },
        {
            "name": "random_forest_balanced",
            "pipeline": Pipeline([
                ("imputer", _imputer()),
                ("model", RandomForestClassifier(
                    n_estimators=250, max_depth=16, min_samples_leaf=2, class_weight="balanced",
                    random_state=random_state, n_jobs=-1,
                )),
            ]),
        },
        {
            "name": "logistic_regression_balanced",
            "pipeline": Pipeline([
                ("imputer", _imputer()),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_state)),
            ]),
        },
        {
            "name": "logistic_regression_calibrated",
            "pipeline": Pipeline([
                ("imputer", _imputer()),
                ("scale", StandardScaler()),
                ("model", CalibratedClassifierCV(
                    LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_state),
                    method="sigmoid",
                    cv=3,
                    ensemble=False,
                )),
            ]),
        },
    ]
    try:
        from xgboost import XGBClassifier

        candidates.append({
            "name": "xgboost_balanced",
            "pipeline": Pipeline([
                ("imputer", _imputer()),
                ("model", CalibratedClassifierCV(
                    XGBClassifier(
                        n_estimators=250, max_depth=5, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=49,
                        eval_metric="logloss", random_state=random_state, n_jobs=-1,
                    ),
                    method="sigmoid",
                    cv=3,
                    ensemble=False,
                )),
            ]),
        })
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        candidates.append({
            "name": "lightgbm_balanced",
            "pipeline": Pipeline([
                ("imputer", _imputer()),
                ("model", CalibratedClassifierCV(
                    LGBMClassifier(
                        n_estimators=250, class_weight="balanced",
                        random_state=random_state, verbosity=-1,
                    ),
                    method="sigmoid",
                    cv=3,
                    ensemble=False,
                )),
            ]),
        })
    except ImportError:
        pass
    return candidates


def _train(pipeline: Pipeline, train_rows: pd.DataFrame, target: str, features: list[str]) -> Pipeline:
    pipeline.fit(train_rows[features], train_rows[target].astype(int))
    return pipeline


def _probabilities(pipeline: Pipeline, rows: pd.DataFrame, features: list[str]) -> list[float]:
    return [float(value) for value in pipeline.predict_proba(rows[features])[:, 1]]


def _calibration_info(pipeline: Pipeline) -> dict:
    estimator = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline
    calibrated = hasattr(estimator, "calibrated_classifiers_")
    return {"method": "sigmoid" if calibrated else "none", "calibrated": calibrated}


def train_model(
    dataset_path: str | Path = DEFAULT_DATASET,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    config: TrainingConfig | None = None,
) -> dict:
    """Train, evaluate, and save the fog forecast bundle."""

    cfg = config or load_training_config()
    observations, cleaning_report = load_observations(dataset_path)
    stations = list(cfg.station_ids())
    horizons = cfg.horizon_values()
    if not horizons or any(horizon <= 0 for horizon in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("Forecast horizons must be unique positive integers")
    forecast_data = build_forecast_dataset(observations, horizons=horizons)
    features = predictor_columns()

    forecast_data = forecast_data.loc[forecast_data["STATION"].isin(stations)].copy()
    if forecast_data.empty:
        raise ValueError(f"No training rows found for stations {stations}")
    splits = split_frame(forecast_data, cfg)
    train_rows, validation_rows, test_rows = splits["train"], splits["validation"], splits["test"]

    models: dict[int, Pipeline] = {}
    thresholds: dict[int, float] = {}
    metrics: dict[int, dict] = {}
    candidate_log: list[dict] = []
    best_by_horizon: dict[int, dict] = {}

    for horizon in horizons:
        target = f"fog_{horizon}h"
        train_h = _split_target_rows(train_rows, horizon, _date_bound(cfg.train_end))
        validation_h = _split_target_rows(
            validation_rows, horizon, _date_bound(cfg.validation_end)
        )
        test_h = _split_target_rows(test_rows, horizon, _date_bound(cfg.test_end))
        if train_h[target].nunique() < 2 or validation_h[target].nunique() < 2:
            raise ValueError(f"Horizon {horizon}h target needs both classes in train/validation")

        best: dict | None = None
        for candidate in _candidate_pipelines(cfg.random_state):
            pipeline = _train(candidate["pipeline"], train_h, target, features)
            probabilities = _probabilities(pipeline, validation_h, features)
            choice = choose_threshold(validation_h[target].astype(int).tolist(), probabilities, cfg.thresholds)
            candidate_record = {
                "name": candidate["name"],
                "horizon": int(horizon),
                "pipeline": pipeline,
                "calibration": _calibration_info(pipeline),
                "threshold": choice["threshold"],
                "validation_f1": choice["f1"],
                "validation_pr_auc": float(
                    average_precision_score(validation_h[target].astype(int).tolist(), probabilities)
                ),
                "validation_metrics": {
                    "threshold": choice["threshold"],
                    "precision": choice["precision"],
                    "recall": choice["recall"],
                    "f1": choice["f1"],
                    "pr_auc": float(
                        average_precision_score(validation_h[target].astype(int).tolist(), probabilities)
                    ),
                    "brier_score": float(
                        brier_score_loss(validation_h[target].astype(int).tolist(), probabilities)
                    ),
                },
            }
            candidate_log.append({k: v for k, v in candidate_record.items() if k != "pipeline"})
            if cfg.require_calibration and not candidate_record["calibration"]["calibrated"]:
                continue
            if best is None or (
                candidate_record["validation_pr_auc"],
                candidate_record["validation_f1"],
            ) > (
                best["validation_pr_auc"],
                best["validation_f1"],
            ):
                best = candidate_record

        assert best is not None
        pipeline = best["pipeline"]
        threshold = float(best["threshold"])
        thresholds[horizon] = threshold

        test_probabilities = _probabilities(pipeline, test_h, features)
        test_metrics = evaluate_metrics(test_h[target].astype(int).tolist(), test_probabilities, threshold)
        intervals = confidence_intervals(
            test_h[target].astype(int).tolist(), test_probabilities, threshold,
            n_bootstrap=cfg.ci_samples, confidence_level=cfg.ci_confidence_level,
        )
        models[horizon] = pipeline
        metrics[horizon] = {
            "algorithm": best["name"],
            "calibration": _calibration_info(pipeline),
            "validation": best["validation_metrics"],
            "test": test_metrics,
            "confidence_intervals": intervals,
            "test_rows": int(len(test_h)),
            "test_fog_rows": int(test_h[target].sum()),
        }
        best_by_horizon[horizon] = best
        print(
            f"{horizon}h: model={best['name']} threshold={threshold:.2f} "
            f"precision={test_metrics['precision']:.3f} recall={test_metrics['recall']:.3f} "
            f"f1={test_metrics['f1']:.3f} pr_auc={test_metrics['pr_auc']:.3f} "
            f"roc_auc={test_metrics['roc_auc']:.3f} ci_f1=[{intervals['f1']['lower']:.3f}, {intervals['f1']['upper']:.3f}]"
        )

    training_context: dict = {"feature_ranges": {}, "stations": []}
    horizon0 = min(horizons)
    sample = _split_target_rows(
        train_rows, horizon0, _date_bound(cfg.train_end)
    )
    for column in features:
        if column not in sample.columns:
            continue
        series = sample[column].dropna()
        if not series.empty:
            training_context["feature_ranges"][column] = {
                "min": float(series.min()),
                "max": float(series.max()),
            }
    for station_id, group in train_rows.groupby("STATION", sort=False):
        training_context["stations"].append(
            {
                "station_id": str(station_id),
                "latitude": float(group["LATITUDE"].iloc[0]),
                "longitude": float(group["LONGITUDE"].iloc[0]),
            }
        )

    bundle = {
        "model_version": cfg.model_version,
        "sklearn_version": sklearn.__version__,
        "algorithm": best_by_horizon[horizon0]["name"],
        "horizons": [int(horizon) for horizon in horizons],
        "features": list(features),
        "models": models,
        "thresholds": {int(horizon): float(thresholds[horizon]) for horizon in thresholds},
        "metrics": metrics,
        "split": {
            "train": int(len(train_rows)),
            "validation": int(len(validation_rows)),
            "test": int(len(test_rows)),
            "bounds": {key: [str(value[0]), str(value[1])] for key, value in split_bounds(cfg).items()},
        },
        "cleaning_report": cleaning_report.__dict__,
        "dataset_version": cfg.dataset_version,
        "dataset_path": str(dataset_path),
        "dataset_sha256": _dataset_fingerprint(dataset_path),
        "trained_at": date.today().isoformat(),
        "model_family": "gradient_boosting_or_forest",
        "visibility_used_as_feature": False,
        "lag_semantics": "previous observations within station; source data is irregular",
        "target_semantics": (
            "Horizon N is the Nth subsequent observation at the same station, "
            "not N elapsed wall-clock hours; source observations are irregular."
        ),
        "candidate_selection": "validation PR-AUC, then validation F1",
        "calibration": {
            **_calibration_info(models[min(horizons)]),
            "by_horizon": {
                str(horizon): _calibration_info(models[horizon])
                for horizon in horizons
            },
        },
        "training_context": training_context,
        "candidates": candidate_log,
        "config": {
            "stations": list(stations),
            "horizons": [int(horizon) for horizon in horizons],
            "split": {key: [str(value[0]), str(value[1])] for key, value in split_bounds(cfg).items()},
            "thresholds": [float(value) for value in cfg.thresholds],
            "dataset_version": cfg.dataset_version,
            "model_version": cfg.model_version,
            "random_state": cfg.random_state,
            "require_calibration": cfg.require_calibration,
            "heldout_stations": list(cfg.heldout_stations),
            "ci_method": cfg.ci_method,
            "ci_samples": cfg.ci_samples,
            "ci_confidence_level": cfg.ci_confidence_level,
        },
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
    parser.add_argument("--stations", default=None, help="Comma-separated GHCN station IDs")
    parser.add_argument("--horizons", default=None, help="Comma-separated horizon hours, e.g. 1,3,6")
    args = parser.parse_args()

    config = load_training_config()
    if args.stations:
        config = TrainingConfig(
            stations=tuple(args.stations.split(",")),
            horizons=config.horizons,
            train_start=config.train_start,
            train_end=config.train_end,
            validation_start=config.validation_start,
            validation_end=config.validation_end,
            test_start=config.test_start,
            test_end=config.test_end,
            model_version=config.model_version,
            dataset_version=config.dataset_version,
        )
    if args.horizons:
        horizons = tuple(int(token) for token in args.horizons.split(",") if token.strip().isdigit())
        if horizons:
            config = TrainingConfig(
                stations=config.stations,
                horizons=horizons,
                train_start=config.train_start,
                train_end=config.train_end,
                validation_start=config.validation_start,
                validation_end=config.validation_end,
                test_start=config.test_start,
                test_end=config.test_end,
                model_version=config.model_version,
                dataset_version=config.dataset_version,
            )
    train_model(args.data, args.output, config)


if __name__ == "__main__":
    main()
