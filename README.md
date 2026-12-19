# FogSphere

FogSphere is a localized fog-risk prediction platform built around NOAA GHCNh station observations, live weather providers, a calibrated machine-learning bundle, and two dashboards.

It provides:

- Station-aware fog-risk prediction
- Nearby-station localization with inverse-distance weighting
- Observation-step horizons of 1, 3, and 6 subsequent station observations
- Explicit `ok`, `insufficient_history`, and `out_of_distribution` prediction statuses
- A FastAPI service
- A Streamlit dashboard
- A React/Vite frontend with Leaflet
- What-if weather simulations
- Historical station analysis and prediction-vs-observation data
- Docker and Snowflake deployment assets

> FogSphere is a research and operational-evaluation system, not a replacement for official meteorological or road-safety warnings.

## Repository status

The end-to-end pipeline is implemented:

- Reproducible chronological data splitting
- Station-isolated lag and trend features
- Validation-only threshold selection
- Calibrated candidate-model comparison
- Model, feature, threshold, metric, cleaning, and dataset metadata in one bundle
- Data cleaning and impossible-reading validation
- Duplicate timestamp removal and reporting
- Out-of-distribution prediction withholding
- Geographic held-out station support
- Temporal coverage reporting
- FastAPI, Streamlit, React, Docker, and Snowflake integration

The latest local verification passed:

- 49 Python tests
- Python compileall
- Python Ruff lint
- Frontend Oxlint
- Frontend Vite production build
- FastAPI OpenAPI and health smoke checks

GitHub Actions also has separate CI workflows for Python, frontend, and combined verification.

## Important horizon semantics

FogSphere horizons are **observation steps**, not elapsed wall-clock hours.

For example:

- Horizon `1` means the next subsequent observation at that station.
- Horizon `3` means the third subsequent observation.
- Horizon `6` means the sixth subsequent observation.

GHCNh source observations are irregular. Lags and targets count previous or subsequent station observations and do not guarantee fixed hourly intervals.

The API exposes `horizon_observations` as the canonical field. `horizon_hours` is retained only as a deprecated compatibility alias and must not be interpreted as elapsed wall-clock time.

## Architecture

```text
NOAA GHCNh data
      |
      v
Training data cleaning and label creation
      |
      v
Station-isolated lag/trend feature engineering
      |
      v
Chronological train / validation / test splitting
      |
      v
Candidate model comparison and calibration
      |
      v
Joblib model bundle
      |
      v
FastAPI prediction service
      +--> Streamlit dashboard
      +--> React/Vite frontend
```

## Main components

- `api/` — FastAPI application, configuration, weather providers, station lookup, prediction, historical, and simulation services
- `prediction/` — shared feature preparation, model compatibility, prediction statuses, and risk bands
- `training/` — cleaning, feature engineering, chronological splitting, model comparison, evaluation, and bundle creation
- `dashboard/` — Streamlit terminal-style dashboard
- `web/` — React 19, Vite, and Leaflet frontend
- `model/` — checked-in Git LFS model bundle
- `data/` — raw, station, and processed data locations
- `tests/` — unit and integration tests
- `snowflake/` — Snowflake Streamlit setup
- `.github/workflows/` — GitHub Actions CI workflows

## Requirements

- Python 3.11 or newer
- Node.js 20 or newer for frontend workflows
- Git LFS for the saved model artifact
- Internet access for NOAA and wttr.in downloads
- Optional Docker or Snowflake services for deployment

Python dependencies are defined in `pyproject.toml` and locked by `uv.lock`.

## Installation

### Python environment

```bash
uv sync --locked --extra dev
```

Alternative pip installation:

```bash
python -m pip install -e ".[dev]"
```

Optional model-comparison dependencies:

```bash
uv sync --locked --extra dev --extra model-comparison
```

When using pip, activate the environment before running project commands.

### Frontend environment

```bash
cd web
npm ci
npm run dev
```

The Vite development server defaults to `http://127.0.0.1:5173` and proxies `/api` to `http://127.0.0.1:8000`.

## Data acquisition

Download selected stations:

```bash
uv run python download_selected_stations.py
```

Discover and download Kerala-area stations:

```bash
uv run python download_ghcnh.py
```

Raw NOAA GHCNh pipe-separated files are written under `data/raw/`.

Inspect source weather data:

```bash
uv run python inspect_weather_data.py
```

Create the combined fog-label dataset:

```bash
uv run python create_fog_dataset.py
```

The standard processed training input is `data/processed/weather_dataset.csv`.

## Training

Train and save the model bundle:

```bash
uv run python training/train.py
```

Run the evaluation report:

```bash
uv run python training/evaluate.py
```

The saved bundle contains:

- Model version and exact scikit-learn version
- Algorithm and per-horizon models
- Feature list
- Per-horizon thresholds
- Validation and test metrics
- Confidence intervals
- Calibration metadata
- Chronological split metadata
- Cleaning report
- Dataset version and SHA-256 fingerprint
- Training feature ranges and station context
- Horizon and lag semantics
- Candidate selection metadata

## Reproducible configuration

Training and split dates can be configured with environment variables:

- `FOG_TRAIN_STATIONS`
- `FOG_HELDOUT_STATIONS`
- `FOG_HORIZONS`
- `FOG_SPLIT_TRAIN_START`
- `FOG_SPLIT_TRAIN_END`
- `FOG_SPLIT_VALIDATION_START`
- `FOG_SPLIT_VALIDATION_END`
- `FOG_SPLIT_TEST_START`
- `FOG_SPLIT_TEST_END`

Dates use ISO format:

```text
YYYY-MM-DD
```

Example:

```bash
FOG_TRAIN_STATIONS="INM00043339,INM00043341" \
FOG_HELDOUT_STATIONS="INM00043335" \
FOG_HORIZONS="1,3,6" \
uv run python training/train.py
```

Held-out station support reserves complete stations for geographic validation. It does not by itself add independent real-world station observations or provider-shift measurements.

## Running the API

```bash
uv run uvicorn api.main:app --reload --port 8000
```

Interactive API documentation:

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

## Running dashboards

Streamlit:

```bash
uv run streamlit run dashboard/app.py
```

React:

```bash
cd web
npm ci
npm run dev
```

Production frontend build:

```bash
cd web
npm run build
npm run lint
```

## API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service, model, and dataset health |
| `GET` | `/api/risk-bands` | Risk bands, advisories, and disclaimer |
| `GET` | `/api/fog/model` | Model metadata and metrics |
| `GET` | `/api/fog/explain` | Model-level feature importance |
| `GET` | `/api/stations/nearby` | Nearby GHCNh stations |
| `GET` | `/api/stations/{station_id}` | Station details |
| `GET` | `/api/weather/current` | Live provider conditions |
| `GET` | `/api/fog/predict` | Prediction for one nearest station |
| `GET` | `/api/fog/nearby-stations` | Multi-station localized risk |
| `GET` | `/api/fog/timeline` | Provider/projection timeline |
| `POST` | `/api/fog/simulate` | What-if weather simulation |
| `GET` | `/api/historical/station/{station_id}` | Station historical analysis |
| `GET` | `/api/historical/compare` | Historical climatology comparison |
| `GET` | `/api/historical/stations` | Available historical stations |
| `GET` | `/api/historical/prediction-vs-observation` | Historical prediction-vs-observation points |

## Prediction response semantics

Predictions use one of three statuses:

- `ok` — a probability was produced from sufficient history and supported conditions
- `insufficient_history` — required history or live conditions are unavailable
- `out_of_distribution` — location or physical conditions fall outside supported training ranges

Example response:

```json
{
  "location": "Kodaikanal",
  "horizon_observations": 1,
  "horizon_hours": 1,
  "horizon_deprecated_alias": true,
  "horizon_semantics": "Horizon N is the Nth subsequent observation at the same station, not N elapsed wall-clock hours; source observations are irregular.",
  "status": "ok",
  "fog_probability": 0.01,
  "risk": "VERY LOW",
  "predicted_fog": false,
  "predicted_class": "NO FOG",
  "threshold": 0.0126,
  "confidence": 0.99,
  "insufficient_reason": null,
  "ood_reason": null
}
```

`horizon_hours` is deprecated and may not correspond to elapsed wall-clock hours. Consumers should use `horizon_observations` and `horizon_semantics`.

## Confidence and probability interpretation

`confidence` is the probability of the predicted class:

```text
max(fog_probability, 1 - fog_probability)
```

It is not a statistical uncertainty interval.

A predicted probability is a model estimate, not a guaranteed real-world probability. Risk bands and advisories are screening aids and should not replace official warnings.

## What-if simulator

The simulator adjusts:

- Temperature
- Relative humidity
- Wind speed
- Pressure
- Optionally dew point

It reruns the saved model without changing the production bundle. Missing station history or unsupported conditions return an explanatory withheld result instead of a probability.

## Authentication and CORS

Set `FOG_API_KEY` to require an `X-API-Key` header for prediction endpoints:

```bash
export FOG_API_KEY="replace-with-a-secret"
export CORS_ORIGINS="https://your-frontend.example.com"
```

Health and model-information endpoints remain available for liveness checks.

Do not commit real API keys or secrets to source control.

## Runtime configuration

Supported environment variables:

- `FOG_API_KEY`
- `CORS_ORIGINS`
- `WEATHER_PROVIDER`
- `STATION_RADIUS_KM`
- `MAX_STATIONS`
- `MIN_STATIONS`
- `WEATHER_CACHE_TTL`
- `HISTORICAL_CACHE_TTL`
- `RATE_LIMIT_REQUESTS`
- `RATE_LIMIT_WINDOW_SECONDS`
- `IDW_POWER`
- `IDW_EPSILON_KM`
- `OPENWEATHER_API_KEY`
- `WEATHERAPI_KEY`

Runtime defaults are defined in `api/config.py`.

## Fog label definition

When a `fog` column is not already present, the training loader concatenates GHCNh present-weather fields:

- `pres_wx_MW1` through `MW3`
- `pres_wx_AU1` through `AU3`

A row is labeled fog only when a standalone `FG` token or colon-qualified `FG:...` token is detected.

This is a code-derived present-weather label, not a visibility-distance threshold. Missing or inconsistent present-weather fields can affect the label.

## Data validation

The cleaning pipeline checks:

- Missing numeric readings
- Impossible temperature and dew-point readings
- Relative humidity, wind, pressure, and elevation ranges
- Dew point above temperature
- Duplicate station/timestamp rows
- Invalid timestamps and coordinates
- Station observation gaps
- Unit assumptions

Impossible readings are masked rather than silently imputed. Missing values are passed to the fitted model imputer in the normal training and inference pipelines.

Visibility is not used as a model predictor because source units and encodings are not reliably established in this repository.

## Evaluation

The latest checked-in model is `fog-rf-v3` with scikit-learn `1.9.0`.

It was evaluated on 2024-01-01 through 2026-08-31:

| Observation steps ahead | Precision | Recall | F1 (95% bootstrap CI) | PR-AUC | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.177 | 0.345 | 0.234 (0.183–0.284) | 0.164 | 0.910 |
| 3 | 0.127 | 0.176 | 0.147 (0.102–0.193) | 0.117 | 0.886 |
| 6 | 0.217 | 0.059 | 0.093 (0.041–0.139) | 0.117 | 0.852 |

Validation PR-AUC values used for candidate comparison:

| Candidate | 1-step | 3-step | 6-step |
| --- | ---: | ---: | ---: |
| Random Forest (calibrated) | 0.244 | 0.192 | 0.157 |
| Random Forest (uncalibrated) | 0.244 | 0.192 | 0.157 |
| Logistic regression (calibrated) | 0.213 | 0.172 | 0.144 |
| Logistic regression (uncalibrated) | 0.213 | 0.172 | 0.144 |
| XGBoost (calibrated) | 0.197 | 0.164 | 0.008 |
| LightGBM (calibrated) | 0.171 | 0.137 | 0.118 |

These metrics describe the present station set and observation-step targets. They are not independent evidence of hourly operational forecast performance.

The 2021–2023 validation window is used for model and threshold selection. The 2024–2026 holdout test is reported separately.

## Testing

Run the Python suite:

```bash
uv run python -m pytest tests -q
```

Run Python compilation:

```bash
uv run python -m compileall -q api prediction training dashboard tests data
```

Run Python lint:

```bash
uv run python -m ruff check .
```

Run frontend verification:

```bash
cd web
npm ci
npm run lint
npm run build
```

Run the API smoke checks:

```bash
uv run python -c "from fastapi.testclient import TestClient; from api.main import app; client = TestClient(app); assert client.get('/openapi.json').status_code == 200; assert client.get('/api/health').json()['model_available']"
```

## GitHub Actions

The repository includes three workflows:

- `CI` — Ruff, Python tests, compileall, API smoke checks, frontend lint, and frontend build
- `Python Tests` — Python tests and compileall on Python 3.11 and 3.12
- `Frontend` — frontend lint and production build on Node.js 20

Workflow files are located in `.github/workflows/`.

## Docker

Build the API image:

```bash
docker build -t fogsphere-api .
```

Run with an environment file:

```bash
docker run -p 8000:8000 --env-file .env fogsphere-api
```

The Docker image includes a container health check for `/api/health`.

## Snowflake

The Snowflake setup script is in `snowflake/setup.sql`.

Before running it, set the session role variable as described in the script. It creates:

- FogSphere database and schema
- Warehouse
- Application stage
- wttr.in network rule and external access integration
- Snowflake Streamlit app
- Relevant role grants

The setup script covers Streamlit deployment. The FastAPI Docker deployment and Snowflake deployment are separate runtime choices.

## Security notes

- Keep `FOG_API_KEY` in environment variables or secret managers.
- Configure a production CORS allow-list.
- Deploy behind HTTPS and a reverse proxy.
- The live wttr.in provider is third-party and unauthenticated at the application layer.
- Provider timestamps and availability should be treated according to the freshness metadata returned by the API.
- The model bundle should be loaded from Git LFS or a verified artifact source.

## Limitations

- GHCNh source observations are irregular, so observation-step horizons do not represent fixed elapsed hours.
- Source visibility units are not established, so visibility is excluded from the model.
- Live wttr.in conditions are provider estimates and are not guaranteed to match GHCNh station observations.
- Fog labels come from present-weather codes rather than an independently validated visibility threshold.
- The minority fog class is approximately 2%, limiting precision and recall.
- Calibration and Brier performance can degrade with temporal or station distribution shift.
- Inverse-distance station fusion is a spatial estimator, not a calibrated location-wide probability.
- The latest metrics are for the present station set and are not independent operational evidence.
- Predictions outside support ranges are withheld instead of extrapolated.
- Historical chart points are historical model rescoring and should not be interpreted as a previously issued forecast audit trail.

## Project structure

```text
api/                    FastAPI service
api/fog.py              Prediction orchestration and localized risk
api/weather.py          Live weather provider abstraction
api/stations.py         GHCNh station catalogue and lookup
api/historical.py       Historical analysis

dashboard/              Streamlit dashboard
prediction/             Prediction, feature, model compatibility, and risk helpers
training/               Dataset cleaning, engineering, training, evaluation, and metrics

data/raw/               Downloaded NOAA GHCNh files
data/stations/          Station catalogues
data/processed/         Processed datasets
model/                  Saved Git LFS model bundle

web/src/                React application
web/public/             Static frontend assets

tests/                  Automated tests
.github/workflows/      GitHub Actions workflows
snowflake/              Snowflake setup SQL

Dockerfile              Docker API image
pyproject.toml          Python dependencies and tool configuration
uv.lock                 Locked Python dependency graph
VERIFICATION.md         Verification command record
```

## License

This repository is provided for research and operational evaluation of the FogSphere fog-prediction pipeline.