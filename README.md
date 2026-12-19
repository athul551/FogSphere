# FogSphere — AI-Powered Localized Fog Prediction

FogSphere collects hourly weather observations from the NOAA Global Historical
Climatology Network hourly dataset (GHCNh), prepares fog labels and lag features,
trains a leakage-safe multi-horizon fog forecast, and serves localized fog risk
predictions through a REST API, a Streamlit dashboard, and a React web client.

## Status

The end-to-end pipeline is implemented and verified:

- **Training** (`training/`): reproducible, leakage-safe chronological splits,
  class-imbalance handling and calibrated candidate comparison, with adaptive
  validation-only threshold selection and per-horizon
  precision/recall/F1/PR-AUC/ROC-AUC + bootstrap confidence intervals, and a
  single model bundle that saves the model, feature list, thresholds, metrics,
  and dataset version together.
- **Prediction** (`prediction/`): horizon forecasts with explicit
  `ok` / `insufficient_history` / `out_of_distribution` statuses, calibrated
  confidence, feature freshness, and out-of-distribution withholding.
- **API** (`api/`): FastAPI service with health, model info/explain,
  station, live-weather, fog prediction, simulation, and historical endpoints.
- **Dashboards**: Streamlit (`dashboard/`) and React (`web/`) clients.
- **Data validation**: missing values, impossible readings, duplicate
  timestamps, station gaps, and unit assumptions are checked during cleaning.
- **Tests**: automated tests covering forecasting, training, prediction, model
  compatibility, and API service behavior.

## Quick Start

All commands below run from the repository root unless noted otherwise.

### 1. Install dependencies

```bash
uv sync --locked --extra dev      # pinned runtime + development environment
# or
python -m pip install -e ".[dev]" # editable install from pyproject.toml
```

Python 3.11 or newer is required. `pyproject.toml` pins direct dependencies,
`uv.lock` pins the resolved dependency graph, and model loading refuses a
scikit-learn version different from the bundle's recorded version. Clone with
Git LFS enabled so `model/fog_forecast.joblib` is downloaded as a real artifact.
For optional XGBoost/LightGBM candidate comparisons, install the
`model-comparison` extra with `uv sync --locked --extra dev --extra model-comparison`.
After `uv sync`, use `uv run` to execute project commands (or activate `.venv`);
with the pip install option, run commands from that activated environment.

### 2. Download weather data

```bash
uv run python download_selected_stations.py # configured station set (Kerala region)
uv run python download_ghcnh.py             # discover + download Kerala stations
```

Raw NOAA GHCNh PSV files land in `data/raw/`. Internet access is required.

### 3. Prepare the dataset

```bash
uv run python inspect_weather_data.py
uv run python create_fog_dataset.py        # writes data/processed/fog_training.csv
```

### 4. Train and evaluate

```bash
uv run python training/train.py          # trains, selects thresholds, saves bundle
uv run python training/evaluate.py       # full evaluation report
```

The training run saves `model/fog_forecast.joblib` together with:

- `model_version`: model identifier (e.g. `fog-rf-v3`)
- `algorithm`: estimator family used
- `sklearn_version`: exact scikit-learn version required to load the bundle
- `horizons`: observation-step horizons (currently `[1, 3, 6]`; see limitations)
- `features`: engineered feature names
- `models`: per-horizon fitted pipelines
- `thresholds`: selected decision thresholds per horizon
- `metrics`: per-horizon test metrics (precision, recall, F1, PR-AUC, ROC-AUC, Brier score, confusion matrix, confidence intervals)
- `split`: chronological train/validation/test metadata
- `cleaning_report`: data validation/cleaning summary
- `dataset_version`: dataset identifier (e.g. `ghcnh-fog-v1`)
- `training_context`: training feature ranges and station list

Reproduce stations, horizons, and split boundaries with `FOG_TRAIN_STATIONS`, `FOG_HELDOUT_STATIONS`,
`FOG_HORIZONS`, and `FOG_SPLIT_TRAIN_START/END`,
`FOG_SPLIT_VALIDATION_START/END`, `FOG_SPLIT_TEST_START/END`. Dates use
`YYYY-MM-DD`; the exact resolved configuration is persisted inside the bundle.

### 5. Run the API

```bash
uv run uvicorn api.main:app --reload
```

Interactive docs: <http://127.0.0.1:8000/docs>

### 6. Run the dashboards

Streamlit:

```bash
uv run streamlit run dashboard/app.py
```

React (Vite + React):

```bash
cd web
npm install
npm run dev       # http://127.0.0.1:5173 (requires the API on port 8000)
npm run build     # production build into web/dist
npm run lint      # lint
```

For local development, keep the API (`uv run uvicorn api.main:app --reload`)
and Vite dev server running in separate terminals. Vite proxies `/api` requests
to `http://127.0.0.1:8000`.

## Running the Tests

```bash
uv run python -m pytest tests -q
uv run python -m compileall -q api prediction training dashboard tests data
```

The suite covers data preparation, training helpers, prediction statuses,
confidence, out-of-distribution handling, and API service behavior.

## API

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service + model health |
| GET | `/api/risk-bands` | Risk bands, advisories, disclaimer |
| GET | `/api/fog/model` | Model version, horizons, features, thresholds, metrics, split |
| GET | `/api/fog/explain` | Feature importance |
| GET | `/api/stations/nearby` | Nearby GHCNh stations |
| GET | `/api/stations/{station_id}` | Station detail |
| GET | `/api/weather/current` | Live conditions via wttr.in |
| GET | `/api/fog/predict` | Fog prediction (GET with body, or POST) |
| GET | `/api/fog/nearby-stations` | Localized risk around a location |
| GET | `/api/fog/timeline` | Forecast timeline |
| POST | `/api/fog/simulate` | Simulate weather overrides |
| GET | `/api/historical/station/{station_id}` | Historical conditions |
| GET | `/api/historical/compare` | Station comparison |
| GET | `/api/historical/stations` | Available historical stations |
| GET | `/api/historical/prediction-vs-observation` | Prediction vs. observed fog |

### What-if simulator

The dashboard simulator adjusts temperature (°C), relative humidity (%), wind
speed (m/s), and pressure (hPa), then runs the saved model without changing the
production model. It uses the nearest station within the selected radius that
has the historical data required for a prediction.

The result shows original and simulated fog probabilities and their difference
in percentage points. The categorical risk band may remain unchanged when a
probability shift does not cross a band threshold. If no nearby station has
sufficient history, or the adjusted conditions are outside the model's supported
range, the simulator displays an explanatory message instead of a probability.

The corresponding endpoint is `POST /api/fog/simulate`; its `overrides` object
accepts `temperature`, `relative_humidity`, `wind_speed`, and `pressure`.

### Authentication

When `FOG_API_KEY` is set in the environment (or `.env`), prediction endpoints
require a matching `X-API-Key` header. Health and model-info endpoints remain open
for liveness checks. Configure before any public deployment:

```bash
export FOG_API_KEY="your-secret"
export CORS_ORIGINS="https://your-frontend.example.com"
```

### Configuration (environment variables)

`FOG_API_KEY`, `CORS_ORIGINS`, `WEATHER_PROVIDER`, `STATION_RADIUS_KM`,
`MAX_STATIONS`, `MIN_STATIONS`, `WEATHER_CACHE_TTL`, `HISTORICAL_CACHE_TTL`,
`RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`, `IDW_POWER`,
`IDW_EPSILON_KM`. See `.env.example`.

### Example prediction response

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
  "interpretation": "Model-estimated fog probability from historical-condition features",
  "model_version": "fog-rf-v3",
  "model_trained_at": "2026-11-03",
  "sklearn_version": "1.9.0",
  "data_timestamp": "2026-11-03",
  "dataset_version": "ghcnh-fog-v1",
  "confidence": 0.99,
  "station_distance_km": 0.0,
  "feature_freshness": {
    "max_lag_observations": 24,
    "max_lag_hours": 24,
    "latest_observation_age_hours": 0.5,
    "status": "fresh"
  },
  "insufficient_reason": null,
  "ood_reason": null
}
```

Withheld outcomes use explicit statuses instead of weak predictions:

- `insufficient_history`: missing features, station history shorter than the
  longest lag, or missing live conditions. Contains `insufficient_reason`.
- `out_of_distribution`: location farther than the training radius or physical
  values outside training ranges. Contains `ood_reason`.

### Docker

```bash
docker build -t fogsphere-api .
docker run -p 8000:8000 --env-file .env fogsphere-api
```

## Evaluation

The model reports per-horizon precision, recall, F1, PR-AUC, ROC-AUC, confusion
matrix, and bootstrap confidence intervals. Thresholds are chosen on validation
data only; the minority fog class is approximately 2%, so accuracy is not a useful
metric and precision/recall/F1/PR-AUC are reported instead.

Latest checked-in model (`fog-rf-v3`, scikit-learn 1.9.0), evaluated on
2024-01-01 through 2026-08-31:

| Observation steps ahead | Precision | Recall | F1 (95% bootstrap CI) | PR-AUC | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.177 | 0.345 | 0.234 (0.183–0.284) | 0.164 | 0.910 |
| 3 | 0.127 | 0.176 | 0.147 (0.102–0.193) | 0.117 | 0.886 |
| 6 | 0.217 | 0.059 | 0.093 (0.041–0.139) | 0.117 | 0.852 |

The following are validation PR-AUCs used for candidate comparison; the saved
model requires calibrated probabilities and selects by PR-AUC, then F1:

| Candidate | 1-step | 3-step | 6-step |
| --- | ---: | ---: | ---: |
| Random Forest (calibrated) | 0.244 | 0.192 | 0.157 |
| Random Forest (uncalibrated) | 0.244 | 0.192 | 0.157 |
| Logistic regression (calibrated) | 0.213 | 0.172 | 0.144 |
| Logistic regression (uncalibrated) | 0.213 | 0.172 | 0.144 |
| XGBoost (calibrated) | 0.197 | 0.164 | 0.008 |
| LightGBM (calibrated) | 0.171 | 0.137 | 0.118 |

These scores are for the present station set and observation-step targets, not
independent evidence of hourly operational forecast performance. The 2021–2023
validation window is used for model and threshold selection; it is not included
in the reported holdout test metrics.
The 6-step test recall/F1 remain weak despite useful ranking (PR-AUC 0.117);
the validation-to-test shift means the selected threshold misses many fog cases.

## Data Validation

During cleaning the pipeline checks for missing values, impossible readings
(including the dew-point-above-temperature cross-check), duplicate timestamps,
station gaps, and unit assumptions. The cleaning report is saved in the bundle
under `cleaning_report`.

### Fog label definition

When the CSV does not already contain a `fog` column, the loader concatenates
the six GHCNh present-weather fields (`pres_wx_MW1`–`MW3` and `pres_wx_AU1`–`AU3`)
and labels a row as fog (`1`) only when a field contains the standalone token
`FG` or the token begins a colon-qualified value such as `FG:...`. Matching is
case-insensitive and accepts whitespace/semicolon token boundaries. All other
rows are labeled no fog (`0`). This is a code-derived present-weather label,
not a visibility threshold; missing code fields cannot produce a dataset.

## Limitations

- The source data has large gaps and visibility encodings whose units are not
  established by this repository; visibility is excluded from model features.
- “1/3/6 horizon” targets are the 1st/3rd/6th subsequent station observations,
  not elapsed wall-clock hours. GHCNh records are irregular (median gap in the
  checked-in dataset is about 9 hours), so the API includes this horizon
  semantics explicitly; hourly operational forecasts require denser observations.
- Probabilities are model estimates, not guaranteed real-world probabilities.
- `confidence` is the calibrated probability of the predicted class (`max(p, 1-p)`),
  not an uncertainty interval. Calibration and Brier metrics can still degrade
  under temporal or station distribution shift.
- The ~2% fog-class imbalance limits achievable precision; recall is prioritized
  by the class-weighted training run.
- Predictions are only valid within the training station radius and condition
  ranges; out-of-distribution requests are withheld.

## Deployment

- API: FastAPI + Uvicorn; Docker image provided; deploy behind a reverse proxy
  with TLS and an API key before public exposure.
- Dashboard: Streamlit; deploy to Snowflake per `snowflake/setup.sql`.
- Web: Vite + React production build in `web/dist`.

CI: GitHub Actions workflows in `.github/workflows/` run Python tests and the
frontend lint/build on pull requests.

## Project Structure

```text
api/                    FastAPI service
dashboard/              Streamlit dashboard
data/raw/               Downloaded NOAA GHCNh PSV files
data/stations/          NOAA station lists and filtered station metadata
data/processed/         Combined datasets and data-analysis scripts
model/                  Saved model bundle (fog-rf-v3; Git LFS)
prediction/             Prediction, risk, and feature helpers
snowflake/              Snowflake deployment SQL
tests/                  Automated tests
training/               Dataset prep, training, evaluation, analysis
web/                    React (Vite) frontend
create_fog_dataset.py  Generate fog labels and training features
download_ghcnh.py       Discover and download Kerala-area stations
download_selected_stations.py
inspect_weather_data.py
```

## License

This repository is provided for research and operational evaluation of the
fog-prediction pipeline.
