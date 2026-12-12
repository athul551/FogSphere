# FogSphere — AI-Powered Localized Fog Prediction

FogSphere collects hourly weather observations from the NOAA Global Historical
Climatology Network hourly dataset (GHCNh), prepares fog labels and lag features,
trains a leakage-safe multi-horizon fog forecast, and serves localized fog risk
predictions through a REST API, a Streamlit dashboard, and a React web client.

## Status

The end-to-end pipeline is implemented and verified:

- **Training** (`training/`): reproducible, leakage-safe chronological splits,
  class-weighted calibrated Random Forest with threshold sweep, per-horizon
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
- **Tests**: 32 automated tests covering forecasting, training, prediction, and
  API service behavior.

## Quick Start

All commands below run from the repository root unless noted otherwise.

### 1. Install dependencies

```bash
python -m pip install -e .        # from pyproject.toml
# or
python -m pip install pandas numpy requests tqdm scikit-learn joblib fastapi uvicorn slowapi streamlit plotly
```

Python 3.10 or newer is recommended.

### 2. Download weather data

```bash
python download_selected_stations.py      # configured station set (Kerala region)
python download_ghcnh.py                  # discover + download Kerala stations
```

Raw NOAA GHCNh PSV files land in `data/raw/`. Internet access is required.

### 3. Prepare the dataset

```bash
python inspect_weather_data.py
python create_fog_dataset.py             # writes data/processed/fog_training.csv
```

### 4. Train and evaluate

```bash
python training/train.py                 # trains, selects thresholds, saves bundle
python training/evaluate.py             # full evaluation report
```

The training run saves `model/fog_forecast.joblib` together with:

- `model_version`: model identifier (e.g. `fog-rf-v2`)
- `algorithm`: estimator family used
- `horizons`: forecast horizons in hours (currently `[1, 3, 6]`)
- `features`: engineered feature names
- `models`: per-horizon fitted pipelines
- `thresholds`: selected decision thresholds per horizon
- `metrics`: per-horizon test metrics (precision, recall, F1, PR-AUC, ROC-AUC, confusion matrix, confidence intervals)
- `split`: chronological train/validation/test metadata
- `cleaning_report`: data validation/cleaning summary
- `dataset_version`: dataset identifier (e.g. `ghcnh-fog-v1`)
- `training_context`: training feature ranges and station list

### 5. Run the API

```bash
uvicorn api.main:app --reload
```

Interactive docs: <http://127.0.0.1:8000/docs>

### 6. Run the dashboards

Streamlit:

```bash
streamlit run dashboard/app.py
```

React (Vite + React):

```bash
cd web
npm install
npm run dev       # dev server
npm run build     # production build into web/dist
npm run lint      # lint
```

## Running the Tests

```bash
python -m pytest tests -q
python -m compileall -q api prediction training dashboard tests data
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
  "horizon_hours": 1,
  "status": "ok",
  "fog_probability": 0.18,
  "risk": "LOW",
  "predicted_fog": false,
  "predicted_class": "NO FOG",
  "threshold": 0.1,
  "interpretation": "Model-estimated fog probability from historical-condition features",
  "model_version": "fog-rf-v2",
  "data_timestamp": "2026-11-03",
  "dataset_version": "ghcnh-fog-v1",
  "confidence": 0.82,
  "station_distance_km": 0.0,
  "feature_freshness": {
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
- Probabilities are model estimates, not guaranteed real-world probabilities.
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
model/                  Saved model bundle (fog-rf-v2)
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
