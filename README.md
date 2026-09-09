# Fog Prediction

Python tools for collecting hourly weather observations from the NOAA Global Historical Climatology Network hourly dataset (GHCNh), preparing fog labels, and developing a fog-prediction model for Kerala and nearby stations.

## Status

The project includes a leakage-safe chronological multi-horizon training pipeline, saved model bundle, prediction API, risk bands, evaluation report, and Streamlit dashboard. The checked-in GHCNh observations are sparse and irregular, so lag features and targets use previous/subsequent observations within each station; they do not invent hourly weather values.

## Quick Start

Run commands from the repository root.

### 1. Install dependencies

```powershell
python -m pip install pandas numpy requests tqdm scikit-learn
```

Python 3.9 or newer is recommended.

### 2. Download weather data

Download the configured station set:

```powershell
python download_selected_stations.py
```

This saves files to `data/raw/`. To discover Indian stations and download stations within the Kerala bounding box instead, run:

```powershell
python download_ghcnh.py
```

Internet access is required for these commands.

### 3. Inspect and prepare the data

```powershell
python inspect_weather_data.py
python create_fog_dataset.py
```

`create_fog_dataset.py` reads `data/processed/weather_dataset.csv` and writes `data/processed/fog_training.csv`. It identifies fog from GHCNh present-weather codes beginning with `FG` and derives rain, drizzle, mist, and dust indicators.

### 4. Analyze and evaluate

```powershell
python training/check_fog_data.py
python training/analyze_visibility.py
python data/processed/analysis.py
python data/processed/particular.py
python training/create_dataset.py
python training/evaluate.py
```

Train the forecasting models and save the model contract, thresholds, split metadata, and test metrics:

```powershell
python training/train.py
python training/evaluate.py
```

Run the dashboard:

```powershell
streamlit run dashboard/app.py
```

The current experimental Random Forest workflow excludes visibility from model features because visibility can directly reveal fog and cause target leakage. `training/train.py` is currently a placeholder.

## Deploy to Snowflake

The dashboard can run as a Streamlit in Snowflake app. The deployment bundle needs
these paths at the root of a Snowflake stage:

```text
environment.yml
dashboard/app.py
data/processed/weather_dataset.csv
model/fog_forecast.joblib
prediction/
training/
```

1. Run `snowflake/setup.sql` with an account administrator, replacing
    `<your_role>` with the role that will own the application.
2. Upload the paths above to `FOG_DB.APP.FOG_APP_STAGE`, preserving their folder
    structure. Do not upload `.venv`, raw downloads, or `__pycache__` folders.
3. Open `FOG_DB.APP.FOG_DASHBOARD` in Snowsight.

The setup grants external access to `wttr.in`, which is required because the
dashboard retrieves live weather conditions at runtime. If outbound access is
not allowed in your account, replace that live-weather source with data loaded
into Snowflake before publishing the app.

The checked-in `environment.yml` pins Python 3.11 and declares the packages used
by the dashboard. Keep its scikit-learn version compatible with the environment
that produced `model/fog_forecast.joblib`.

## Data Pipeline

1. Download raw GHCNh station files into `data/raw/`.
2. Inspect and combine the weather observations into the processed CSV files.
3. Generate fog labels and derived weather features.
4. Analyze the resulting observations.
5. Train and evaluate the experimental model.

The checked-in processed files include `data/processed/weather.csv` and `data/processed/weather_dataset.csv`. The training loader derives fog from GHCNh present-weather codes beginning with `FG`; visibility is retained for analysis but is never a model feature because it can reveal the label.

## Evaluation and limitations

Training uses chronological 70%/15%/15% train, validation, and test partitions. Thresholds are selected only on validation data. Report precision, recall, F1, PR-AUC, and ROC-AUC rather than treating accuracy as meaningful for this approximately 2% minority class. Probabilities are model estimates, not guaranteed real-world probabilities.

The source data has large gaps and encoded visibility values whose units are not established by this repository. The dashboard reads current temperature, humidity, dew point, wind, pressure, and visibility from wttr.in, then combines those live conditions with station-history lag values before using `prediction.predict_fog`. Live readings are cached for 10 minutes; the dashboard reports an error if the live service is unavailable rather than silently using stale weather.

## Project Structure

```text
api/                    API entry point
data/raw/               Downloaded NOAA GHCNh PSV files
data/stations/          NOAA station lists and filtered station metadata
data/processed/         Combined datasets and data-analysis scripts
model/                  Reserved for saved model artifacts
prediction/             Saved-model prediction and risk helpers
training/               Dataset preparation, training, evaluation, and analysis
dashboard/              Streamlit historical-condition risk dashboard
create_fog_dataset.py   Generate fog labels and training features
download_ghcnh.py       Discover and download Kerala-area stations
download_selected_stations.py
                        Download the configured station set
inspect_weather_data.py Inspect downloaded or processed weather data
```

## Data Source

Weather observations are downloaded from the [NOAA GHCNh hourly dataset](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-hourly). The raw station files are pipe-separated (`.psv`) and may be large, so avoid committing newly downloaded files unless they are intentionally part of a reproducible sample.

## Notes

- Run commands from the repository root so the relative paths in the scripts resolve correctly.
- Generated files may overwrite existing processed outputs; review the configured input and output paths before running a pipeline step.
- The project does not currently provide automated tests, a packaged command-line interface, or a running prediction API.
