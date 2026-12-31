# VayuCast

Delhi PM2.5 forecasts for 24, 48 and 72 hours ahead.

Phase 1 loads hourly CPCB PM2.5, Open-Meteo weather and NASA FIRMS fire detections. Raw files are stored unchanged under `data/raw/`. Timestamps are standardised to `Asia/Kolkata` only in `data/interim/`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Phase 1

```powershell
.\.venv\Scripts\python.exe scripts\download_phase1.py
.\.venv\Scripts\python.exe scripts\report_coverage.py
.\.venv\Scripts\python.exe -m pytest
```

Coverage for the selected stations is written to `reports/phase1_coverage.csv`.

CPCB hourly repository timestamps have no offset and are treated as India Standard Time. FIRMS `acq_time` is UTC and is converted only in the interim fire file.

Open-Meteo archive weather is reanalysis. It is not the forecast that was available at prediction time.

## Phase 2

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py
.\.venv\Scripts\python.exe -m pytest
```

Cleaning flags negative values, exact zeros, values above 1000 µg/m³, and exact repeats of 12 hours or more. Diwali and winter spikes are kept. Gaps of at most 3 hours are filled from the previous valid hour only. Longer gaps stay missing.

Phase 2 tables are in `reports/`. The cleaned hourly file is written to `data/processed/` and is not committed. Weather and fire comparisons in this phase are descriptive. Archive weather is still reanalysis, and 2026 yearly FIRMS files were not available.

## Phase 3

```powershell
.\.venv\Scripts\python.exe scripts\run_phase3.py
.\.venv\Scripts\python.exe -m pytest
```

Baselines use cleaned PM2.5 only. Persistence repeats the value at the forecast origin. The same-hour 7-day average uses the origin hour and the same clock hour on the previous 6 days, and needs at least 5 of those 7 values.

Phase 3 scores origins from 2020-01-01 through 2025-12-28. Targets stay before 2026-01-01. The 2026 holdout in `config/split.yaml` is not scored.

## Phase 4

```powershell
.\.venv\Scripts\python.exe scripts\download_phase4_forecast_weather.py
.\.venv\Scripts\python.exe scripts\run_phase4.py
.\.venv\Scripts\python.exe -m pytest
```

Features use only values available at the forecast origin. PM2.5 lags, rolling statistics and neighbour values stop at the origin hour. Fire counts use detections at or before the origin. Target-time weather comes from the Open-Meteo Previous Runs API: `previous_day1`, `previous_day2` and `previous_day3` for the 24, 48 and 72 hour horizons. Archive weather is used only at the origin hour.

The feature table is written to `data/processed/features_hourly.csv.gz` and is not committed.

## Phase 5

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\run_phase5.py
.\.venv\Scripts\python.exe -m pytest
```

Models are trained separately for 24, 48 and 72 hours. Validation uses expanding windows: each fold trains on earlier years and scores the next year. The 2026 holdout is not used. Ridge, LightGBM, XGBoost and CatBoost are compared on direct PM2.5, log PM2.5 and the change from persistence. Tree models are tuned with Optuna on those same folds. LSTM and TCN models are kept only if they clearly beat LightGBM.

Phase 5 scores are development validation scores. They are not final test scores.

## Phase 6

```powershell
.\.venv\Scripts\python.exe scripts\run_phase6.py
.\.venv\Scripts\python.exe -m pytest
```

Quantile models predict the 10%, 50% and 90% PM2.5 levels for each horizon. They are trained through 2023. Conformal calibration uses 2024 only. Coverage and interval width are measured on 2025. The 2026 holdout is not used.

## Phase 7

```powershell
.\.venv\Scripts\python.exe scripts\run_phase7.py
.\.venv\Scripts\python.exe -m pytest
```

The Phase 5 ensemble is retrained on development origins only, using the frozen tuned parameters. It is then scored once on 2026 origins. Target-time weather is the previous-run forecast from 1, 2 or 3 days earlier. Observed weather at the target hour is not used.

Severe pollution is hourly cleaned PM2.5 of at least 250 µg/m³, the CPCB Severe breakpoint. CPCB AQI uses a 24-hour average; this score uses the hourly value. SHAP values come from the native LightGBM, XGBoost and CatBoost TreeSHAP outputs. Ablation retrains the same frozen models after dropping one feature group.

## Phase 8

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\train_deploy_models.py
.\.venv\Scripts\python.exe scripts\run_forecast_job.py
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
.\.venv\Scripts\python.exe -m pytest
```

The forecast job refreshes the current CPCB hourly files, Open-Meteo forecast weather and the public FIRMS 7-day files. It saves `data/live/latest_forecasts.csv`. Target-time weather is the current Open-Meteo forecast, not observed weather at the future hour.

The dashboard shows the station map, 24/48/72 hour forecasts with 80% ranges, CPCB PM2.5 bands, past forecasts against later actuals, and a warning when the newest PM2.5 hour is more than 3 hours old.

Docker:

```powershell
docker build -t vayucast .
docker run --rm -p 8501:8501 -v ${PWD}/data:/app/data -v ${PWD}/models:/app/models vayucast
```

GitHub Actions runs `pytest` on push and pull request. Run the forecast job on a schedule with Windows Task Scheduler or another hourly timer.
