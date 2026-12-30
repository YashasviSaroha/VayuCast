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
