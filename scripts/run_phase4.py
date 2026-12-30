"""Build the Phase 4 feature table and write coverage reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.features import FEATURE_COLUMNS, attach_horizon, build_origin_table, load_previous_runs  # noqa: E402


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> None:
    rules = load_yaml(ROOT / "config" / "features.yaml")
    split = load_yaml(ROOT / "config" / "split.yaml")
    np.random.seed(int(rules["seed"]))
    timezone = rules["timezone"]

    cleaned = pd.read_csv(ROOT / "data" / "processed" / "pm25_hourly_clean.csv")
    weather = pd.read_csv(ROOT / "data" / "processed" / "weather_hourly_ist.csv")
    fires = pd.read_csv(ROOT / "data" / "interim" / "firms_punjab_haryana_delhi_ist.csv", low_memory=False)
    stations = pd.DataFrame(json.loads((ROOT / "config" / "stations.json").read_text(encoding="utf-8")))

    origin = build_origin_table(cleaned, weather, fires, stations, rules)
    previous_runs = {
        station_id: load_previous_runs(ROOT / "data" / "raw" / "openmeteo_previous_runs", station_id, range(2024, 2027))
        for station_id in stations["station_id"]
    }

    frames = []
    for horizon in split["horizons_hours"]:
        frames.append(attach_horizon(origin, previous_runs, int(horizon), rules))
    features = pd.concat(frames, ignore_index=True)

    keep = [
        "station_id",
        "origin_ist",
        "target_ist",
        "horizon_hours",
        "target_pm25",
        "target_season",
        *FEATURE_COLUMNS,
    ]
    features = features[keep]
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    features.to_csv(processed / "features_hourly.csv.gz", index=False)

    origin_time = pd.to_datetime(features["origin_ist"], utc=True).dt.tz_convert(timezone)
    target_time = pd.to_datetime(features["target_ist"], utc=True).dt.tz_convert(timezone)
    development = features[
        (origin_time >= pd.Timestamp(split["development_origin_start"], tz=timezone))
        & (origin_time <= pd.Timestamp(split["development_origin_end"], tz=timezone))
        & (target_time < pd.Timestamp(split["test_start"], tz=timezone))
    ]

    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": FEATURE_COLUMNS}).to_csv(reports / "phase4_feature_list.csv", index=False)

    coverage_rows = []
    for horizon, group in development.groupby("horizon_hours", sort=True):
        for column in FEATURE_COLUMNS:
            coverage_rows.append(
                {
                    "horizon_hours": int(horizon),
                    "feature": column,
                    "rows": int(len(group)),
                    "present": int(group[column].notna().sum()),
                    "missing_percent": round(100.0 * group[column].isna().mean(), 2),
                }
            )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(reports / "phase4_feature_coverage.csv", index=False)

    weather_rows = []
    development = development.copy()
    development["target_year"] = pd.to_datetime(development["target_ist"], utc=True).dt.tz_convert(timezone).dt.year
    for (horizon, year), group in development.groupby(["horizon_hours", "target_year"], sort=True):
        weather_rows.append(
            {
                "horizon_hours": int(horizon),
                "target_year": int(year),
                "rows": int(len(group)),
                "fc_temp_present": int(group["fc_temp"].notna().sum()),
                "fc_temp_missing_percent": round(100.0 * group["fc_temp"].isna().mean(), 2),
                "fc_rain_present": int(group["fc_rain"].notna().sum()),
                "fc_rain_missing_percent": round(100.0 * group["fc_rain"].isna().mean(), 2),
                "fc_precip_present": int(group["fc_precip"].notna().sum()),
            }
        )
    weather_coverage = pd.DataFrame(weather_rows)
    weather_coverage.to_csv(reports / "phase4_forecast_weather_coverage.csv", index=False)

    print("feature rows", len(features))
    print("development rows", len(development))
    print("feature columns", len(FEATURE_COLUMNS))
    print(weather_coverage.to_string(index=False))
    worst = coverage.sort_values("missing_percent", ascending=False).head(15)
    print(worst.to_string(index=False))
    print("Phase 4 finished")


if __name__ == "__main__":
    main()
