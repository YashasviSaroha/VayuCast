"""Download previous-run weather forecasts for the selected stations."""

from __future__ import annotations

import json
import sys
from calendar import monthrange
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.data.previous_runs import download_previous_runs_range, previous_run_variables  # noqa: E402


def pd_month_starts(start_date: str, end_date: str) -> list[tuple[str, str]]:
    year = int(start_date[:4])
    month = int(start_date[5:7])
    end_year = int(end_date[:4])
    end_month = int(end_date[5:7])
    ranges = []
    while (year, month) <= (end_year, end_month):
        last_day = monthrange(year, month)[1]
        month_start = f"{year}-{month:02d}-01"
        month_end = f"{year}-{month:02d}-{last_day:02d}"
        if month_end > end_date:
            month_end = end_date
        ranges.append((month_start, month_end))
        month += 1
        if month == 13:
            month = 1
            year += 1
    return ranges


def main() -> None:
    sources = yaml.safe_load((ROOT / "config" / "sources.yaml").read_text(encoding="utf-8"))
    features = yaml.safe_load((ROOT / "config" / "features.yaml").read_text(encoding="utf-8"))
    stations = json.loads((ROOT / "config" / "stations.json").read_text(encoding="utf-8"))
    hourly = previous_run_variables(features["forecast_hourly"], features["forecast_leads_days"])
    start = pd_month_starts(features["forecast_weather_start"], features["forecast_weather_end"])
    for station in stations:
        for month_start, month_end in start:
            destination = (
                ROOT
                / "data"
                / "raw"
                / "openmeteo_previous_runs"
                / station["station_id"]
                / f"{month_start[:7]}.json"
            )
            print(f"Previous runs {station['station_id']} {month_start[:7]}", flush=True)
            download_previous_runs_range(
                sources["openmeteo"]["previous_runs_url"],
                float(station["latitude"]),
                float(station["longitude"]),
                month_start,
                month_end,
                hourly,
                sources["timezone"],
                destination,
            )
    print("Phase 4 forecast-weather downloads finished")


if __name__ == "__main__":
    main()
