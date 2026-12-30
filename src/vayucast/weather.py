"""Load Open-Meteo archive JSON onto an hourly IST index."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HOURLY_COLUMNS = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "surface_pressure",
    "cloud_cover",
)


def load_station_weather(raw_dir: Path, station_id: str, years: range) -> pd.DataFrame:
    """Read saved archive files. Timestamps are local Asia/Kolkata hours."""
    frames = []
    for year in years:
        path = raw_dir / station_id / f"{year}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        hourly = payload["hourly"]
        frame = pd.DataFrame({column: hourly[column] for column in HOURLY_COLUMNS})
        frame.insert(0, "timestamp_ist", pd.to_datetime(hourly["time"]).tz_localize("Asia/Kolkata"))
        frames.append(frame)
    weather = pd.concat(frames, ignore_index=True)
    weather = weather.sort_values("timestamp_ist").drop_duplicates("timestamp_ist", keep="last")
    weather.insert(0, "station_id", station_id)
    return weather


def load_all_weather(raw_dir: Path, station_ids: list[str], years: range) -> pd.DataFrame:
    frames = [load_station_weather(raw_dir, station_id, years) for station_id in station_ids]
    return pd.concat(frames, ignore_index=True)
