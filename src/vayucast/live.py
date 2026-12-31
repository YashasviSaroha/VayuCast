"""Fetch the live inputs used by the scheduled forecast job."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from vayucast.data.coverage import read_station_pm25
from vayucast.data.timezone import firms_timestamp_to_ist
from vayucast.weather import HOURLY_COLUMNS

USER_AGENT = "VayuCast/0.1 (Delhi PM2.5 research)"


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def refresh_cpcb_year(config: dict, station: dict, year: int, destination: Path) -> Path:
    """Download the current CPCB hourly file even if an older copy exists."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    session = _session()
    listing = session.post(
        config["file_path"],
        json={
            "station_id": station["station_id"],
            "station_name": station["station_name"],
            "state": "",
            "city": "",
            "frequency": config["frequency"],
            "dataType": config["data_type"],
            "year": str(year),
        },
        timeout=60,
    )
    listing.raise_for_status()
    files = listing.json().get("data") or []
    if not files:
        raise RuntimeError(f"No CPCB hourly file for {station['station_id']} {year}")
    filepath = files[0]["filepath"]
    link = session.get(config["download_link"], params={"file_name": filepath}, timeout=60)
    link.raise_for_status()
    token = link.text.strip()
    response = session.get(f"{config['download_file']}?file_name={token}", timeout=120)
    response.raise_for_status()
    content = response.content
    if not content.lstrip(b"\xef\xbb\xbf").startswith(b"Timestamp,"):
        raise RuntimeError(f"CPCB download was not an hourly CSV: {filepath}")
    destination.write_bytes(content)
    time.sleep(0.2)
    return destination


def fetch_forecast_weather(
    forecast_url: str,
    latitude: float,
    longitude: float,
    hourly: list[str],
    timezone: str,
    past_days: int,
    forecast_days: int,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(hourly),
        "timezone": timezone,
        "past_days": past_days,
        "forecast_days": forecast_days,
    }
    response = _session().get(forecast_url, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    frame = pd.DataFrame({column: payload["hourly"][column] for column in HOURLY_COLUMNS})
    stamps = pd.to_datetime(payload["hourly"]["time"])
    if getattr(stamps, "tz", None) is None:
        stamps = stamps.tz_localize(timezone)
    frame.insert(0, "timestamp_ist", stamps)
    return frame


def fetch_recent_fires(urls: list[str], bbox: dict) -> pd.DataFrame:
    frames = []
    for url in urls:
        response = _session().get(url, timeout=120)
        response.raise_for_status()
        destination_text = response.text
        frame = pd.read_csv(pd.io.common.StringIO(destination_text))
        if frame.empty or "acq_date" not in frame.columns:
            continue
        frame = frame[
            frame["longitude"].between(bbox["west"], bbox["east"])
            & frame["latitude"].between(bbox["south"], bbox["north"])
        ].copy()
        if frame.empty:
            continue
        frame["timestamp_ist"] = [
            firms_timestamp_to_ist(date, clock) for date, clock in zip(frame["acq_date"], frame["acq_time"])
        ]
        # The public 7-day files have no vegetation type field.
        if "type" not in frame.columns:
            frame["type"] = 0
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["timestamp_ist", "latitude", "longitude", "frp", "confidence", "type"])
    return pd.concat(frames, ignore_index=True)


def fetch_cpcb_snapshot(feed_url: str, station_ids: list[str]) -> pd.DataFrame:
    """Read the latest CPCB station-feed PM2.5 averages for the selected sites."""
    response = _session().get(feed_url, timeout=60)
    response.raise_for_status()
    payload = response.json()
    wanted = set(station_ids)
    rows = []
    for state in payload["country"]:
        for city in state.get("citiesInState") or []:
            for site in city.get("stationsInCity") or []:
                if site.get("siteId") not in wanted:
                    continue
                pm25 = None
                for pollutant in site.get("pollutants") or []:
                    if pollutant.get("indexId") == "PM2.5":
                        pm25 = pd.to_numeric(pollutant.get("avg"), errors="coerce")
                stamp = pd.to_datetime(site.get("lastUpdate"), format="%d-%m-%Y %H:%M:%S", errors="coerce")
                if pd.isna(stamp) or pd.isna(pm25):
                    continue
                rows.append(
                    {
                        "station_id": site["siteId"],
                        "timestamp_ist": stamp.tz_localize("Asia/Kolkata"),
                        "pm25": float(pm25),
                    }
                )
    return pd.DataFrame(rows, columns=["station_id", "timestamp_ist", "pm25"])


def read_live_pm25(paths: list[Path]) -> pd.DataFrame:
    return read_station_pm25(paths)
