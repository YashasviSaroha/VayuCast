"""Download Open-Meteo previous-run forecasts and keep the raw JSON."""

from __future__ import annotations

import time
from pathlib import Path

import requests

USER_AGENT = "VayuCast/0.1 (Delhi PM2.5 research)"


def previous_run_variables(base_variables: list[str], leads: list[int]) -> list[str]:
    names = []
    for lead in leads:
        for variable in base_variables:
            names.append(f"{variable}_previous_day{lead}")
    return names


def download_previous_runs_range(
    previous_runs_url: str,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    hourly: list[str],
    timezone: str,
    destination: Path,
) -> Path:
    """Save one previous-runs response as the API returned it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(hourly),
        "timezone": timezone,
    }
    last_error = None
    for attempt in range(8):
        try:
            response = requests.get(
                previous_runs_url,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=180,
            )
            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", "30"))
                time.sleep(max(wait, 15 * (attempt + 1)))
                continue
            if response.status_code in {500, 502, 503, 504}:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            destination.write_bytes(response.content)
            time.sleep(1)
            return destination
        except requests.RequestException as error:
            last_error = error
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Previous-runs request failed for {start_date} to {end_date}: {last_error}")
