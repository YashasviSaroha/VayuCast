"""Download Open-Meteo historical weather and keep the raw JSON."""

from __future__ import annotations

from pathlib import Path

import time

import requests

USER_AGENT = "VayuCast/0.1 (Delhi PM2.5 research)"


def _get(archive_url: str, params: dict) -> requests.Response:
    last_error = None
    for attempt in range(5):
        try:
            response = requests.get(
                archive_url,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=120,
            )
            if response.status_code in {429, 500, 502, 503, 504}:
                time.sleep(2 ** attempt)
                continue
            return response
        except requests.RequestException as error:
            last_error = error
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Open-Meteo request failed: {last_error}")


def download_archive_year(
    archive_url: str,
    latitude: float,
    longitude: float,
    year: int,
    hourly: list[str],
    timezone: str,
    destination: Path,
) -> Path:
    """Save one station-year of archive weather as the API returned it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": ",".join(hourly),
        "timezone": timezone,
    }
    response = _get(archive_url, params)
    if response.status_code == 400 and "allowed range" in response.text:
        # The archive rejects an end date newer than its latest available day.
        allowed_end = response.json()["reason"].rsplit(" ", 1)[-1]
        if allowed_end.startswith(str(year)):
            params["end_date"] = allowed_end
            response = _get(archive_url, params)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination
