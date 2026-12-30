"""Download official CPCB hourly station files and leave them unchanged."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import quote

import requests

USER_AGENT = "VayuCast/0.1 (Delhi PM2.5 research)"


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def fetch_delhi_stations(feed_url: str) -> list[dict]:
    """Return Delhi stations from the public CPCB live station feed."""
    response = _session().get(feed_url, timeout=60)
    response.raise_for_status()
    payload = response.json()
    stations = []
    for state in payload["country"]:
        for city in state["citiesInState"]:
            city_name = city.get("cityName") or city.get("cityId") or ""
            if str(state.get("stateId", "")).lower() != "delhi" and "delhi" not in str(city_name).lower():
                continue
            for site in city["stationsInCity"]:
                stations.append(
                    {
                        "station_id": site["siteId"],
                        "station_name": site["stationName"],
                        "latitude": site.get("latitude"),
                        "longitude": site.get("longitude"),
                        "state": state.get("stateId"),
                        "city": city_name,
                    }
                )
    return stations


def list_hourly_files(config: dict, station: dict, year: int) -> list[dict]:
    """Ask the CPCB repository which hourly raw files exist for one station-year."""
    payload = {
        "station_id": station["station_id"],
        "station_name": station["station_name"],
        "state": "",
        "city": "",
        "frequency": config["frequency"],
        "dataType": config["data_type"],
        "year": str(year),
    }
    response = _session().post(config["file_path"], json=payload, timeout=60)
    response.raise_for_status()
    body = response.json()
    if body.get("status") != "success" or not isinstance(body.get("data"), list):
        raise RuntimeError(f"Unexpected CPCB file listing for {station['station_id']} {year}: {body}")
    return body["data"]


def download_hourly_file(config: dict, filepath: str, destination: Path) -> Path:
    """Download one CPCB CSV and write the original bytes to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    session = _session()
    link = session.get(
        config["download_link"],
        params={"file_name": filepath},
        timeout=60,
    )
    link.raise_for_status()
    token = link.text.strip()
    if not token or token.startswith(("<", "{", '"')):
        raise RuntimeError(f"CPCB did not return a download token for {filepath}")
    # The portal token is already URL-encoded.
    file_response = session.get(
        f"{config['download_file']}?file_name={token}",
        timeout=120,
    )
    file_response.raise_for_status()
    content = file_response.content
    if not content.lstrip(b"\xef\xbb\xbf").startswith(b"Timestamp,"):
        raise RuntimeError(f"CPCB download was not an hourly CSV: {filepath}")
    destination.write_bytes(content)
    time.sleep(0.2)
    return destination


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
