"""Download Phase 1 raw CPCB, Open-Meteo and FIRMS files."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.data.cpcb import (  # noqa: E402
    download_hourly_file,
    fetch_delhi_stations,
    list_hourly_files,
    save_json,
)
from vayucast.data.firms import download_file  # noqa: E402
from vayucast.data.openmeteo import download_archive_year  # noqa: E402


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config" / "sources.yaml").read_text(encoding="utf-8"))


def download_cpcb(config: dict) -> list[dict]:
    raw_dir = ROOT / "data" / "raw" / "cpcb"
    stations = fetch_delhi_stations(config["cpcb"]["station_feed"])
    save_json(raw_dir / "stations_live.json", stations)
    by_id = {station["station_id"]: station for station in stations}
    selected = []
    end_year = date.today().year
    for station_id in config["cpcb"]["candidate_station_ids"]:
        station = by_id.get(station_id)
        if station is None:
            print(f"skip missing station {station_id}")
            continue
        selected.append(station)
        for year in range(2019, end_year + 1):
            files = list_hourly_files(config["cpcb"], station, year)
            if not files:
                print(f"no hourly file {station_id} {year}")
                continue
            for entry in files:
                destination = raw_dir / station_id / f"{year}_{entry['filename']}"
                print(f"CPCB {station_id} {year}")
                download_hourly_file(config["cpcb"], entry["filepath"], destination)
    save_json(raw_dir / "candidate_stations.json", selected)
    return selected


def download_weather(config: dict, stations: list[dict]) -> None:
    end_year = date.today().year
    for station in stations:
        if station.get("latitude") is None or station.get("longitude") is None:
            print(f"skip weather, no coordinates {station['station_id']}")
            continue
        for year in range(2019, end_year + 1):
            destination = (
                ROOT / "data" / "raw" / "openmeteo" / station["station_id"] / f"{year}.json"
            )
            print(f"Open-Meteo {station['station_id']} {year}", flush=True)
            download_archive_year(
                config["openmeteo"]["archive_url"],
                float(station["latitude"]),
                float(station["longitude"]),
                year,
                config["openmeteo"]["hourly"],
                config["timezone"],
                destination,
            )


def download_fires(config: dict) -> None:
    raw_dir = ROOT / "data" / "raw" / "firms"
    firms = config["firms"]
    for product in firms["yearly_products"]:
        for year in range(firms["yearly_start"], firms["yearly_end"] + 1):
            url = firms["yearly_url"].format(product=product, year=year)
            destination = raw_dir / "yearly" / f"{product}_{year}_India.csv"
            print(f"FIRMS {destination.name}")
            download_file(url, destination)
    for url in firms["recent_urls"]:
        destination = raw_dir / "recent" / url.rsplit("/", 1)[-1]
        print(f"FIRMS {destination.name}")
        download_file(url, destination)


def main() -> None:
    config = load_config()
    stations = download_cpcb(config)
    download_weather(config, stations)
    download_fires(config)
    print("Phase 1 downloads finished")


if __name__ == "__main__":
    main()
