"""Fetch new observations and save the latest station forecasts."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.aqi import is_stale  # noqa: E402
from vayucast.clean import clean_all_stations  # noqa: E402
from vayucast.data.coverage import read_station_pm25  # noqa: E402
from vayucast.forecast import (  # noqa: E402
    build_live_features,
    forecast_stations,
    latest_origin,
    load_point_models,
    load_quantile_models,
)
from vayucast.live import (  # noqa: E402
    fetch_cpcb_snapshot,
    fetch_forecast_weather,
    fetch_recent_fires,
    refresh_cpcb_year,
)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> None:
    sources = load_yaml(ROOT / "config" / "sources.yaml")
    cleaning = load_yaml(ROOT / "config" / "cleaning.yaml")
    features_rules = load_yaml(ROOT / "config" / "features.yaml")
    deploy = load_yaml(ROOT / "config" / "deploy.yaml")
    split = load_yaml(ROOT / "config" / "split.yaml")
    uncertainty = load_yaml(ROOT / "config" / "uncertainty.yaml")
    chosen = json.loads((ROOT / "reports" / "phase5_chosen.json").read_text(encoding="utf-8"))
    stations = json.loads((ROOT / "config" / "stations.json").read_text(encoding="utf-8"))
    station_names = {row["station_id"]: row["station_name"].strip() for row in stations}
    timezone = ZoneInfo(deploy["timezone"])
    now = datetime.now(timezone)
    year = now.year

    live_dir = ROOT / "data" / "live"
    live_dir.mkdir(parents=True, exist_ok=True)
    raw_frames = []
    for station in stations:
        destination = live_dir / "cpcb" / f"{station['station_id']}_{year}.csv"
        print(f"CPCB {station['station_id']}", flush=True)
        refresh_cpcb_year(sources["cpcb"], station, year, destination)
        piece = read_station_pm25([destination])
        piece.insert(0, "station_id", station["station_id"])
        raw_frames.append(piece)
    raw = pd.concat(raw_frames, ignore_index=True)
    history = pd.read_csv(ROOT / "data" / "interim" / "pm25_hourly_ist.csv")
    history["timestamp_ist"] = pd.to_datetime(history["timestamp_ist"], utc=True).dt.tz_convert(deploy["timezone"])
    snapshot = fetch_cpcb_snapshot(sources["cpcb"]["station_feed"], [station["station_id"] for station in stations])
    combined = pd.concat([history, raw, snapshot], ignore_index=True)
    combined["timestamp_ist"] = pd.to_datetime(combined["timestamp_ist"], utc=True).dt.tz_convert(deploy["timezone"])
    combined = combined.sort_values(["station_id", "timestamp_ist"]).drop_duplicates(
        ["station_id", "timestamp_ist"], keep="last"
    )
    start = pd.Timestamp(cleaning["start"], tz=deploy["timezone"])
    end = combined["timestamp_ist"].max()
    cleaned = clean_all_stations(combined, start, end, cleaning)
    origin = latest_origin(cleaned)
    print(f"forecast origin {origin}", flush=True)

    weather = pd.read_csv(ROOT / "data" / "processed" / "weather_hourly_ist.csv")
    weather["timestamp_ist"] = pd.to_datetime(weather["timestamp_ist"], utc=True).dt.tz_convert(deploy["timezone"])
    forecast_weather = {}
    live_weather = []
    for station in stations:
        print(f"Open-Meteo {station['station_id']}", flush=True)
        station_forecast = fetch_forecast_weather(
            deploy["openmeteo_forecast_url"],
            float(station["latitude"]),
            float(station["longitude"]),
            sources["openmeteo"]["hourly"],
            deploy["timezone"],
            int(deploy["past_days"]),
            int(deploy["forecast_days"]),
        )
        station_forecast.insert(0, "station_id", station["station_id"])
        forecast_weather[station["station_id"]] = station_forecast
        live_weather.append(station_forecast)
    weather = pd.concat([weather, *live_weather], ignore_index=True)
    weather = weather.sort_values(["station_id", "timestamp_ist"]).drop_duplicates(
        ["station_id", "timestamp_ist"], keep="last"
    )

    fires = pd.read_csv(ROOT / "data" / "interim" / "firms_punjab_haryana_delhi_ist.csv", low_memory=False)
    fires["timestamp_ist"] = pd.to_datetime(fires["timestamp_ist"], utc=True).dt.tz_convert(deploy["timezone"])
    recent_fires = fetch_recent_fires(sources["firms"]["recent_urls"], sources["firms"]["bbox"])
    if not recent_fires.empty:
        fires = pd.concat([fires, recent_fires], ignore_index=True)

    features = build_live_features(
        cleaned,
        weather,
        fires,
        pd.DataFrame(stations),
        forecast_weather,
        features_rules,
        list(split["horizons_hours"]),
        origin,
    )
    model_dir = ROOT / "models" / "deploy"
    point_models = load_point_models(model_dir, chosen)
    quantile_models = load_quantile_models(model_dir, chosen, [float(value) for value in uncertainty["quantiles"]])
    forecasts = forecast_stations(
        features,
        point_models,
        quantile_models,
        {int(key): float(value) for key, value in deploy["conformal_adjustment"].items()},
        station_names,
    )
    latest_pm25 = cleaned.dropna(subset=["pm25_clean"])["timestamp_ist"].max()
    status = {
        "generated_at": now.isoformat(),
        "origin_ist": str(origin),
        "latest_pm25_ist": str(latest_pm25),
        "stale": is_stale(latest_pm25.to_pydatetime(), now, int(deploy["stale_hours"])),
        "stations": int(forecasts["station_id"].nunique()),
    }
    forecasts.to_csv(live_dir / "latest_forecasts.csv", index=False)
    history_path = live_dir / "forecast_history.csv"
    if history_path.exists():
        previous = pd.read_csv(history_path)
        forecasts_history = pd.concat([previous, forecasts], ignore_index=True)
    else:
        forecasts_history = forecasts
    forecasts_history.to_csv(history_path, index=False)
    cleaned[["station_id", "timestamp_ist", "pm25_clean"]].to_csv(live_dir / "latest_actuals.csv", index=False)
    (live_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
    print(forecasts.to_string(index=False))
    print("Forecast job finished")


if __name__ == "__main__":
    main()
