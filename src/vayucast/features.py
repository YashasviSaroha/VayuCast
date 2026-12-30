"""Build leakage-safe forecast features from values available at the origin."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vayucast.baselines import same_hour_average
from vayucast.eda import DIWALI_DATES, SEASON_BY_MONTH


def wind_components(speed: pd.Series, direction: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return eastward and northward wind components from speed and from-direction."""
    radians = np.deg2rad(direction.astype(float))
    u_wind = -speed.astype(float) * np.sin(radians)
    v_wind = -speed.astype(float) * np.cos(radians)
    return u_wind, v_wind


def cyclic(values: pd.Series, period: float) -> tuple[pd.Series, pd.Series]:
    angle = 2.0 * np.pi * values.astype(float) / period
    return np.sin(angle), np.cos(angle)


def diwali_window_flag(timestamps: pd.Series, window_days: int) -> pd.Series:
    dates = pd.to_datetime(timestamps, utc=True).dt.tz_convert("Asia/Kolkata").dt.normalize()
    flag = pd.Series(False, index=timestamps.index)
    for date_text in DIWALI_DATES:
        centre = pd.Timestamp(date_text, tz="Asia/Kolkata")
        start = centre - pd.Timedelta(days=window_days)
        end = centre + pd.Timedelta(days=window_days)
        flag = flag | ((dates >= start) & (dates <= end))
    return flag.astype(int)


def load_previous_runs(raw_dir: Path, station_id: str, years: range) -> pd.DataFrame:
    frames = []
    station_dir = raw_dir / station_id
    paths = sorted(station_dir.glob("*.json")) if station_dir.exists() else []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        hourly = payload["hourly"]
        frame = pd.DataFrame(hourly)
        frame["timestamp_ist"] = pd.to_datetime(frame["time"]).dt.tz_localize("Asia/Kolkata")
        frames.append(frame.drop(columns=["time"]))
    if not frames:
        return pd.DataFrame(columns=["timestamp_ist"])
    weather = pd.concat(frames, ignore_index=True)
    return weather.sort_values("timestamp_ist").drop_duplicates("timestamp_ist", keep="last")


def hourly_fire_features(fires: pd.DataFrame, index: pd.DatetimeIndex, rules: dict) -> pd.DataFrame:
    """Count past vegetation fires. A fire after the origin hour is excluded."""
    work = fires.copy()
    work["timestamp_ist"] = pd.to_datetime(work["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    work = work[work["type"].eq(rules["vegetation_fire_type"])].copy()
    if rules.get("exclude_low_confidence", True):
        confidence = work["confidence"].astype(str).str.lower()
        work = work[~confidence.isin(["l", "low"])]
    work["frp"] = pd.to_numeric(work["frp"], errors="coerce").fillna(0.0)
    hourly = pd.DataFrame(index=index)
    origin_values = index.to_numpy()
    for region, box in rules["fire_regions"].items():
        inside = work[
            work["longitude"].between(box["west"], box["east"])
            & work["latitude"].between(box["south"], box["north"])
        ].sort_values("timestamp_ist")
        fire_times = inside["timestamp_ist"].to_numpy()
        fire_frp = inside["frp"].to_numpy(dtype=float)
        cumulative_frp = np.concatenate([[0.0], np.cumsum(fire_frp)])
        right = np.searchsorted(fire_times, origin_values, side="right")
        for window in rules["fire_windows_hours"]:
            start_values = (index - pd.Timedelta(hours=window)).to_numpy()
            left = np.searchsorted(fire_times, start_values, side="right")
            hourly[f"fire_{region}_count_{window}h"] = right - left
            hourly[f"fire_{region}_frp_{window}h"] = cumulative_frp[right] - cumulative_frp[left]
    return hourly


def nearest_station_map(stations: pd.DataFrame) -> dict[str, str]:
    mapping = {}
    for _, station in stations.iterrows():
        others = stations[stations["station_id"] != station["station_id"]].copy()
        distance = (others["latitude"] - station["latitude"]) ** 2 + (others["longitude"] - station["longitude"]) ** 2
        mapping[station["station_id"]] = others.loc[distance.idxmin(), "station_id"]
    return mapping


def add_pm25_features(station: pd.DataFrame, rules: dict) -> pd.DataFrame:
    out = station.sort_values("timestamp_ist").reset_index(drop=True)
    values = out["pm25_filled"].astype(float)
    for lag in rules["pm25_lags_hours"]:
        out[f"pm25_lag_{lag}"] = values.shift(lag)
    for window in rules["rolling_windows_hours"]:
        min_periods = max(1, int(window * float(rules["rolling_min_fraction"])))
        rolled = values.rolling(window, min_periods=min_periods)
        out[f"pm25_roll_mean_{window}"] = rolled.mean()
        out[f"pm25_roll_std_{window}"] = rolled.std()
    out["pm25_same_hour_7day"] = same_hour_average(values.to_numpy(dtype=float), days=7, min_count=5)
    return out


def build_origin_table(
    cleaned: pd.DataFrame,
    weather: pd.DataFrame,
    fires: pd.DataFrame,
    stations: pd.DataFrame,
    rules: dict,
) -> pd.DataFrame:
    cleaned = cleaned.copy()
    cleaned["timestamp_ist"] = pd.to_datetime(cleaned["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    weather = weather.copy()
    weather["timestamp_ist"] = pd.to_datetime(weather["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")

    wide = cleaned.pivot(index="timestamp_ist", columns="station_id", values="pm25_filled").sort_index()
    neighbour_mean = wide.apply(lambda row: row.mean(), axis=1)
    nearest = nearest_station_map(stations)
    fire_hourly = hourly_fire_features(fires, wide.index, rules)

    pieces = []
    for station_id, group in cleaned.groupby("station_id", sort=True):
        station = add_pm25_features(group, rules)
        station_weather = weather[weather["station_id"] == station_id].drop(columns=["station_id"])
        station = station.merge(station_weather, on="timestamp_ist", how="left")
        others = [column for column in wide.columns if column != station_id]
        station["neighbour_pm25_mean"] = wide[others].mean(axis=1).reindex(station["timestamp_ist"]).to_numpy()
        station["neighbour_pm25_nearest"] = wide[nearest[station_id]].reindex(station["timestamp_ist"]).to_numpy()
        station = station.merge(fire_hourly, left_on="timestamp_ist", right_index=True, how="left")
        pieces.append(station)
    origin = pd.concat(pieces, ignore_index=True)

    origin["wx_temp"] = origin["temperature_2m"]
    origin["wx_rh"] = origin["relative_humidity_2m"]
    origin["wx_rain"] = origin["rain"]
    origin["wx_precip"] = origin["precipitation"]
    origin["wx_wind_speed"] = origin["wind_speed_10m"]
    origin["wx_wind_dir"] = origin["wind_direction_10m"]
    origin["wx_gust"] = origin["wind_gusts_10m"]
    origin["wx_pressure"] = origin["surface_pressure"]
    origin["wx_cloud"] = origin["cloud_cover"]
    origin["wx_wind_u"], origin["wx_wind_v"] = wind_components(origin["wx_wind_speed"], origin["wx_wind_dir"])
    origin = origin.sort_values(["station_id", "timestamp_ist"])
    origin["wx_rain_24h"] = origin.groupby("station_id")["wx_rain"].transform(
        lambda series: series.rolling(24, min_periods=12).sum()
    )
    origin["wx_wind_speed_mean_24h"] = origin.groupby("station_id")["wx_wind_speed"].transform(
        lambda series: series.rolling(24, min_periods=12).mean()
    )

    stamps = origin["timestamp_ist"]
    origin["hour_sin"], origin["hour_cos"] = cyclic(stamps.dt.hour, 24)
    origin["dow_sin"], origin["dow_cos"] = cyclic(stamps.dt.dayofweek, 7)
    origin["doy_sin"], origin["doy_cos"] = cyclic(stamps.dt.dayofyear, 366)
    origin["is_weekend"] = stamps.dt.dayofweek.isin([5, 6]).astype(int)
    origin["origin_diwali_window"] = diwali_window_flag(stamps, int(rules["diwali_window_days"]))
    direction = origin["wx_wind_dir"] % 360.0
    origin["upwind_nw"] = (
        (direction >= float(rules["upwind_direction_min"])) & (direction <= float(rules["upwind_direction_max"]))
    ).astype(int)
    for window in rules["fire_windows_hours"]:
        origin[f"upwind_fire_count_{window}h"] = origin["upwind_nw"] * (
            origin[f"fire_punjab_count_{window}h"] + origin[f"fire_haryana_count_{window}h"]
        )
        origin[f"upwind_fire_frp_{window}h"] = origin["upwind_nw"] * (
            origin[f"fire_punjab_frp_{window}h"] + origin[f"fire_haryana_frp_{window}h"]
        )
    complete_through = pd.Timestamp(rules["fire_complete_through"], tz="Asia/Kolkata") + pd.Timedelta(hours=23)
    origin["fire_year_complete"] = (stamps <= complete_through).astype(int)
    origin["neighbour_city_mean_check"] = neighbour_mean.reindex(origin["timestamp_ist"]).to_numpy()
    return origin.drop(columns=["neighbour_city_mean_check"])


FORECAST_RENAME = {
    "temperature_2m": "fc_temp",
    "relative_humidity_2m": "fc_rh",
    "precipitation": "fc_precip",
    "rain": "fc_rain",
    "wind_speed_10m": "fc_wind_speed",
    "wind_direction_10m": "fc_wind_dir",
    "wind_gusts_10m": "fc_gust",
    "surface_pressure": "fc_pressure",
    "cloud_cover": "fc_cloud",
}


def attach_horizon(
    origin: pd.DataFrame,
    previous_runs: dict[str, pd.DataFrame],
    horizon: int,
    rules: dict,
) -> pd.DataFrame:
    lead = horizon // 24
    frame = origin.copy()
    frame["horizon_hours"] = horizon
    frame["origin_ist"] = frame["timestamp_ist"]
    frame["target_ist"] = frame["origin_ist"] + pd.Timedelta(hours=horizon)
    target_lookup = frame[["station_id", "timestamp_ist", "pm25_clean"]].rename(
        columns={"timestamp_ist": "target_ist", "pm25_clean": "target_pm25"}
    )
    frame = frame.merge(target_lookup, on=["station_id", "target_ist"], how="left")
    frame["target_month"] = frame["target_ist"].dt.month
    frame["target_season"] = frame["target_month"].map(SEASON_BY_MONTH)
    frame["target_diwali_window"] = diwali_window_flag(frame["target_ist"], int(rules["diwali_window_days"]))

    forecast_pieces = []
    for station_id, station_runs in previous_runs.items():
        if station_runs.empty:
            continue
        piece = pd.DataFrame({"timestamp_ist": station_runs["timestamp_ist"]})
        piece["station_id"] = station_id
        for source, dest in FORECAST_RENAME.items():
            column = f"{source}_previous_day{lead}"
            piece[dest] = station_runs[column] if column in station_runs.columns else np.nan
        forecast_pieces.append(piece)
    if forecast_pieces:
        forecasts = pd.concat(forecast_pieces, ignore_index=True)
        forecasts["fc_wind_u"], forecasts["fc_wind_v"] = wind_components(
            forecasts["fc_wind_speed"], forecasts["fc_wind_dir"]
        )
        frame = frame.merge(
            forecasts,
            left_on=["station_id", "target_ist"],
            right_on=["station_id", "timestamp_ist"],
            how="left",
            suffixes=("", "_forecast"),
        )
    else:
        for dest in list(FORECAST_RENAME.values()) + ["fc_wind_u", "fc_wind_v"]:
            frame[dest] = np.nan
    return frame


FEATURE_COLUMNS = [
    "pm25_lag_0",
    "pm25_lag_1",
    "pm25_lag_3",
    "pm25_lag_6",
    "pm25_lag_12",
    "pm25_lag_24",
    "pm25_lag_48",
    "pm25_lag_72",
    "pm25_lag_168",
    "pm25_roll_mean_24",
    "pm25_roll_std_24",
    "pm25_roll_mean_72",
    "pm25_roll_std_72",
    "pm25_roll_mean_168",
    "pm25_roll_std_168",
    "pm25_same_hour_7day",
    "neighbour_pm25_mean",
    "neighbour_pm25_nearest",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "origin_diwali_window",
    "target_month",
    "target_diwali_window",
    "wx_temp",
    "wx_rh",
    "wx_rain",
    "wx_precip",
    "wx_wind_speed",
    "wx_wind_dir",
    "wx_gust",
    "wx_pressure",
    "wx_cloud",
    "wx_wind_u",
    "wx_wind_v",
    "wx_rain_24h",
    "wx_wind_speed_mean_24h",
    "fc_temp",
    "fc_rh",
    "fc_precip",
    "fc_rain",
    "fc_wind_speed",
    "fc_wind_dir",
    "fc_gust",
    "fc_pressure",
    "fc_cloud",
    "fc_wind_u",
    "fc_wind_v",
    "fire_punjab_count_24h",
    "fire_punjab_frp_24h",
    "fire_haryana_count_24h",
    "fire_haryana_frp_24h",
    "fire_punjab_count_72h",
    "fire_punjab_frp_72h",
    "fire_haryana_count_72h",
    "fire_haryana_frp_72h",
    "upwind_nw",
    "upwind_fire_count_24h",
    "upwind_fire_frp_24h",
    "upwind_fire_count_72h",
    "upwind_fire_frp_72h",
    "fire_year_complete",
]
