"""Clean hourly PM2.5 and write Phase 2 descriptive reports."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.clean import clean_all_stations, cleaning_summary  # noqa: E402
from vayucast.eda import (  # noqa: E402
    add_calendar,
    city_hourly_mean,
    daily_vegetation_fires,
    diwali_table,
    fire_pm25_table,
    fire_summary,
    pattern_table,
    rain_table,
    station_weather_pairs,
    wind_direction_table,
    wind_speed_table,
)
from vayucast.weather import load_all_weather  # noqa: E402


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_bar(table: pd.DataFrame, x: str, y: str, title: str, ylabel: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(table[x].astype(str), table[y], color="#3b6ea5")
    axis.set_title(title)
    axis.set_xlabel(x)
    axis.set_ylabel(ylabel)
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    rules = load_yaml(ROOT / "config" / "cleaning.yaml")
    np.random.seed(int(rules["seed"]))
    start = pd.Timestamp(rules["start"], tz=rules["timezone"])
    end = pd.Timestamp(rules["end"], tz=rules["timezone"])

    raw = pd.read_csv(ROOT / "data" / "interim" / "pm25_hourly_ist.csv")
    cleaned = clean_all_stations(raw, start, end, rules)
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed / "pm25_hourly_clean.csv", index=False)

    reports = ROOT / "reports"
    figures = reports / "phase2"
    figures.mkdir(parents=True, exist_ok=True)

    summary = cleaning_summary(cleaned)
    summary.to_csv(reports / "phase2_cleaning_summary.csv", index=False)

    calendar = add_calendar(cleaned)
    hourly = pattern_table(calendar, "hour")
    weekday = pattern_table(calendar, "weekday_num")
    weekday["weekday"] = weekday["weekday_num"].map(
        {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"}
    )
    monthly = pattern_table(calendar, "month")
    seasonal = pattern_table(calendar, "season")
    hourly.to_csv(reports / "phase2_hourly_pattern.csv", index=False)
    weekday.to_csv(reports / "phase2_weekday_pattern.csv", index=False)
    monthly.to_csv(reports / "phase2_monthly_pattern.csv", index=False)
    seasonal.to_csv(reports / "phase2_seasonal_pattern.csv", index=False)

    diwali = diwali_table(cleaned)
    diwali.to_csv(reports / "phase2_diwali_check.csv", index=False)

    stations = sorted(cleaned["station_id"].unique())
    weather = load_all_weather(ROOT / "data" / "raw" / "openmeteo", stations, range(2019, 2027))
    weather = weather[(weather["timestamp_ist"] >= start) & (weather["timestamp_ist"] <= end)]
    weather.to_csv(processed / "weather_hourly_ist.csv", index=False)
    pairs = station_weather_pairs(cleaned, weather)
    rain = rain_table(pairs)
    wind_speed = wind_speed_table(pairs)
    wind_direction = wind_direction_table(pairs)
    rain.to_csv(reports / "phase2_rain.csv", index=False)
    wind_speed.to_csv(reports / "phase2_wind_speed.csv", index=False)
    wind_direction.to_csv(reports / "phase2_wind_direction.csv", index=False)

    fires = pd.read_csv(ROOT / "data" / "interim" / "firms_punjab_haryana_delhi_ist.csv", low_memory=False)
    daily_fires = daily_vegetation_fires(
        fires,
        rules["fire_start"],
        rules["fire_end"],
        bool(rules["exclude_low_confidence"]),
    )
    daily_fires.to_csv(processed / "fires_daily_vegetation.csv", index=False)
    city = city_hourly_mean(cleaned, int(rules["min_stations_for_city_mean"]))
    joined = fire_pm25_table(city, daily_fires)
    fire_stats = fire_summary(joined)
    fire_stats.to_csv(reports / "phase2_fire_pm25.csv", index=False)
    monthly_fires = daily_fires.copy()
    monthly_fires["month"] = pd.to_datetime(monthly_fires["date"]).dt.month
    fire_month = (
        monthly_fires.groupby("month", sort=True)
        .agg(days=("date", "count"), mean_fire_count=("fire_count", "mean"), mean_fire_frp=("fire_frp", "mean"))
        .reset_index()
    )
    fire_month["mean_fire_count"] = fire_month["mean_fire_count"].round(2)
    fire_month["mean_fire_frp"] = fire_month["mean_fire_frp"].round(2)
    fire_month.to_csv(reports / "phase2_fire_monthly.csv", index=False)

    save_bar(hourly, "hour", "mean", "Mean cleaned PM2.5 by IST hour", "PM2.5 (µg/m³)", figures / "hourly_pattern.png")
    save_bar(monthly, "month", "mean", "Mean cleaned PM2.5 by month", "PM2.5 (µg/m³)", figures / "monthly_pattern.png")
    weekday_plot = weekday.copy()
    save_bar(
        weekday_plot,
        "weekday",
        "mean",
        "Mean cleaned PM2.5 by weekday",
        "PM2.5 (µg/m³)",
        figures / "weekday_pattern.png",
    )
    save_bar(rain, "rain_class", "mean", "Mean cleaned PM2.5 in dry and rainy hours", "PM2.5 (µg/m³)", figures / "rain.png")
    save_bar(
        wind_speed,
        "wind_speed_bin",
        "mean",
        "Mean cleaned PM2.5 by wind speed (km/h)",
        "PM2.5 (µg/m³)",
        figures / "wind_speed.png",
    )
    save_bar(
        wind_direction,
        "wind_from",
        "mean",
        "Mean cleaned PM2.5 by wind direction",
        "PM2.5 (µg/m³)",
        figures / "wind_direction.png",
    )
    save_bar(
        fire_month,
        "month",
        "mean_fire_frp",
        "Mean daily vegetation-fire FRP, 2019-2025",
        "FRP",
        figures / "fire_monthly.png",
    )

    print(summary.to_string(index=False))
    print("clean max", cleaned["pm25_clean"].max())
    print(diwali.to_string(index=False))
    print(hourly.to_string(index=False))
    print(seasonal.to_string(index=False))
    print(rain.to_string(index=False))
    print(wind_speed.to_string(index=False))
    print(wind_direction.to_string(index=False))
    print(fire_stats.to_string(index=False))
    print("Phase 2 finished")


if __name__ == "__main__":
    main()
