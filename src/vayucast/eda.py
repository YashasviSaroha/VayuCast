"""Descriptive PM2.5 patterns. These tables are not forecast scores."""

from __future__ import annotations

import pandas as pd

SEASON_BY_MONTH = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "pre_monsoon",
    4: "pre_monsoon",
    5: "pre_monsoon",
    6: "monsoon",
    7: "monsoon",
    8: "monsoon",
    9: "monsoon",
    10: "post_monsoon",
    11: "post_monsoon",
}

DIWALI_DATES = (
    "2019-10-27",
    "2020-11-14",
    "2021-11-04",
    "2022-10-24",
    "2023-11-12",
    "2024-10-31",
    "2025-10-20",
    "2026-11-08",
)

WIND_FROM_SECTORS = (
    (0.0, 22.5, "N"),
    (22.5, 67.5, "NE"),
    (67.5, 112.5, "E"),
    (112.5, 157.5, "SE"),
    (157.5, 202.5, "S"),
    (202.5, 247.5, "SW"),
    (247.5, 292.5, "W"),
    (292.5, 337.5, "NW"),
    (337.5, 360.0, "N"),
)


def add_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    stamps = pd.to_datetime(out["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    out["timestamp_ist"] = stamps
    out["hour"] = stamps.dt.hour
    out["weekday"] = stamps.dt.day_name()
    out["weekday_num"] = stamps.dt.dayofweek
    out["month"] = stamps.dt.month
    out["year"] = stamps.dt.year
    out["date"] = stamps.dt.date
    out["season"] = out["month"].map(SEASON_BY_MONTH)
    return out


def city_hourly_mean(cleaned: pd.DataFrame, min_stations: int) -> pd.DataFrame:
    grouped = cleaned.groupby("timestamp_ist", sort=True)["pm25_clean"]
    city = grouped.agg(pm25_mean="mean", stations="count").reset_index()
    city.loc[city["stations"] < min_stations, "pm25_mean"] = pd.NA
    return add_calendar(city)


def pattern_table(frame: pd.DataFrame, key: str, value: str = "pm25_clean") -> pd.DataFrame:
    present = frame.dropna(subset=[value])
    table = (
        present.groupby(key, sort=True, observed=True)[value]
        .agg(hours="count", mean="mean", median="median", p90=lambda series: series.quantile(0.9))
        .reset_index()
    )
    for column in ("mean", "median", "p90"):
        table[column] = table[column].round(2)
    return table


def wind_sector(direction: pd.Series) -> pd.Series:
    labels = []
    for value in direction:
        if pd.isna(value):
            labels.append(pd.NA)
            continue
        wrapped = float(value) % 360.0
        label = "N"
        for start, end, name in WIND_FROM_SECTORS:
            if start <= wrapped < end:
                label = name
                break
        labels.append(label)
    return pd.Series(labels, index=direction.index, dtype="object")


def station_weather_pairs(cleaned: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    left = cleaned[["station_id", "timestamp_ist", "pm25_clean"]].copy()
    left["timestamp_ist"] = pd.to_datetime(left["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    right = weather.copy()
    right["timestamp_ist"] = pd.to_datetime(right["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    merged = left.merge(right, on=["station_id", "timestamp_ist"], how="left")
    return add_calendar(merged)


def rain_table(pairs: pd.DataFrame) -> pd.DataFrame:
    present = pairs.dropna(subset=["pm25_clean", "rain"]).copy()
    present["rain_class"] = present["rain"].gt(0).map({False: "dry", True: "rain"})
    return pattern_table(present, "rain_class")


def wind_speed_table(pairs: pd.DataFrame) -> pd.DataFrame:
    present = pairs.dropna(subset=["pm25_clean", "wind_speed_10m"]).copy()
    present["wind_speed_bin"] = pd.cut(
        present["wind_speed_10m"],
        bins=[-0.01, 5, 10, 15, 1000],
        labels=["0-5", "5-10", "10-15", "15+"],
    )
    table = pattern_table(present, "wind_speed_bin")
    table["wind_speed_bin"] = table["wind_speed_bin"].astype(str)
    return table


def wind_direction_table(pairs: pd.DataFrame) -> pd.DataFrame:
    present = pairs.dropna(subset=["pm25_clean", "wind_direction_10m"]).copy()
    present["wind_from"] = wind_sector(present["wind_direction_10m"])
    order = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    table = pattern_table(present, "wind_from")
    table["wind_from"] = pd.Categorical(table["wind_from"], order, ordered=True)
    return table.sort_values("wind_from").reset_index(drop=True)


def daily_vegetation_fires(fires: pd.DataFrame, start: str, end: str, exclude_low: bool) -> pd.DataFrame:
    work = fires.copy()
    work["timestamp_ist"] = pd.to_datetime(work["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    work = work[work["type"].eq(0)].copy()
    if exclude_low:
        confidence = work["confidence"].astype(str).str.lower()
        work = work[~confidence.isin(["l", "low"])]
    work["date"] = work["timestamp_ist"].dt.date
    daily = (
        work.groupby("date", sort=True)
        .agg(fire_count=("frp", "size"), fire_frp=("frp", "sum"))
        .reset_index()
    )
    calendar = pd.DataFrame({"date": pd.date_range(start, end, freq="D").date})
    daily = calendar.merge(daily, on="date", how="left")
    daily["fire_count"] = daily["fire_count"].fillna(0).astype(int)
    daily["fire_frp"] = daily["fire_frp"].fillna(0.0)
    return daily


def fire_pm25_table(city: pd.DataFrame, daily_fires: pd.DataFrame) -> pd.DataFrame:
    """Compare previous-day vegetation fire FRP with the next day's city PM2.5."""
    daily_pm = (
        city.dropna(subset=["pm25_mean"])
        .groupby("date", sort=True)["pm25_mean"]
        .mean()
        .rename("pm25_daily")
        .reset_index()
    )
    fires = daily_fires.copy()
    fires["date"] = pd.to_datetime(fires["date"]).dt.date
    fires["pm25_date"] = (pd.to_datetime(fires["date"]) + pd.Timedelta(days=1)).dt.date
    joined = fires.merge(daily_pm, left_on="pm25_date", right_on="date", how="inner", suffixes=("_fire", "_pm"))
    joined["month"] = pd.to_datetime(joined["pm25_date"]).dt.month
    joined["season_window"] = joined["month"].isin([10, 11]).map({True: "oct_nov", False: "other_months"})
    return joined


def fire_summary(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window, group in joined.groupby("season_window", sort=True):
        present = group.dropna(subset=["pm25_daily", "fire_frp"])
        high = present["fire_frp"] >= present["fire_frp"].quantile(0.75)
        low = present["fire_frp"] <= present["fire_frp"].quantile(0.25)
        rows.append(
            {
                "window": window,
                "days": int(len(present)),
                "pearson_prev_day_frp": round(float(present["fire_frp"].corr(present["pm25_daily"])), 3),
                "spearman_prev_day_frp": round(
                    float(present["fire_frp"].rank().corr(present["pm25_daily"].rank())), 3
                ),
                "pm25_when_frp_low_quartile": round(float(present.loc[low, "pm25_daily"].mean()), 2),
                "pm25_when_frp_high_quartile": round(float(present.loc[high, "pm25_daily"].mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def diwali_table(cleaned: pd.DataFrame) -> pd.DataFrame:
    work = add_calendar(cleaned)
    rows = []
    for date_text in DIWALI_DATES:
        start = pd.Timestamp(f"{date_text} 18:00", tz="Asia/Kolkata")
        end = start + pd.Timedelta(hours=12)
        window = work[(work["timestamp_ist"] >= start) & (work["timestamp_ist"] <= end)]
        month_hours = work[work["month"].isin([10, 11]) & (work["year"] == start.year)]
        rows.append(
            {
                "diwali": date_text,
                "raw_max": None if window["pm25_raw"].dropna().empty else round(float(window["pm25_raw"].max()), 2),
                "clean_max": None if window["pm25_clean"].dropna().empty else round(float(window["pm25_clean"].max()), 2),
                "clean_mean": None if window["pm25_clean"].dropna().empty else round(float(window["pm25_clean"].mean()), 2),
                "oct_nov_median": None
                if month_hours["pm25_clean"].dropna().empty
                else round(float(month_hours["pm25_clean"].median()), 2),
                "clean_hours": int(window["pm25_clean"].notna().sum()),
                "stuck_hours_removed": int(window["flag_stuck"].sum()),
            }
        )
    return pd.DataFrame(rows)
