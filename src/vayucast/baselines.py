"""Leakage-safe baseline forecasts that use only values available at the origin."""

from __future__ import annotations

import numpy as np
import pandas as pd


def persistence_forecast(values: np.ndarray) -> np.ndarray:
    """Forecast every horizon with the cleaned value at the origin hour."""
    return values.astype(float).copy()


def same_hour_average(
    values: np.ndarray,
    days: int = 7,
    min_count: int = 5,
) -> np.ndarray:
    """Mean of the origin hour and the same clock hour on the previous days-1 days.

    For 24, 48 and 72 hour horizons the target hour matches the origin hour.
    Only timestamps at or before the origin are used.
    """
    series = values.astype(float)
    stacked = []
    for day in range(days):
        lag = 24 * day
        shifted = np.full(series.shape, np.nan)
        if lag == 0:
            shifted[:] = series
        elif lag < len(series):
            shifted[lag:] = series[:-lag]
        stacked.append(shifted)
    block = np.vstack(stacked)
    counts = np.sum(~np.isnan(block), axis=0)
    totals = np.nansum(block, axis=0)
    average = np.full(series.shape, np.nan)
    usable = counts >= min_count
    average[usable] = totals[usable] / counts[usable]
    return average


def station_forecast_frame(
    station: pd.DataFrame,
    horizons: list[int],
    days: int,
    min_count: int,
) -> pd.DataFrame:
    """Build origin-level baseline forecasts and future targets for one station."""
    work = station.sort_values("timestamp_ist").reset_index(drop=True)
    values = work["pm25_clean"].to_numpy(dtype=float)
    persistence = persistence_forecast(values)
    seasonal = same_hour_average(values, days=days, min_count=min_count)
    rows = []
    stamps = work["timestamp_ist"]
    for horizon in horizons:
        target = np.full(values.shape, np.nan)
        if horizon < len(values):
            target[:-horizon] = values[horizon:]
        target_time = stamps + pd.Timedelta(hours=horizon)
        rows.append(
            pd.DataFrame(
                {
                    "station_id": work["station_id"].to_numpy(),
                    "origin_ist": stamps.to_numpy(),
                    "target_ist": target_time.to_numpy(),
                    "horizon_hours": horizon,
                    "target_pm25": target,
                    "persistence": persistence,
                    "same_hour_7day": seasonal,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def build_forecasts(
    cleaned: pd.DataFrame,
    horizons: list[int],
    days: int,
    min_count: int,
) -> pd.DataFrame:
    pieces = []
    for _, station in cleaned.groupby("station_id", sort=True):
        pieces.append(station_forecast_frame(station, horizons, days, min_count))
    return pd.concat(pieces, ignore_index=True)


def development_mask(
    forecasts: pd.DataFrame,
    origin_start: pd.Timestamp,
    origin_end: pd.Timestamp,
    test_start: pd.Timestamp,
) -> pd.Series:
    """Keep development origins whose target is still before the final test year."""
    origin = pd.to_datetime(forecasts["origin_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    target = pd.to_datetime(forecasts["target_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    return (origin >= origin_start) & (origin <= origin_end) & (target < test_start)
