"""Measure hourly PM2.5 coverage without filling or dropping values."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from vayucast.data.timezone import cpcb_timestamp_to_ist


def read_station_pm25(paths: list[Path]) -> pd.DataFrame:
    """Read raw CPCB hourly files and keep the original PM2.5 values."""
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if "Timestamp" not in frame.columns or "PM2.5 (µg/m³)" not in frame.columns:
            raise RuntimeError(f"Unexpected CPCB columns in {path}")
        piece = frame[["Timestamp", "PM2.5 (µg/m³)"]].copy()
        piece["timestamp_ist"] = piece["Timestamp"].map(cpcb_timestamp_to_ist)
        piece["pm25"] = pd.to_numeric(piece["PM2.5 (µg/m³)"], errors="coerce")
        frames.append(piece[["timestamp_ist", "pm25"]])
    if not frames:
        return pd.DataFrame(columns=["timestamp_ist", "pm25"])
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("timestamp_ist").drop_duplicates("timestamp_ist", keep="last")
    return combined


def station_coverage(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Count present and missing PM2.5 hours on a closed hourly index."""
    start = pd.Timestamp(start).tz_convert("Asia/Kolkata")
    end = pd.Timestamp(end).tz_convert("Asia/Kolkata")
    expected = pd.date_range(start, end, freq="h")
    if frame.empty:
        present = 0
        first = None
        last = None
    else:
        observed = frame.dropna(subset=["pm25"]).copy()
        observed["timestamp_ist"] = pd.to_datetime(observed["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
        present_index = pd.DatetimeIndex(observed["timestamp_ist"])
        present = int(present_index.isin(expected).sum())
        first = None if observed.empty else observed["timestamp_ist"].min()
        last = None if observed.empty else observed["timestamp_ist"].max()
    expected_hours = int(len(expected))
    missing = expected_hours - present
    return {
        "first_timestamp": None if first is None else first.isoformat(),
        "last_timestamp": None if last is None else last.isoformat(),
        "expected_hours": expected_hours,
        "present_hours": present,
        "missing_hours": missing,
        "missing_percent": round(100.0 * missing / expected_hours, 2) if expected_hours else None,
    }
