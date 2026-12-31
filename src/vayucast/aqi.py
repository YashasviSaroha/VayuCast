"""CPCB PM2.5 concentration bands used by the dashboard."""

from __future__ import annotations

# Breakpoints from the CPCB National AQI report. Severe is 250+ µg/m³.
PM25_BANDS = (
    (30.0, "Good"),
    (60.0, "Satisfactory"),
    (90.0, "Moderate"),
    (120.0, "Poor"),
    (250.0, "Very Poor"),
)


def pm25_band(value: float | None) -> str | None:
    if value is None:
        return None
    number = float(value)
    if number != number:
        return None
    for limit, name in PM25_BANDS:
        if number <= limit:
            return name
    return "Severe"


def is_stale(latest_timestamp, now, stale_hours: int) -> bool:
    if latest_timestamp is None:
        return True
    age_hours = (now - latest_timestamp).total_seconds() / 3600.0
    return age_hours > float(stale_hours)
