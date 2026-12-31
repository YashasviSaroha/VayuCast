"""Public Streamlit dashboard for Delhi PM2.5 forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data" / "live"
STATIONS = json.loads((ROOT / "config" / "stations.json").read_text(encoding="utf-8"))


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


st.set_page_config(page_title="VayuCast", layout="wide")
st.title("VayuCast")
st.caption("Delhi PM2.5 forecasts for 24, 48 and 72 hours ahead.")

status_path = LIVE / "status.json"
forecasts = load_csv(LIVE / "latest_forecasts.csv")
history = load_csv(LIVE / "forecast_history.csv")
actuals = load_csv(LIVE / "latest_actuals.csv")

if not status_path.exists() or forecasts.empty:
    st.warning("No forecast file is available yet. Run the forecast job first.")
    st.stop()

status = json.loads(status_path.read_text(encoding="utf-8"))
if status.get("stale"):
    st.error(
        f"Data is stale. Latest cleaned PM2.5 hour is {status.get('latest_pm25_ist')}. "
        "The forecast may be out of date."
    )
else:
    st.success(f"Latest cleaned PM2.5 hour: {status.get('latest_pm25_ist')}")

st.write(f"Forecast origin: {status.get('origin_ist')}")
st.write(f"Generated at: {status.get('generated_at')}")

station_table = pd.DataFrame(STATIONS)[["station_id", "station_name", "latitude", "longitude"]]
latest = forecasts[forecasts["horizon_hours"] == 24][["station_id", "latest_pm25", "pm25_forecast", "aqi_band"]]
mapped = station_table.merge(latest, on="station_id", how="left")
st.subheader("Station map")
st.map(mapped.rename(columns={"latitude": "lat", "longitude": "lon"}), zoom=10)
st.dataframe(
    mapped[["station_name", "latest_pm25", "pm25_forecast", "aqi_band"]].rename(
        columns={
            "station_name": "Station",
            "latest_pm25": "Latest PM2.5",
            "pm25_forecast": "24h forecast",
            "aqi_band": "AQI band",
        }
    ),
    hide_index=True,
)

station_name = st.selectbox("Station", [row["station_name"].strip() for row in STATIONS])
station_id = next(row["station_id"] for row in STATIONS if row["station_name"].strip() == station_name)
station_forecast = forecasts[forecasts["station_id"] == station_id].sort_values("horizon_hours")
st.subheader("72-hour forecast with ranges")
st.dataframe(
    station_forecast[
        ["horizon_hours", "target_ist", "pm25_forecast", "pm25_low", "pm25_high", "aqi_band"]
    ].rename(
        columns={
            "horizon_hours": "Horizon (hours)",
            "target_ist": "Target time",
            "pm25_forecast": "PM2.5 forecast",
            "pm25_low": "Low (10%)",
            "pm25_high": "High (90%)",
            "aqi_band": "AQI band",
        }
    ),
    hide_index=True,
)
st.caption("Ranges are the calibrated 80% interval. AQI bands use CPCB PM2.5 breakpoints on the hourly forecast.")
chart = station_forecast.set_index("horizon_hours")[["pm25_forecast", "pm25_low", "pm25_high"]]
st.line_chart(chart)

st.subheader("Past forecasts against actuals")
if history.empty or actuals.empty:
    st.info("Past forecasts will appear here after the target hour has an observed PM2.5 value.")
else:
    actuals = actuals.copy()
    actuals["timestamp_ist"] = pd.to_datetime(actuals["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    scored = history.copy()
    scored["target_ist"] = pd.to_datetime(scored["target_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    scored = scored.merge(
        actuals.rename(columns={"timestamp_ist": "target_ist", "pm25_clean": "actual_pm25"}),
        on=["station_id", "target_ist"],
        how="inner",
    )
    scored = scored[scored["station_id"] == station_id]
    if scored.empty:
        st.info("No forecast for this station has reached its target hour yet.")
    else:
        st.line_chart(scored.set_index("target_ist")[["pm25_forecast", "actual_pm25"]])
        st.dataframe(
            scored[["origin_ist", "target_ist", "horizon_hours", "pm25_forecast", "actual_pm25"]],
            hide_index=True,
        )
