"""Score persistence and same-hour 7-day baselines on the development window."""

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

from vayucast.baselines import build_forecasts, development_mask  # noqa: E402
from vayucast.metrics import summarise  # noqa: E402


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def stamp(value: str, timezone: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz=timezone)


def save_horizon_plot(overall: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(overall))
    width = 0.35
    axis.bar(x - width / 2, overall["persistence_mae"], width, label="Persistence", color="#3b6ea5")
    axis.bar(x + width / 2, overall["same_hour_7day_mae"], width, label="Same-hour 7-day", color="#c47b2b")
    axis.set_xticks(x)
    axis.set_xticklabels([f"{int(hour)}h" for hour in overall["horizon_hours"]])
    axis.set_ylabel("MAE (µg/m³)")
    axis.set_title("Development-window baseline MAE")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    split = load_yaml(ROOT / "config" / "split.yaml")
    np.random.seed(int(split["seed"]))
    timezone = split["timezone"]

    cleaned = pd.read_csv(ROOT / "data" / "processed" / "pm25_hourly_clean.csv")
    cleaned["timestamp_ist"] = pd.to_datetime(cleaned["timestamp_ist"], utc=True).dt.tz_convert(timezone)
    cleaned = cleaned[["station_id", "timestamp_ist", "pm25_clean"]]

    forecasts = build_forecasts(
        cleaned,
        list(split["horizons_hours"]),
        int(split["same_hour_days"]),
        int(split["same_hour_min_count"]),
    )
    mask = development_mask(
        forecasts,
        stamp(split["development_origin_start"], timezone),
        stamp(split["development_origin_end"], timezone),
        stamp(split["test_start"], timezone),
    )
    development = forecasts.loc[mask].copy()

    reports = ROOT / "reports"
    figures = reports / "phase3"
    figures.mkdir(parents=True, exist_ok=True)

    overall = summarise(development, ["horizon_hours"])
    by_season = summarise(development, ["horizon_hours", "season"])
    by_station = summarise(development, ["horizon_hours", "station_id"])
    by_station_season = summarise(development, ["horizon_hours", "station_id", "season"])
    overall.to_csv(reports / "phase3_overall.csv", index=False)
    by_season.to_csv(reports / "phase3_by_season.csv", index=False)
    by_station.to_csv(reports / "phase3_by_station.csv", index=False)
    by_station_season.to_csv(reports / "phase3_by_station_season.csv", index=False)
    save_horizon_plot(overall, figures / "baseline_mae.png")

    print("development rows", len(development))
    print("test rows held out", int((pd.to_datetime(forecasts["origin_ist"], utc=True).dt.tz_convert(timezone) >= stamp(split["test_start"], timezone)).sum()))
    print(overall.to_string(index=False))
    print(by_season.to_string(index=False))
    print("Phase 3 finished")


if __name__ == "__main__":
    main()
