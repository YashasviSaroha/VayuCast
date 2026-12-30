import numpy as np
import pandas as pd

from vayucast.baselines import development_mask, same_hour_average, station_forecast_frame
from vayucast.metrics import mae, skill_over_persistence


def test_same_hour_average_uses_only_origin_and_past_days():
    values = np.array([10.0] * 24 + [20.0] * 24 + [30.0] * 24 + [40.0] * 24 + [50.0] * 24 + [60.0] * 24 + [70.0] * 24 + [999.0] * 24)
    average = same_hour_average(values, days=7, min_count=5)
    # Origin is the first hour of day 7 (value 70). Future 999 must not enter.
    origin = 24 * 6
    assert average[origin] == np.mean([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
    assert average[origin] != 999.0


def test_persistence_and_target_alignment():
    start = pd.Timestamp("2024-01-01 00:00", tz="Asia/Kolkata")
    stamps = pd.date_range(start, periods=80, freq="h")
    station = pd.DataFrame(
        {
            "station_id": "site_test",
            "timestamp_ist": stamps,
            "pm25_clean": np.arange(80, dtype=float),
        }
    )
    forecasts = station_forecast_frame(station, [24], days=7, min_count=5)
    row = forecasts.iloc[30]
    assert row["persistence"] == 30.0
    assert row["target_pm25"] == 54.0
    assert row["target_ist"] == stamps[54]


def test_development_mask_excludes_targets_in_the_test_year():
    forecasts = pd.DataFrame(
        {
            "origin_ist": [
                pd.Timestamp("2025-12-28 23:00", tz="Asia/Kolkata"),
                pd.Timestamp("2025-12-30 00:00", tz="Asia/Kolkata"),
                pd.Timestamp("2026-01-01 00:00", tz="Asia/Kolkata"),
            ],
            "target_ist": [
                pd.Timestamp("2025-12-31 23:00", tz="Asia/Kolkata"),
                pd.Timestamp("2026-01-02 00:00", tz="Asia/Kolkata"),
                pd.Timestamp("2026-01-04 00:00", tz="Asia/Kolkata"),
            ],
        }
    )
    mask = development_mask(
        forecasts,
        pd.Timestamp("2020-01-01 00:00", tz="Asia/Kolkata"),
        pd.Timestamp("2025-12-28 23:00", tz="Asia/Kolkata"),
        pd.Timestamp("2026-01-01 00:00", tz="Asia/Kolkata"),
    )
    assert mask.tolist() == [True, False, False]


def test_skill_is_mae_improvement_over_persistence():
    assert abs(skill_over_persistence(8.0, 10.0) - 0.2) < 1e-12
    assert mae(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == 1.0
