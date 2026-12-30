import numpy as np
import pandas as pd

from vayucast.features import add_pm25_features, hourly_fire_features, wind_components


RULES = {
    "pm25_lags_hours": [0, 1, 24],
    "rolling_windows_hours": [3],
    "rolling_min_fraction": 0.5,
    "vegetation_fire_type": 0,
    "exclude_low_confidence": True,
    "fire_regions": {"punjab": {"west": 74.0, "south": 30.0, "east": 76.0, "north": 32.0}},
    "fire_windows_hours": [2],
}


def test_lags_and_rolling_do_not_use_future_pm25():
    start = pd.Timestamp("2024-11-01 00:00", tz="Asia/Kolkata")
    stamps = pd.date_range(start, periods=6, freq="h")
    station = pd.DataFrame({"timestamp_ist": stamps, "pm25_filled": [10.0, 20.0, 30.0, 40.0, 50.0, 999.0]})
    featured = add_pm25_features(station, RULES)
    assert featured.loc[4, "pm25_lag_0"] == 50.0
    assert featured.loc[4, "pm25_lag_1"] == 40.0
    assert featured.loc[4, "pm25_roll_mean_3"] == 40.0
    assert featured.loc[4, "pm25_roll_mean_3"] != 999.0


def test_fire_window_ignores_later_detections():
    index = pd.date_range("2024-11-01 00:00", periods=4, freq="h", tz="Asia/Kolkata")
    fires = pd.DataFrame(
        {
            "timestamp_ist": [index[1], index[3]],
            "latitude": [31.0, 31.0],
            "longitude": [75.0, 75.0],
            "type": [0, 0],
            "confidence": ["n", "n"],
            "frp": [5.0, 50.0],
        }
    )
    hourly = hourly_fire_features(fires, index, RULES)
    assert hourly.loc[index[1], "fire_punjab_count_2h"] == 1
    assert hourly.loc[index[2], "fire_punjab_count_2h"] == 1
    assert hourly.loc[index[2], "fire_punjab_frp_2h"] == 5.0
    assert hourly.loc[index[3], "fire_punjab_frp_2h"] == 50.0

    later = pd.DataFrame(
        {
            "timestamp_ist": [index[1] + pd.Timedelta(minutes=30)],
            "latitude": [31.0],
            "longitude": [75.0],
            "type": [0],
            "confidence": ["n"],
            "frp": [9.0],
        }
    )
    delayed = hourly_fire_features(later, index, RULES)
    assert delayed.loc[index[1], "fire_punjab_count_2h"] == 0
    assert delayed.loc[index[2], "fire_punjab_count_2h"] == 1


def test_wind_components_use_from_direction():
    speed = pd.Series([10.0])
    direction = pd.Series([0.0])
    u_wind, v_wind = wind_components(speed, direction)
    assert abs(float(u_wind.iloc[0])) < 1e-9
    assert abs(float(v_wind.iloc[0]) + 10.0) < 1e-9
    assert np.isfinite(u_wind.iloc[0])
