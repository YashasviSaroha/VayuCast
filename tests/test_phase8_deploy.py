from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from vayucast.aqi import is_stale, pm25_band
from vayucast.forecast import latest_origin
from vayucast.uncertainty import adjust_interval


IST = ZoneInfo("Asia/Kolkata")


def test_pm25_bands_follow_cpcb_breakpoints():
    assert pm25_band(30) == "Good"
    assert pm25_band(31) == "Satisfactory"
    assert pm25_band(90) == "Moderate"
    assert pm25_band(120) == "Poor"
    assert pm25_band(250) == "Very Poor"
    assert pm25_band(251) == "Severe"


def test_stale_warning_uses_the_configured_age():
    now = datetime(2026, 12, 31, 12, 0, tzinfo=IST)
    fresh = now - timedelta(hours=2)
    old = now - timedelta(hours=4)
    assert is_stale(fresh, now, 3) is False
    assert is_stale(old, now, 3) is True
    assert is_stale(None, now, 3) is True


def test_latest_origin_needs_several_stations():
    early = pd.Timestamp("2026-12-31 10:00", tz=IST)
    late = pd.Timestamp("2026-12-31 11:00", tz=IST)
    stations = ["site_103", "site_105", "site_108", "site_109", "site_113", "site_114"]
    cleaned = pd.DataFrame(
        {
            "timestamp_ist": [early] * 6 + [late],
            "station_id": stations + ["site_103"],
            "pm25_filled": [80.0, 90.0, 70.0, 60.0, 85.0, 75.0, 95.0],
        }
    )
    assert latest_origin(cleaned) == early


def test_adjusted_range_stays_ordered():
    lower, upper = adjust_interval(np.array([40.0]), np.array([80.0]), 0.704)
    assert lower[0] < upper[0]
    assert lower[0] == 39.296
    assert upper[0] == 80.704
