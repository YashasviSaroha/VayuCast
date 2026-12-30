from datetime import datetime, timedelta, timezone

from vayucast.data.coverage import station_coverage
from vayucast.data.timezone import cpcb_timestamp_to_ist, firms_timestamp_to_ist
import pandas as pd


def test_cpcb_timestamp_is_labelled_ist():
    stamp = cpcb_timestamp_to_ist("2024-01-01 00:00:00")
    assert stamp.utcoffset() == timedelta(hours=5, minutes=30)
    assert stamp.hour == 0


def test_firms_utc_time_converts_to_ist():
    stamp = firms_timestamp_to_ist("2024-01-01", "1830")
    assert stamp.isoformat() == "2024-01-02T00:00:00+05:30"


def test_coverage_counts_missing_hours_without_filling():
    start = pd.Timestamp("2024-01-01 00:00", tz="Asia/Kolkata")
    end = pd.Timestamp("2024-01-01 02:00", tz="Asia/Kolkata")
    frame = pd.DataFrame(
        {
            "timestamp_ist": [start, end],
            "pm25": [40.0, None],
        }
    )
    stats = station_coverage(frame, start, end)
    assert stats["expected_hours"] == 3
    assert stats["present_hours"] == 1
    assert stats["missing_hours"] == 2
