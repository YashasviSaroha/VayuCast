import pandas as pd

from vayucast.clean import clean_station, fill_short_gaps, stuck_mask


RULES = {
    "negative_below": 0.0,
    "invalid_zero": True,
    "impossible_above": 1000.0,
    "stuck_hours": 12,
    "short_gap_hours": 3,
}


def _hours(values):
    start = pd.Timestamp("2024-11-01 00:00", tz="Asia/Kolkata")
    stamps = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({"timestamp_ist": stamps, "pm25": values})


def test_negative_zero_and_above_1000_are_flagged():
    frame = _hours([-1.0, 0.0, 40.0, 1000.1, 998.9])
    cleaned = clean_station(frame, frame["timestamp_ist"].iloc[0], frame["timestamp_ist"].iloc[-1], RULES)
    assert bool(cleaned.loc[0, "flag_negative"])
    assert bool(cleaned.loc[1, "flag_zero"])
    assert bool(cleaned.loc[3, "flag_impossible"])
    assert pd.isna(cleaned.loc[0, "pm25_clean"])
    assert pd.isna(cleaned.loc[1, "pm25_clean"])
    assert pd.isna(cleaned.loc[3, "pm25_clean"])
    assert cleaned.loc[4, "pm25_clean"] == 998.9


def test_diwali_spike_is_kept():
    frame = _hours([180.0, 420.0, 910.0, 880.0, 500.0])
    cleaned = clean_station(frame, frame["timestamp_ist"].iloc[0], frame["timestamp_ist"].iloc[-1], RULES)
    assert cleaned["pm25_clean"].tolist() == [180.0, 420.0, 910.0, 880.0, 500.0]
    assert not cleaned["flag_stuck"].any()


def test_stuck_run_of_12_hours_is_flagged_and_11_is_kept():
    kept = pd.Series([50.0] * 11 + [51.0])
    flagged = pd.Series([50.0] * 12 + [51.0])
    assert not stuck_mask(kept, 12).any()
    assert stuck_mask(flagged, 12).iloc[:12].all()
    assert not bool(stuck_mask(flagged, 12).iloc[12])


def test_short_gap_fills_from_the_past_only():
    values = pd.Series([10.0, None, None, None, 40.0, None, None, None, None, 70.0, None])
    filled, was_filled = fill_short_gaps(values, 3)
    assert filled.iloc[1:4].tolist() == [10.0, 10.0, 10.0]
    assert filled.iloc[5:9].isna().all()
    assert filled.iloc[10] == 70.0
    assert was_filled.iloc[1:4].all()
    assert not was_filled.iloc[5:9].any()
    assert bool(was_filled.iloc[10])


def test_fill_does_not_use_a_later_value():
    values = pd.Series([None, None, 25.0])
    filled, was_filled = fill_short_gaps(values, 3)
    assert filled.isna().iloc[:2].all()
    assert not was_filled.any()
