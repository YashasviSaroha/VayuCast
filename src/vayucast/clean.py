"""Flag bad PM2.5 hours and fill only short gaps from past values."""

from __future__ import annotations

import pandas as pd


FLAG_COLUMNS = ("flag_negative", "flag_zero", "flag_impossible", "flag_stuck")


def hourly_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    start = pd.Timestamp(start).tz_convert("Asia/Kolkata")
    end = pd.Timestamp(end).tz_convert("Asia/Kolkata")
    return pd.date_range(start, end, freq="h")


def reindex_station(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Put one station on a closed hourly IST index. Missing hours stay missing."""
    work = frame.copy()
    work["timestamp_ist"] = pd.to_datetime(work["timestamp_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    work = work.sort_values("timestamp_ist").drop_duplicates("timestamp_ist", keep="last")
    indexed = work.set_index("timestamp_ist").reindex(hourly_index(start, end))
    indexed.index.name = "timestamp_ist"
    return indexed.reset_index()


def stuck_mask(values: pd.Series, min_hours: int) -> pd.Series:
    """True for every hour in an exact-repeat run of at least min_hours."""
    mask = pd.Series(False, index=values.index)
    if min_hours < 2 or values.empty:
        return mask
    run_start = 0
    previous = values.iloc[0]
    for position in range(1, len(values) + 1):
        current = values.iloc[position] if position < len(values) else object()
        same = (
            position < len(values)
            and pd.notna(previous)
            and pd.notna(current)
            and current == previous
        )
        if same:
            continue
        run_length = position - run_start
        if pd.notna(previous) and run_length >= min_hours:
            mask.iloc[run_start:position] = True
        run_start = position
        previous = current
    return mask


def flag_station(frame: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Add quality flags. Raw PM2.5 is left unchanged."""
    out = frame.copy()
    raw = pd.to_numeric(out["pm25"], errors="coerce")
    out["pm25_raw"] = raw
    out["flag_negative"] = raw.lt(float(rules["negative_below"]))
    out["flag_zero"] = raw.eq(0.0) if rules.get("invalid_zero", True) else False
    out["flag_impossible"] = raw.gt(float(rules["impossible_above"])) | raw.isin([float("inf"), float("-inf")])
    usable = raw.mask(out["flag_negative"] | out["flag_zero"] | out["flag_impossible"])
    out["flag_stuck"] = stuck_mask(usable, int(rules["stuck_hours"]))
    flagged = out["flag_negative"] | out["flag_zero"] | out["flag_impossible"] | out["flag_stuck"]
    out["pm25_clean"] = raw.mask(flagged)
    return out


def fill_short_gaps(values: pd.Series, max_gap_hours: int) -> tuple[pd.Series, pd.Series]:
    """Forward-fill gaps of at most max_gap_hours using only the previous valid value."""
    filled = values.copy()
    was_filled = pd.Series(False, index=values.index)
    if max_gap_hours < 1:
        return filled, was_filled

    missing = values.isna().to_numpy()
    start = None
    for position, is_missing in enumerate(missing.tolist() + [False]):
        if is_missing and start is None:
            start = position
            continue
        if is_missing or start is None:
            continue
        gap_length = position - start
        previous = start - 1
        if gap_length <= max_gap_hours and previous >= 0 and pd.notna(values.iloc[previous]):
            filled.iloc[start:position] = values.iloc[previous]
            was_filled.iloc[start:position] = True
        start = None
    return filled, was_filled


def clean_station(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, rules: dict) -> pd.DataFrame:
    """Reindex, flag, and fill one station without using future values."""
    hourly = reindex_station(frame, start, end)
    flagged = flag_station(hourly, rules)
    filled, was_filled = fill_short_gaps(flagged["pm25_clean"], int(rules["short_gap_hours"]))
    flagged["pm25_filled"] = filled
    flagged["filled"] = was_filled
    return flagged


def clean_all_stations(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, rules: dict) -> pd.DataFrame:
    pieces = []
    for station_id, group in frame.groupby("station_id", sort=True):
        cleaned = clean_station(group.drop(columns=["station_id"]), start, end, rules)
        cleaned.insert(0, "station_id", station_id)
        pieces.append(cleaned)
    return pd.concat(pieces, ignore_index=True)


def cleaning_summary(cleaned: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for station_id, group in cleaned.groupby("station_id", sort=True):
        rows.append(
            {
                "station_id": station_id,
                "hours": int(len(group)),
                "raw_present": int(group["pm25_raw"].notna().sum()),
                "flag_negative": int(group["flag_negative"].sum()),
                "flag_zero": int(group["flag_zero"].sum()),
                "flag_impossible": int(group["flag_impossible"].sum()),
                "flag_stuck": int(group["flag_stuck"].sum()),
                "clean_present": int(group["pm25_clean"].notna().sum()),
                "filled_hours": int(group["filled"].sum()),
                "filled_present": int(group["pm25_filled"].notna().sum()),
                "remaining_missing": int(group["pm25_filled"].isna().sum()),
            }
        )
    return pd.DataFrame(rows)
