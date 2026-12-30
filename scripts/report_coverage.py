"""Report PM2.5 coverage and write timezone-standardised interim copies."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.data.coverage import read_station_pm25, station_coverage  # noqa: E402
from vayucast.data.timezone import firms_timestamp_to_ist  # noqa: E402


def main() -> None:
    config = yaml.safe_load((ROOT / "config" / "sources.yaml").read_text(encoding="utf-8"))
    raw_cpcb = ROOT / "data" / "raw" / "cpcb"
    stations = json.loads((raw_cpcb / "candidate_stations.json").read_text(encoding="utf-8"))
    start = pd.Timestamp("2019-01-01 00:00", tz=config["timezone"])

    rows = []
    frames = {}
    latest_ends = []
    for station in stations:
        paths = sorted((raw_cpcb / station["station_id"]).glob("*_1Hr.csv"))
        frame = read_station_pm25(paths)
        frames[station["station_id"]] = frame
        if not frame.empty and frame["pm25"].notna().any():
            latest_ends.append(frame.loc[frame["pm25"].notna(), "timestamp_ist"].max())
        rows.append({"station_id": station["station_id"], "station_name": station["station_name"], "files": len(paths)})

    if not latest_ends:
        raise RuntimeError("No CPCB PM2.5 values were loaded")
    common_end = max(latest_ends)

    report_rows = []
    for station, partial in zip(stations, rows):
        stats = station_coverage(frames[station["station_id"]], start, common_end)
        report_rows.append({**partial, **stats, "latitude": station["latitude"], "longitude": station["longitude"]})

    report = pd.DataFrame(report_rows).sort_values(
        ["missing_percent", "station_id"], ascending=[True, True]
    )
    chosen = report.head(int(config["station_count"])).copy()
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report.to_csv(reports / "phase1_coverage_candidates.csv", index=False)
    chosen.to_csv(reports / "phase1_coverage.csv", index=False)

    interim = ROOT / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    chosen_ids = set(chosen["station_id"])
    pm_frames = []
    for station in stations:
        if station["station_id"] not in chosen_ids:
            continue
        frame = frames[station["station_id"]].copy()
        frame.insert(0, "station_id", station["station_id"])
        pm_frames.append(frame)
    pd.concat(pm_frames, ignore_index=True).to_csv(interim / "pm25_hourly_ist.csv", index=False)
    chosen.to_json(ROOT / "config" / "stations.json", orient="records", indent=2)

    write_fire_interim(config)
    print(chosen.to_string(index=False))
    print(f"common coverage window: {start.isoformat()} to {common_end.isoformat()}")


def write_fire_interim(config: dict) -> None:
    bbox = config["firms"]["bbox"]
    frames = []
    for path in sorted((ROOT / "data" / "raw" / "firms").rglob("*.csv")):
        frame = pd.read_csv(path)
        if frame.empty or "acq_date" not in frame.columns:
            continue
        frame = frame[
            frame["longitude"].between(bbox["west"], bbox["east"])
            & frame["latitude"].between(bbox["south"], bbox["north"])
        ].copy()
        if frame.empty:
            continue
        frame["timestamp_ist"] = [
            firms_timestamp_to_ist(date, time) for date, time in zip(frame["acq_date"], frame["acq_time"])
        ]
        frame["source_file"] = path.name
        frames.append(frame)
    interim = ROOT / "data" / "interim"
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(interim / "firms_punjab_haryana_delhi_ist.csv", index=False)


if __name__ == "__main__":
    main()
