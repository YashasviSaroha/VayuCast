"""Forecast error metrics. Skill is measured against persistence MAE."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vayucast.eda import SEASON_BY_MONTH


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def skill_over_persistence(model_mae: float, persistence_mae: float) -> float | None:
    if persistence_mae == 0:
        return None
    return 1.0 - (model_mae / persistence_mae)


def scored_rows(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Score only rows where the target and both baselines are present."""
    needed = ["target_pm25", "persistence", "same_hour_7day"]
    return forecasts.dropna(subset=needed).copy()


def metric_row(frame: pd.DataFrame, labels: dict) -> dict:
    actual = frame["target_pm25"].to_numpy(dtype=float)
    persistence = frame["persistence"].to_numpy(dtype=float)
    seasonal = frame["same_hour_7day"].to_numpy(dtype=float)
    persistence_mae = mae(actual, persistence)
    seasonal_mae = mae(actual, seasonal)
    skill = skill_over_persistence(seasonal_mae, persistence_mae)
    row = {
        **labels,
        "n": int(len(frame)),
        "persistence_mae": round(persistence_mae, 3),
        "persistence_rmse": round(rmse(actual, persistence), 3),
        "same_hour_7day_mae": round(seasonal_mae, 3),
        "same_hour_7day_rmse": round(rmse(actual, seasonal), 3),
        "same_hour_7day_skill": None if skill is None else round(skill, 4),
    }
    return row


def add_target_season(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    target = pd.to_datetime(out["target_ist"], utc=True).dt.tz_convert("Asia/Kolkata")
    out["season"] = target.dt.month.map(SEASON_BY_MONTH)
    return out


def summarise(forecasts: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    scored = add_target_season(scored_rows(forecasts))
    rows = []
    if not group_columns:
        rows.append(metric_row(scored, {}))
        return pd.DataFrame(rows)
    for keys, group in scored.groupby(group_columns, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        labels = dict(zip(group_columns, keys))
        rows.append(metric_row(group, labels))
    return pd.DataFrame(rows)
