"""Development-only modeling helpers. The 2026 holdout stays unused."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vayucast.features import FEATURE_COLUMNS
from vayucast.metrics import mae, rmse, skill_over_persistence

STATION_IDS = [
    "site_103",
    "site_105",
    "site_108",
    "site_109",
    "site_113",
    "site_114",
    "site_115",
    "site_117",
    "site_122",
    "site_124",
    "site_125",
    "site_1422",
]


def model_feature_columns() -> list[str]:
    return FEATURE_COLUMNS + [f"station_{station_id}" for station_id in STATION_IDS]


def add_station_dummies(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for station_id in STATION_IDS:
        out[f"station_{station_id}"] = (out["station_id"] == station_id).astype(int)
    return out


def development_frame(features: pd.DataFrame, split: dict) -> pd.DataFrame:
    """Keep development origins whose targets stay before the final test year."""
    timezone = split["timezone"]
    origin = pd.to_datetime(features["origin_ist"], utc=True).dt.tz_convert(timezone)
    target = pd.to_datetime(features["target_ist"], utc=True).dt.tz_convert(timezone)
    mask = (
        (origin >= pd.Timestamp(split["development_origin_start"], tz=timezone))
        & (origin <= pd.Timestamp(split["development_origin_end"], tz=timezone))
        & (target < pd.Timestamp(split["test_start"], tz=timezone))
        & features["target_pm25"].notna()
        & features["pm25_lag_0"].notna()
    )
    out = features.loc[mask].copy()
    out["origin_ist"] = origin.loc[mask]
    out["target_ist"] = target.loc[mask]
    out["origin_year"] = out["origin_ist"].dt.year
    return add_station_dummies(out)


def expanding_folds(frame: pd.DataFrame, validation_years: list[int]) -> list[tuple[int, pd.Index, pd.Index]]:
    folds = []
    for year in validation_years:
        train_index = frame.index[frame["origin_year"] < year]
        valid_index = frame.index[frame["origin_year"] == year]
        if len(train_index) == 0 or len(valid_index) == 0:
            raise RuntimeError(f"Empty expanding fold for validation year {year}")
        if frame.loc[train_index, "origin_year"].max() >= year:
            raise RuntimeError("Training fold includes the validation year or later")
        folds.append((year, train_index, valid_index))
    return folds


def encode_target(frame: pd.DataFrame, mode: str) -> np.ndarray:
    target = frame["target_pm25"].to_numpy(dtype=float)
    if mode == "direct":
        return target
    if mode == "log":
        return np.log1p(target)
    if mode == "delta":
        return target - frame["pm25_lag_0"].to_numpy(dtype=float)
    raise ValueError(f"Unknown target mode {mode}")


def decode_prediction(frame: pd.DataFrame, raw: np.ndarray, mode: str) -> np.ndarray:
    if mode == "direct":
        prediction = raw
    elif mode == "log":
        prediction = np.expm1(raw)
    elif mode == "delta":
        prediction = frame["pm25_lag_0"].to_numpy(dtype=float) + raw
    else:
        raise ValueError(f"Unknown target mode {mode}")
    return np.clip(prediction, 0.0, None)


def score_predictions(frame: pd.DataFrame, prediction: np.ndarray) -> dict:
    actual = frame["target_pm25"].to_numpy(dtype=float)
    persistence = frame["pm25_lag_0"].to_numpy(dtype=float)
    model_mae = mae(actual, prediction)
    persistence_mae = mae(actual, persistence)
    skill = skill_over_persistence(model_mae, persistence_mae)
    return {
        "n": int(len(frame)),
        "mae": round(model_mae, 3),
        "rmse": round(rmse(actual, prediction), 3),
        "persistence_mae": round(persistence_mae, 3),
        "skill": None if skill is None else round(skill, 4),
    }


class MedianImputer:
    """Median fill using training rows only."""

    def fit(self, frame: pd.DataFrame, columns: list[str]) -> "MedianImputer":
        self.columns = columns
        medians = frame[columns].median(numeric_only=True)
        # A column that is entirely missing in the training fold has no median.
        self.medians = medians.fillna(0.0)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        values = frame[self.columns].copy()
        missing = values.isna().astype(int)
        missing.columns = [f"{column}_missing" for column in self.columns]
        filled = values.fillna(self.medians).fillna(0.0)
        return pd.concat([filled, missing], axis=1)
