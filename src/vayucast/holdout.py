"""Honest holdout scoring. Tuning stays on development years only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vayucast.eda import SEASON_BY_MONTH
from vayucast.features import FEATURE_COLUMNS
from vayucast.metrics import mae, rmse, skill_over_persistence
from vayucast.modeling import add_station_dummies, model_feature_columns

CALENDAR_FEATURES = {
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "origin_diwali_window",
    "target_month",
    "target_diwali_window",
}


def feature_group(name: str) -> str:
    if name.startswith("pm25_"):
        return "pm25_history"
    if name.startswith("neighbour_"):
        return "neighbours"
    if name in CALENDAR_FEATURES:
        return "calendar"
    if name.startswith("wx_"):
        return "origin_weather"
    if name.startswith("fc_"):
        return "forecast_weather"
    if name.startswith("fire_") or name.startswith("upwind_"):
        return "fires"
    raise ValueError(f"Feature {name} is not assigned to an ablation group")


def ablation_groups() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name in FEATURE_COLUMNS:
        groups.setdefault(feature_group(name), []).append(name)
    return groups


def columns_without_group(group: str) -> list[str]:
    dropped = set(ablation_groups()[group])
    return [column for column in model_feature_columns() if column not in dropped]


def holdout_frame(features: pd.DataFrame, split: dict) -> pd.DataFrame:
    """Keep 2026 origins with a scored target and a persistence input."""
    timezone = split["timezone"]
    origin = pd.to_datetime(features["origin_ist"], utc=True).dt.tz_convert(timezone)
    target = pd.to_datetime(features["target_ist"], utc=True).dt.tz_convert(timezone)
    mask = (
        (origin >= pd.Timestamp(split["test_start"], tz=timezone))
        & (origin <= pd.Timestamp(split["test_end"], tz=timezone))
        & features["target_pm25"].notna()
        & features["pm25_lag_0"].notna()
    )
    out = features.loc[mask].copy()
    out["origin_ist"] = origin.loc[mask]
    out["target_ist"] = target.loc[mask]
    out["season"] = out["target_ist"].dt.month.map(SEASON_BY_MONTH)
    out["target_month"] = out["target_ist"].dt.month
    return add_station_dummies(out)


def score_forecast(actual: np.ndarray, predicted: np.ndarray, persistence: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    persistence = np.asarray(persistence, dtype=float)
    model_mae = mae(actual, predicted)
    persistence_mae = mae(actual, persistence)
    skill = skill_over_persistence(model_mae, persistence_mae)
    return {
        "n": int(len(actual)),
        "mae": round(model_mae, 3),
        "rmse": round(rmse(actual, predicted), 3),
        "bias": round(float(np.mean(predicted - actual)), 3),
        "persistence_mae": round(persistence_mae, 3),
        "skill": None if skill is None else round(skill, 4),
    }


def severe_scores(actual: np.ndarray, predicted: np.ndarray, threshold: float) -> dict:
    actual_severe = np.asarray(actual, dtype=float) >= threshold
    predicted_severe = np.asarray(predicted, dtype=float) >= threshold
    true_positive = int(np.sum(actual_severe & predicted_severe))
    false_positive = int(np.sum(~actual_severe & predicted_severe))
    false_negative = int(np.sum(actual_severe & ~predicted_severe))
    precision = None if true_positive + false_positive == 0 else true_positive / (true_positive + false_positive)
    recall = None if true_positive + false_negative == 0 else true_positive / (true_positive + false_negative)
    return {
        "threshold": threshold,
        "actual_severe": int(actual_severe.sum()),
        "predicted_severe": int(predicted_severe.sum()),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": None if precision is None else round(float(precision), 4),
        "recall": None if recall is None else round(float(recall), 4),
    }


def grouped_scores(frame: pd.DataFrame, predicted: np.ndarray, group_column: str) -> list[dict]:
    rows = []
    work = frame.copy()
    work["prediction"] = predicted
    for key, group in work.groupby(group_column, sort=True):
        metrics = score_forecast(
            group["target_pm25"].to_numpy(dtype=float),
            group["prediction"].to_numpy(dtype=float),
            group["pm25_lag_0"].to_numpy(dtype=float),
        )
        rows.append({group_column: key, **metrics})
    return rows


def shap_contributions(family: str, bundle: dict, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Native TreeSHAP values. The last column of each library output is the bias."""
    columns = bundle["columns"]
    matrix = frame[columns]
    if family == "lightgbm":
        values = bundle["model"].predict(matrix, pred_contrib=True)
    elif family == "xgboost":
        import xgboost as xgb

        values = bundle["model"].get_booster().predict(
            xgb.DMatrix(matrix, feature_names=columns),
            pred_contribs=True,
        )
    elif family == "catboost":
        from catboost import Pool

        values = bundle["model"].get_feature_importance(Pool(matrix), type="ShapValues")
    else:
        raise ValueError(f"Unknown model family {family}")
    values = np.asarray(values, dtype=float)
    if values.shape[1] != len(columns) + 1:
        raise RuntimeError(f"{family} SHAP shape {values.shape} does not match {len(columns)} features")
    return values[:, :-1], values[:, -1]
