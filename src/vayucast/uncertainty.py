"""Quantile intervals and conformal calibration on recent development years."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vayucast.eda import SEASON_BY_MONTH
from vayucast.modeling import decode_prediction, encode_target, model_feature_columns
from vayucast.trainers import _early_stop_split


def conformal_quantile(scores: np.ndarray, interval_level: float) -> float:
    """Finite-sample quantile of conformal scores for the requested coverage."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    if len(ordered) == 0:
        raise RuntimeError("Conformal calibration set is empty")
    rank = int(np.ceil((len(ordered) + 1) * interval_level))
    rank = min(max(rank, 1), len(ordered))
    return float(ordered[rank - 1])


def adjust_interval(lower: np.ndarray, upper: np.ndarray, adjustment: float) -> tuple[np.ndarray, np.ndarray]:
    """Widen or tighten an interval by a calibration adjustment and keep it ordered."""
    adjusted_lower = np.asarray(lower, dtype=float) - adjustment
    adjusted_upper = np.asarray(upper, dtype=float) + adjustment
    crossed = adjusted_lower > adjusted_upper
    adjusted_lower = np.where(crossed, adjusted_upper, adjusted_lower)
    adjusted_upper = np.where(crossed, np.asarray(lower, dtype=float) - adjustment, adjusted_upper)
    midpoint = 0.5 * (adjusted_lower + adjusted_upper)
    adjusted_lower = np.where(crossed, midpoint, adjusted_lower)
    adjusted_upper = np.where(crossed, midpoint, adjusted_upper)
    return adjusted_lower, adjusted_upper


def interval_metrics(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    width = upper - lower
    covered = (actual >= lower) & (actual <= upper)
    return {
        "n": int(len(actual)),
        "coverage": round(float(covered.mean()), 4) if len(actual) else None,
        "mean_width": round(float(width.mean()), 3) if len(actual) else None,
        "median_width": round(float(np.median(width)), 3) if len(actual) else None,
    }


def add_target_season(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["season"] = out["target_ist"].dt.month.map(SEASON_BY_MONTH)
    return out


def fit_quantile_model(family: str, train: pd.DataFrame, mode: str, params: dict, quantile: float, seed: int):
    columns = model_feature_columns()
    fit, stop = _early_stop_split(train)
    target_fit = encode_target(fit, mode)
    target_stop = encode_target(stop, mode)
    if family == "lightgbm":
        import lightgbm as lgb

        fit_params = {key: value for key, value in params.items() if key != "early_stopping_rounds"}
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
            **fit_params,
        )
        model.fit(
            fit[columns],
            target_fit,
            eval_set=[(stop[columns], target_stop)],
            callbacks=[lgb.early_stopping(params.get("early_stopping_rounds", 40), verbose=False)],
        )
    elif family == "xgboost":
        from xgboost import XGBRegressor

        fit_params = {key: value for key, value in params.items() if key != "early_stopping_rounds"}
        model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=quantile,
            random_state=seed,
            n_jobs=4,
            tree_method="hist",
            early_stopping_rounds=params.get("early_stopping_rounds", 40),
            **fit_params,
        )
        model.fit(fit[columns], target_fit, eval_set=[(stop[columns], target_stop)], verbose=False)
    elif family == "catboost":
        from catboost import CatBoostRegressor

        fit_params = {key: value for key, value in params.items() if key != "early_stopping_rounds"}
        model = CatBoostRegressor(
            loss_function=f"Quantile:alpha={quantile}",
            random_seed=seed,
            thread_count=4,
            verbose=False,
            od_type="Iter",
            od_wait=params.get("early_stopping_rounds", 40),
            **fit_params,
        )
        model.fit(fit[columns], target_fit, eval_set=(stop[columns], target_stop), use_best_model=True)
    else:
        raise ValueError(f"Unknown model family {family}")
    return {"model": model, "columns": columns, "mode": mode}


def predict_quantile_model(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(bundle["model"].predict(frame[bundle["columns"]]), dtype=float)
    return decode_prediction(frame, raw, bundle["mode"])
