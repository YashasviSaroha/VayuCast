"""Model fitters used only on development folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from vayucast.modeling import MedianImputer, decode_prediction, encode_target, model_feature_columns


def _xy(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns]


def fit_ridge(train: pd.DataFrame, mode: str, alpha: float, seed: int):
    columns = model_feature_columns()
    imputer = MedianImputer().fit(train, columns)
    filled = imputer.transform(train)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(filled)
    model = Ridge(alpha=alpha, random_state=seed)
    model.fit(matrix, encode_target(train, mode))
    return {"imputer": imputer, "scaler": scaler, "model": model, "mode": mode}


def predict_ridge(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    filled = bundle["imputer"].transform(frame)
    matrix = bundle["scaler"].transform(filled)
    raw = bundle["model"].predict(matrix)
    return decode_prediction(frame, raw, bundle["mode"])


def _early_stop_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = train["origin_ist"].quantile(0.9)
    fit = train[train["origin_ist"] <= cutoff]
    stop = train[train["origin_ist"] > cutoff]
    if fit.empty or stop.empty:
        raise RuntimeError("Early-stopping split is empty")
    return fit, stop


def fit_lightgbm(train: pd.DataFrame, mode: str, params: dict, seed: int, columns: list[str] | None = None):
    import lightgbm as lgb

    columns = model_feature_columns() if columns is None else list(columns)
    fit, stop = _early_stop_split(train)
    fit_params = {key: value for key, value in params.items() if key != "early_stopping_rounds"}
    model = lgb.LGBMRegressor(
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
        **fit_params,
    )
    model.fit(
        _xy(fit, columns),
        encode_target(fit, mode),
        eval_set=[(_xy(stop, columns), encode_target(stop, mode))],
        callbacks=[lgb.early_stopping(params.get("early_stopping_rounds", 40), verbose=False)],
    )
    return {"model": model, "mode": mode, "columns": columns}


def fit_xgboost(train: pd.DataFrame, mode: str, params: dict, seed: int, columns: list[str] | None = None):
    from xgboost import XGBRegressor

    columns = model_feature_columns() if columns is None else list(columns)
    fit, stop = _early_stop_split(train)
    model = XGBRegressor(
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
        early_stopping_rounds=params.get("early_stopping_rounds", 40),
        **{key: value for key, value in params.items() if key != "early_stopping_rounds"},
    )
    model.fit(
        _xy(fit, columns),
        encode_target(fit, mode),
        eval_set=[(_xy(stop, columns), encode_target(stop, mode))],
        verbose=False,
    )
    return {"model": model, "mode": mode, "columns": columns}


def fit_catboost(train: pd.DataFrame, mode: str, params: dict, seed: int, columns: list[str] | None = None):
    from catboost import CatBoostRegressor

    columns = model_feature_columns() if columns is None else list(columns)
    fit, stop = _early_stop_split(train)
    model = CatBoostRegressor(
        random_seed=seed,
        thread_count=4,
        verbose=False,
        od_type="Iter",
        od_wait=params.get("early_stopping_rounds", 40),
        **{key: value for key, value in params.items() if key != "early_stopping_rounds"},
    )
    model.fit(
        _xy(fit, columns),
        encode_target(fit, mode),
        eval_set=(_xy(stop, columns), encode_target(stop, mode)),
        use_best_model=True,
    )
    return {"model": model, "mode": mode, "columns": columns}


def predict_tree(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    raw = bundle["model"].predict(frame[bundle["columns"]])
    return decode_prediction(frame, np.asarray(raw, dtype=float), bundle["mode"])
