"""Load saved models and write station forecasts with conformal ranges."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vayucast.aqi import pm25_band
from vayucast.features import FEATURE_COLUMNS, build_origin_table, diwali_window_flag, wind_components
from vayucast.modeling import add_station_dummies, decode_prediction, model_feature_columns
from vayucast.uncertainty import adjust_interval


def load_point_models(model_dir: Path, chosen: dict) -> dict:
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    loaded = {}
    columns = model_feature_columns()
    for horizon, spec in chosen.items():
        loaded[int(horizon)] = {}
        for family, family_spec in spec["tuned"].items():
            if family == "lightgbm":
                model = lgb.Booster(model_file=str(model_dir / f"lightgbm_{horizon}.txt"))
            elif family == "xgboost":
                model = XGBRegressor()
                model.load_model(str(model_dir / f"xgboost_{horizon}.model"))
            else:
                model = CatBoostRegressor()
                model.load_model(str(model_dir / f"catboost_{horizon}.model"))
            loaded[int(horizon)][family] = {"model": model, "mode": family_spec["mode"], "columns": columns}
    return loaded


def load_quantile_models(model_dir: Path, chosen: dict, quantiles: list[float]) -> dict:
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    loaded = {}
    columns = model_feature_columns()
    for horizon, spec in chosen.items():
        loaded[int(horizon)] = {}
        for family, family_spec in spec["tuned"].items():
            loaded[int(horizon)][family] = {}
            for quantile in quantiles:
                tag = str(quantile).replace(".", "")
                if family == "lightgbm":
                    model = lgb.Booster(model_file=str(model_dir / f"lightgbm_{horizon}_q{tag}.txt"))
                elif family == "xgboost":
                    model = XGBRegressor()
                    model.load_model(str(model_dir / f"xgboost_{horizon}_q{tag}.model"))
                else:
                    model = CatBoostRegressor()
                    model.load_model(str(model_dir / f"catboost_{horizon}_q{tag}.model"))
                loaded[int(horizon)][family][float(quantile)] = {
                    "model": model,
                    "mode": family_spec["mode"],
                    "columns": columns,
                }
    return loaded


def predict_bundle(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(bundle["model"].predict(frame[bundle["columns"]]), dtype=float)
    return decode_prediction(frame, raw, bundle["mode"])


def latest_origin(cleaned: pd.DataFrame) -> pd.Timestamp:
    present = cleaned.dropna(subset=["pm25_filled"])
    if present.empty:
        raise RuntimeError("No cleaned PM2.5 is available for a forecast origin")
    counts = present.groupby("timestamp_ist")["station_id"].nunique()
    usable = counts[counts >= 6]
    if usable.empty:
        return present["timestamp_ist"].max()
    return usable.index.max()


def build_live_features(
    cleaned: pd.DataFrame,
    weather: pd.DataFrame,
    fires: pd.DataFrame,
    stations: pd.DataFrame,
    forecast_weather: dict[str, pd.DataFrame],
    rules: dict,
    horizons: list[int],
    origin: pd.Timestamp,
) -> pd.DataFrame:
    history_start = origin - pd.Timedelta(hours=180)
    cleaned = cleaned[cleaned["timestamp_ist"] >= history_start].copy()
    weather = weather[weather["timestamp_ist"] >= history_start].copy()
    origin_table = build_origin_table(cleaned, weather, fires, stations, rules)
    origin_table = origin_table[origin_table["timestamp_ist"] == origin].copy()
    frames = []
    for horizon in horizons:
        frame = origin_table.copy()
        frame["horizon_hours"] = horizon
        frame["origin_ist"] = frame["timestamp_ist"]
        frame["target_ist"] = frame["origin_ist"] + pd.Timedelta(hours=horizon)
        frame["target_month"] = frame["target_ist"].dt.month
        frame["target_diwali_window"] = diwali_window_flag(
            frame["target_ist"], int(rules["diwali_window_days"])
        )
        pieces = []
        for station_id, station_forecast in forecast_weather.items():
            target = origin + pd.Timedelta(hours=horizon)
            row = station_forecast[station_forecast["timestamp_ist"] == target]
            piece = {"station_id": station_id}
            rename = {
                "temperature_2m": "fc_temp",
                "relative_humidity_2m": "fc_rh",
                "precipitation": "fc_precip",
                "rain": "fc_rain",
                "wind_speed_10m": "fc_wind_speed",
                "wind_direction_10m": "fc_wind_dir",
                "wind_gusts_10m": "fc_gust",
                "surface_pressure": "fc_pressure",
                "cloud_cover": "fc_cloud",
            }
            for source, dest in rename.items():
                piece[dest] = float(row.iloc[0][source]) if len(row) else np.nan
            pieces.append(piece)
        forecasts = pd.DataFrame(pieces)
        forecasts["fc_wind_u"], forecasts["fc_wind_v"] = wind_components(
            forecasts["fc_wind_speed"], forecasts["fc_wind_dir"]
        )
        frame = frame.merge(forecasts, on="station_id", how="left")
        frames.append(frame)
    features = pd.concat(frames, ignore_index=True)
    missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
    if missing:
        raise RuntimeError(f"Live features are missing {missing}")
    return add_station_dummies(features)


def forecast_stations(
    features: pd.DataFrame,
    point_models: dict,
    quantile_models: dict,
    adjustments: dict,
    stations: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for horizon, group in features.groupby("horizon_hours", sort=True):
        point = np.mean(
            [predict_bundle(bundle, group) for bundle in point_models[int(horizon)].values()],
            axis=0,
        )
        lower = np.mean(
            [
                predict_bundle(family[0.1], group)
                for family in quantile_models[int(horizon)].values()
            ],
            axis=0,
        )
        upper = np.mean(
            [
                predict_bundle(family[0.9], group)
                for family in quantile_models[int(horizon)].values()
            ],
            axis=0,
        )
        lower, upper = adjust_interval(lower, upper, float(adjustments[int(horizon)]))
        lower = np.clip(lower, 0.0, None)
        upper = np.maximum(upper, lower)
        for index, (_, record) in enumerate(group.iterrows()):
            rows.append(
                {
                    "station_id": record["station_id"],
                    "station_name": stations[record["station_id"]],
                    "origin_ist": str(record["origin_ist"]),
                    "target_ist": str(record["target_ist"]),
                    "horizon_hours": int(horizon),
                    "pm25_forecast": round(float(point[index]), 2),
                    "pm25_low": round(float(lower[index]), 2),
                    "pm25_high": round(float(upper[index]), 2),
                    "aqi_band": pm25_band(float(point[index])),
                    "latest_pm25": None if pd.isna(record["pm25_lag_0"]) else round(float(record["pm25_lag_0"]), 2),
                }
            )
    return pd.DataFrame(rows)
