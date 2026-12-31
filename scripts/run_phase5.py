"""Train and compare Phase 5 models on expanding development folds only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.modeling import (  # noqa: E402
    development_frame,
    expanding_folds,
    score_predictions,
)
from vayucast.trainers import (  # noqa: E402
    fit_catboost,
    fit_lightgbm,
    fit_ridge,
    fit_xgboost,
    predict_ridge,
    predict_tree,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def default_tree_params(config: dict) -> dict:
    defaults = config["tree_defaults"]
    return {
        "n_estimators": int(defaults["n_estimators"]),
        "learning_rate": float(defaults["learning_rate"]),
        "early_stopping_rounds": int(defaults["early_stopping_rounds"]),
    }


def evaluate_folds(frame: pd.DataFrame, folds, fit_fn, predict_fn) -> tuple[list[dict], np.ndarray]:
    rows = []
    predictions = np.full(len(frame), np.nan)
    position = {index: offset for offset, index in enumerate(frame.index)}
    for year, train_index, valid_index in folds:
        train = frame.loc[train_index]
        valid = frame.loc[valid_index]
        bundle = fit_fn(train)
        predicted = predict_fn(bundle, valid)
        metrics = score_predictions(valid, predicted)
        metrics["validation_year"] = year
        rows.append(metrics)
        for index, value in zip(valid_index, predicted):
            predictions[position[index]] = value
    return rows, predictions


def mean_mae(rows: list[dict]) -> float:
    return float(np.mean([row["mae"] for row in rows]))


def tune_model(frame, folds, family: str, mode: str, config: dict, seed: int) -> dict:
    def objective(trial: optuna.Trial) -> float:
        if family == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12),
                "num_leaves": trial.suggest_int("num_leaves", 16, 64),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 80),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "early_stopping_rounds": 40,
            }
            fit_fn = lambda train: fit_lightgbm(train, mode, params, seed)
        elif family == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12),
                "max_depth": trial.suggest_int("max_depth", 4, 8),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 8.0),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "early_stopping_rounds": 40,
            }
            fit_fn = lambda train: fit_xgboost(train, mode, params, seed)
        else:
            params = {
                "iterations": trial.suggest_int("iterations", 200, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12),
                "depth": trial.suggest_int("depth", 4, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 8.0),
                "early_stopping_rounds": 40,
            }
            fit_fn = lambda train: fit_catboost(train, mode, params, seed)
        rows, _ = evaluate_folds(frame, folds, fit_fn, predict_tree)
        return mean_mae(rows)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(
        objective,
        n_trials=int(config["optuna_trials"]),
        timeout=int(config["optuna_timeout_seconds"]),
    )
    return {"params": study.best_params, "mae": study.best_value, "trials": len(study.trials)}


def fit_family(family: str, mode: str, params: dict, seed: int):
    if family == "lightgbm":
        return lambda train: fit_lightgbm(train, mode, params, seed)
    if family == "xgboost":
        return lambda train: fit_xgboost(train, mode, params, seed)
    return lambda train: fit_catboost(train, mode, params, seed)


def main() -> None:
    split = load_yaml(ROOT / "config" / "split.yaml")
    config = load_yaml(ROOT / "config" / "models.yaml")
    seed = int(config["seed"])
    np.random.seed(seed)

    features = pd.read_csv(ROOT / "data" / "processed" / "features_hourly.csv.gz")
    development = development_frame(features, split).reset_index(drop=True)
    if (development["origin_ist"] >= pd.Timestamp(split["test_start"], tz=split["timezone"])).any():
        raise RuntimeError("Development frame includes the final test year")

    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    summary_rows = []
    chosen = {}

    for horizon in split["horizons_hours"]:
        frame = development[development["horizon_hours"] == horizon].reset_index(drop=True)
        folds = expanding_folds(frame, list(config["validation_years"]))
        print(f"horizon {horizon} rows {len(frame)}", flush=True)

        best_mode = {}
        for mode in config["target_modes"]:
            ridge_rows, _ = evaluate_folds(
                frame,
                folds,
                lambda train, mode=mode: fit_ridge(train, mode, float(config["ridge_alpha"]), seed),
                predict_ridge,
            )
            for row in ridge_rows:
                fold_rows.append({"horizon_hours": horizon, "model": "ridge", "mode": mode, "stage": "transform", **row})
            summary_rows.append(
                {
                    "horizon_hours": horizon,
                    "model": "ridge",
                    "mode": mode,
                    "stage": "transform",
                    "mean_mae": round(mean_mae(ridge_rows), 3),
                }
            )
            print(f"  ridge {mode} mean MAE {mean_mae(ridge_rows):.3f}", flush=True)

        for family, fitter in (
            ("lightgbm", fit_lightgbm),
            ("xgboost", fit_xgboost),
            ("catboost", fit_catboost),
        ):
            mode_scores = {}
            for mode in config["target_modes"]:
                params = default_tree_params(config)
                rows, _ = evaluate_folds(
                    frame,
                    folds,
                    lambda train, mode=mode, fitter=fitter, params=params: fitter(train, mode, params, seed),
                    predict_tree,
                )
                mode_scores[mode] = mean_mae(rows)
                for row in rows:
                    fold_rows.append(
                        {"horizon_hours": horizon, "model": family, "mode": mode, "stage": "transform", **row}
                    )
                summary_rows.append(
                    {
                        "horizon_hours": horizon,
                        "model": family,
                        "mode": mode,
                        "stage": "transform",
                        "mean_mae": round(mode_scores[mode], 3),
                    }
                )
                print(f"  {family} {mode} mean MAE {mode_scores[mode]:.3f}", flush=True)
            best_mode[family] = min(mode_scores, key=mode_scores.get)

        tuned = {}
        for family in ("lightgbm", "xgboost", "catboost"):
            result = tune_model(frame, folds, family, best_mode[family], config, seed)
            params = {**result["params"], "early_stopping_rounds": 40}
            if family == "catboost" and "iterations" not in params and "n_estimators" in params:
                params["iterations"] = params["n_estimators"]
            rows, predictions = evaluate_folds(
                frame,
                folds,
                fit_family(family, best_mode[family], params, seed),
                predict_tree,
            )
            tuned[family] = {"params": params, "mode": best_mode[family], "rows": rows, "predictions": predictions}
            for row in rows:
                fold_rows.append(
                    {
                        "horizon_hours": horizon,
                        "model": family,
                        "mode": best_mode[family],
                        "stage": "tuned",
                        **row,
                    }
                )
            summary_rows.append(
                {
                    "horizon_hours": horizon,
                    "model": family,
                    "mode": best_mode[family],
                    "stage": "tuned",
                    "mean_mae": round(mean_mae(rows), 3),
                    "optuna_trials": result["trials"],
                }
            )
            print(f"  tuned {family} mean MAE {mean_mae(rows):.3f}", flush=True)

        ensemble_rows = []
        ensemble_predictions = np.full(len(frame), np.nan)
        position = {index: offset for offset, index in enumerate(frame.index)}
        for year, _, valid_index in folds:
            stacked = np.vstack([tuned[family]["predictions"][[position[index] for index in valid_index]] for family in tuned])
            predicted = stacked.mean(axis=0)
            valid = frame.loc[valid_index]
            metrics = score_predictions(valid, predicted)
            metrics["validation_year"] = year
            ensemble_rows.append(metrics)
            for index, value in zip(valid_index, predicted):
                ensemble_predictions[position[index]] = value
            fold_rows.append(
                {"horizon_hours": horizon, "model": "ensemble", "mode": "mixed", "stage": "tuned", **metrics}
            )
        summary_rows.append(
            {
                "horizon_hours": horizon,
                "model": "ensemble",
                "mode": "mixed",
                "stage": "tuned",
                "mean_mae": round(mean_mae(ensemble_rows), 3),
            }
        )
        chosen[str(horizon)] = {
            "best_modes": best_mode,
            "tuned": {family: {"mode": tuned[family]["mode"], "params": tuned[family]["params"]} for family in tuned},
            "lightgbm_mean_mae": mean_mae(tuned["lightgbm"]["rows"]),
            "ensemble_mean_mae": mean_mae(ensemble_rows),
        }
        pd.DataFrame(fold_rows).to_csv(reports / "phase5_fold_scores.csv", index=False)
        pd.DataFrame(summary_rows).to_csv(reports / "phase5_summary.csv", index=False)

    neural_rows = run_neural(development, split, config, seed)
    if neural_rows:
        fold_rows.extend(neural_rows)
        neural_summary = (
            pd.DataFrame(neural_rows)
            .groupby(["horizon_hours", "model", "mode", "stage"], as_index=False)["mae"]
            .mean()
            .rename(columns={"mae": "mean_mae"})
        )
        summary_rows.extend(neural_summary.to_dict(orient="records"))

    pd.DataFrame(fold_rows).to_csv(reports / "phase5_fold_scores.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(reports / "phase5_summary.csv", index=False)
    (reports / "phase5_chosen.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("Phase 5 finished")


def run_neural(development: pd.DataFrame, split: dict, config: dict, seed: int) -> list[dict]:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("torch is not installed; neural models skipped", flush=True)
        return []

    from vayucast.features import wind_components
    from vayucast.modeling import encode_target
    from vayucast.neural import SEQUENCE_FEATURES, build_sequences, fit_neural, predict_neural

    cleaned = pd.read_csv(
        ROOT / "data" / "processed" / "pm25_hourly_clean.csv",
        usecols=["station_id", "timestamp_ist", "pm25_filled"],
    )
    weather = pd.read_csv(
        ROOT / "data" / "processed" / "weather_hourly_ist.csv",
        usecols=["station_id", "timestamp_ist", "temperature_2m", "wind_speed_10m", "wind_direction_10m"],
    )
    timezone = split["timezone"]
    cleaned["timestamp_ist"] = pd.to_datetime(cleaned["timestamp_ist"], utc=True).dt.tz_convert(timezone)
    weather["timestamp_ist"] = pd.to_datetime(weather["timestamp_ist"], utc=True).dt.tz_convert(timezone)
    weather["wind_u"], weather["wind_v"] = wind_components(weather["wind_speed_10m"], weather["wind_direction_10m"])

    rows = []
    for horizon in split["horizons_hours"]:
        frame = development[development["horizon_hours"] == horizon].reset_index(drop=True)
        sequences, keep = build_sequences(cleaned, weather, frame, int(config["sequence_hours"]))
        usable = frame.loc[keep].reset_index(drop=True)
        sequences = sequences[keep]
        folds = expanding_folds(usable, list(config["validation_years"]))
        print(f"neural horizon {horizon} rows {len(usable)}", flush=True)
        for kind in ("lstm", "tcn"):
            for year, train_index, valid_index in folds:
                train_seq = sequences[train_index.to_numpy()]
                valid_seq = sequences[valid_index.to_numpy()]
                train_frame = usable.loc[train_index]
                valid_frame = usable.loc[valid_index]
                model = fit_neural(
                    train_seq,
                    encode_target(train_frame, "direct"),
                    kind,
                    int(config["neural_hidden"]),
                    int(config["neural_epochs"]),
                    int(config["neural_batch_size"]),
                    seed,
                )
                predicted = predict_neural(model, valid_seq, valid_frame, "direct")
                metrics = score_predictions(valid_frame, predicted)
                rows.append(
                    {
                        "horizon_hours": horizon,
                        "model": kind,
                        "mode": "direct",
                        "stage": "neural",
                        "validation_year": year,
                        **metrics,
                    }
                )
                print(f"  {kind} {year} MAE {metrics['mae']}", flush=True)
    return rows


if __name__ == "__main__":
    main()
