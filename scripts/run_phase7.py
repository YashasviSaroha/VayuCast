"""Score the frozen Phase 5 ensemble on the unused 2026 holdout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.holdout import (  # noqa: E402
    ablation_groups,
    columns_without_group,
    grouped_scores,
    holdout_frame,
    score_forecast,
    severe_scores,
    shap_contributions,
)
from vayucast.metrics import mae  # noqa: E402
from vayucast.modeling import development_frame, model_feature_columns  # noqa: E402
from vayucast.trainers import fit_catboost, fit_lightgbm, fit_xgboost, predict_tree  # noqa: E402

FITTERS = {
    "lightgbm": fit_lightgbm,
    "xgboost": fit_xgboost,
    "catboost": fit_catboost,
}


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def fit_ensemble(train: pd.DataFrame, chosen: dict, seed: int, columns: list[str] | None = None) -> dict:
    bundles = {}
    for family, spec in chosen.items():
        bundles[family] = FITTERS[family](train, spec["mode"], spec["params"], seed, columns)
    return bundles


def predict_ensemble(bundles: dict, frame: pd.DataFrame) -> np.ndarray:
    stacked = np.vstack([predict_tree(bundle, frame) for bundle in bundles.values()])
    return stacked.mean(axis=0)


def save_shap_plot(path: Path, names: list[str], mean_abs: np.ndarray, title: str, top_n: int) -> None:
    order = np.argsort(mean_abs)[-top_n:]
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh(np.asarray(names)[order], mean_abs[order], color="#3b6ea5")
    axis.set_xlabel("Mean absolute SHAP value")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    split = load_yaml(ROOT / "config" / "split.yaml")
    rules = load_yaml(ROOT / "config" / "holdout.yaml")
    chosen = json.loads((ROOT / "reports" / "phase5_chosen.json").read_text(encoding="utf-8"))
    stations = {
        row["station_id"]: row["station_name"].strip()
        for row in json.loads((ROOT / "config" / "stations.json").read_text(encoding="utf-8"))
    }
    seed = int(rules["seed"])
    np.random.seed(seed)
    threshold = float(rules["severe_pm25"])

    features = pd.read_csv(ROOT / "data" / "processed" / "features_hourly.csv.gz")
    development = development_frame(features, split)
    holdout = holdout_frame(features, split)
    if development["origin_ist"].max() >= pd.Timestamp(split["test_start"], tz=split["timezone"]):
        raise RuntimeError("Training origins overlap the holdout")
    if holdout["origin_ist"].min() < pd.Timestamp(split["test_start"], tz=split["timezone"]):
        raise RuntimeError("Holdout includes a development origin")

    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    models_dir = ROOT / "models" / "phase7"
    models_dir.mkdir(parents=True, exist_ok=True)

    overall_rows = []
    season_rows = []
    station_rows = []
    month_rows = []
    band_rows = []
    severe_rows = []
    shap_rows = []
    ablation_rows = []
    coverage_rows = []
    prediction_frames = []

    for horizon in split["horizons_hours"]:
        train = development[development["horizon_hours"] == horizon].copy()
        test = holdout[holdout["horizon_hours"] == horizon].copy()
        print(f"horizon {horizon} train {len(train)} holdout {len(test)}", flush=True)
        fire_any = (
            test["fire_punjab_count_72h"].fillna(0) + test["fire_haryana_count_72h"].fillna(0)
        ) > 0
        coverage_rows.append(
            {
                "horizon_hours": horizon,
                "n": int(len(test)),
                "fc_temp_present": int(test["fc_temp"].notna().sum()),
                "fc_temp_missing_percent": round(100.0 * float(test["fc_temp"].isna().mean()), 3),
                "fire_year_complete_mean": round(float(test["fire_year_complete"].mean()), 4),
                "origins_with_72h_fire": int(fire_any.sum()),
            }
        )

        bundles = fit_ensemble(train, chosen[str(horizon)]["tuned"], seed)
        predicted = predict_ensemble(bundles, test)
        actual = test["target_pm25"].to_numpy(dtype=float)
        persistence = test["pm25_lag_0"].to_numpy(dtype=float)
        seasonal = test["pm25_same_hour_7day"].to_numpy(dtype=float)
        overall = score_forecast(actual, predicted, persistence)
        seasonal_mask = np.isfinite(seasonal)
        overall_rows.append(
            {
                "horizon_hours": horizon,
                "model": "ensemble",
                **overall,
                "same_hour_7day_n": int(seasonal_mask.sum()),
                "same_hour_7day_mae": round(mae(actual[seasonal_mask], seasonal[seasonal_mask]), 3),
            }
        )
        overall_rows.append(
            {
                "horizon_hours": horizon,
                "model": "persistence",
                **score_forecast(actual, persistence, persistence),
                "same_hour_7day_n": int(seasonal_mask.sum()),
                "same_hour_7day_mae": round(mae(actual[seasonal_mask], seasonal[seasonal_mask]), 3),
            }
        )
        print(f"  ensemble MAE {overall['mae']} skill {overall['skill']}", flush=True)

        for row in grouped_scores(test, predicted, "season"):
            season_rows.append({"horizon_hours": horizon, **row})
        for row in grouped_scores(test, predicted, "station_id"):
            station_rows.append(
                {
                    "horizon_hours": horizon,
                    "station_name": stations[row["station_id"]],
                    **row,
                }
            )
        for row in grouped_scores(test, predicted, "target_month"):
            month_rows.append({"horizon_hours": horizon, **row})

        bands = pd.cut(
            test["target_pm25"],
            bins=[-0.01, 60, 120, 250, 2000],
            labels=["0-60", "60-120", "120-250", "250+"],
        )
        banded = test.copy()
        banded["pm25_band"] = bands.astype(str)
        for row in grouped_scores(banded, predicted, "pm25_band"):
            band_rows.append({"horizon_hours": horizon, **row})

        for model_name, values in (("ensemble", predicted), ("persistence", persistence)):
            severe_rows.append(
                {
                    "horizon_hours": horizon,
                    "model": model_name,
                    **severe_scores(actual, values, threshold),
                }
            )

        sample_size = min(int(rules["shap_sample_size"]), len(test))
        sample = test.sample(n=sample_size, random_state=seed)
        for family, bundle in bundles.items():
            contributions, _ = shap_contributions(family, bundle, sample)
            mean_abs = np.mean(np.abs(contributions), axis=0)
            space = "log1p PM2.5" if bundle["mode"] == "log" else "PM2.5"
            for name, value in zip(bundle["columns"], mean_abs):
                shap_rows.append(
                    {
                        "horizon_hours": horizon,
                        "model": family,
                        "mode": bundle["mode"],
                        "output_space": space,
                        "feature": name,
                        "mean_abs_shap": round(float(value), 6),
                        "sample_n": sample_size,
                    }
                )
            save_shap_plot(
                reports / f"phase7_shap_{horizon}h_{family}.png",
                bundle["columns"],
                mean_abs,
                f"{horizon}h {family} SHAP on 2026 holdout ({space})",
                int(rules["shap_top_features"]),
            )
        print(f"  wrote SHAP plots for horizon {horizon}", flush=True)

        full_mae = overall["mae"]
        ablation_rows.append(
            {
                "horizon_hours": horizon,
                "ablation": "none",
                "mae": full_mae,
                "mae_increase": 0.0,
            }
        )
        for group in ablation_groups():
            columns = columns_without_group(group)
            ablated = fit_ensemble(train, chosen[str(horizon)]["tuned"], seed, columns)
            ablated_pred = predict_ensemble(ablated, test)
            ablated_mae = score_forecast(actual, ablated_pred, persistence)["mae"]
            ablation_rows.append(
                {
                    "horizon_hours": horizon,
                    "ablation": group,
                    "mae": ablated_mae,
                    "mae_increase": round(ablated_mae - full_mae, 3),
                }
            )
            print(f"  ablation {group} MAE {ablated_mae}", flush=True)

        prediction_frames.append(
            pd.DataFrame(
                {
                    "station_id": test["station_id"].to_numpy(),
                    "origin_ist": test["origin_ist"].astype(str).to_numpy(),
                    "target_ist": test["target_ist"].astype(str).to_numpy(),
                    "horizon_hours": horizon,
                    "target_pm25": actual,
                    "persistence": persistence,
                    "ensemble": predicted,
                }
            )
        )
        for family, bundle in bundles.items():
            if family == "lightgbm":
                bundle["model"].booster_.save_model(str(models_dir / f"{family}_{horizon}.txt"))
            else:
                bundle["model"].save_model(str(models_dir / f"{family}_{horizon}.model"))

    pd.DataFrame(coverage_rows).to_csv(reports / "phase7_holdout_coverage.csv", index=False)
    pd.DataFrame(overall_rows).to_csv(reports / "phase7_overall.csv", index=False)
    pd.DataFrame(season_rows).to_csv(reports / "phase7_by_season.csv", index=False)
    pd.DataFrame(station_rows).to_csv(reports / "phase7_by_station.csv", index=False)
    pd.DataFrame(month_rows).to_csv(reports / "phase7_by_month.csv", index=False)
    pd.DataFrame(band_rows).to_csv(reports / "phase7_by_pm25_band.csv", index=False)
    pd.DataFrame(severe_rows).to_csv(reports / "phase7_severe.csv", index=False)
    pd.DataFrame(shap_rows).to_csv(reports / "phase7_shap.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(reports / "phase7_ablation.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        ROOT / "data" / "processed" / "phase7_holdout_predictions.csv.gz",
        index=False,
    )
    print(pd.DataFrame(overall_rows).to_string(index=False))
    print(pd.DataFrame(severe_rows).to_string(index=False))
    print(pd.DataFrame(ablation_rows).to_string(index=False))
    print("Phase 7 finished")


if __name__ == "__main__":
    main()
