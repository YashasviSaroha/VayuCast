"""Fit 10/50/90% quantile models and calibrate an 80% interval on 2024."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.modeling import development_frame  # noqa: E402
from vayucast.uncertainty import (  # noqa: E402
    add_target_season,
    adjust_interval,
    conformal_quantile,
    fit_quantile_model,
    interval_metrics,
    predict_quantile_model,
)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def year_slice(frame: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    return frame[(frame["origin_year"] >= start_year) & (frame["origin_year"] <= end_year)].copy()


def main() -> None:
    split = load_yaml(ROOT / "config" / "split.yaml")
    rules = load_yaml(ROOT / "config" / "uncertainty.yaml")
    chosen = json.loads((ROOT / "reports" / "phase5_chosen.json").read_text(encoding="utf-8"))
    seed = int(rules["seed"])
    np.random.seed(seed)

    evaluation_start = pd.Timestamp(f"{rules['evaluation_year']}-01-01", tz=split["timezone"])
    if evaluation_start >= pd.Timestamp(split["test_start"], tz=split["timezone"]):
        raise RuntimeError("Uncertainty evaluation overlaps the final holdout")

    features = pd.read_csv(ROOT / "data" / "processed" / "features_hourly.csv.gz")
    development = development_frame(features, split)
    reports = ROOT / "reports"
    rows = []

    for horizon in split["horizons_hours"]:
        frame = add_target_season(development[development["horizon_hours"] == horizon].copy())
        train = year_slice(frame, 2020, int(rules["train_end_year"]))
        calibration = year_slice(frame, int(rules["calibration_year"]), int(rules["calibration_year"]))
        evaluation = year_slice(frame, int(rules["evaluation_year"]), int(rules["evaluation_year"]))
        print(f"horizon {horizon} train {len(train)} calibration {len(calibration)} evaluation {len(evaluation)}", flush=True)

        families = chosen[str(horizon)]["tuned"]
        predictions = {"calibration": {}, "evaluation": {}}
        for family, spec in families.items():
            predictions["calibration"][family] = {}
            predictions["evaluation"][family] = {}
            for quantile in rules["quantiles"]:
                bundle = fit_quantile_model(family, train, spec["mode"], spec["params"], float(quantile), seed)
                predictions["calibration"][family][quantile] = predict_quantile_model(bundle, calibration)
                predictions["evaluation"][family][quantile] = predict_quantile_model(bundle, evaluation)
                print(f"  fitted {family} q{quantile}", flush=True)

        for split_name, split_frame in (("calibration", calibration), ("evaluation", evaluation)):
            lower = np.mean([predictions[split_name][family][0.1] for family in families], axis=0)
            upper = np.mean([predictions[split_name][family][0.9] for family in families], axis=0)
            median = np.mean([predictions[split_name][family][0.5] for family in families], axis=0)
            predictions[split_name]["ensemble_lower"] = lower
            predictions[split_name]["ensemble_upper"] = upper
            predictions[split_name]["ensemble_median"] = median

        adjustment = conformal_quantile(
            np.maximum(
                predictions["calibration"]["ensemble_lower"] - calibration["target_pm25"].to_numpy(dtype=float),
                calibration["target_pm25"].to_numpy(dtype=float) - predictions["calibration"]["ensemble_upper"],
            ),
            float(rules["interval_level"]),
        )
        raw_lower = predictions["evaluation"]["ensemble_lower"]
        raw_upper = predictions["evaluation"]["ensemble_upper"]
        calibrated_lower, calibrated_upper = adjust_interval(raw_lower, raw_upper, adjustment)
        actual = evaluation["target_pm25"].to_numpy(dtype=float)
        print(f"  conformal adjustment {adjustment:.3f}", flush=True)

        for stage, lower, upper in (
            ("raw_quantile", raw_lower, raw_upper),
            ("conformal", calibrated_lower, calibrated_upper),
        ):
            overall = interval_metrics(actual, lower, upper)
            rows.append(
                {
                    "horizon_hours": horizon,
                    "season": "all",
                    "stage": stage,
                    "adjustment": round(adjustment, 3),
                    **overall,
                }
            )
            for season, group_index in evaluation.groupby("season").groups.items():
                positions = evaluation.index.get_indexer(group_index)
                metrics = interval_metrics(actual[positions], lower[positions], upper[positions])
                rows.append(
                    {
                        "horizon_hours": horizon,
                        "season": season,
                        "stage": stage,
                        "adjustment": round(adjustment, 3),
                        **metrics,
                    }
                )

    coverage = pd.DataFrame(rows)
    coverage.to_csv(reports / "phase6_coverage.csv", index=False)
    print(coverage.to_string(index=False))
    print("Phase 6 finished")


if __name__ == "__main__":
    main()
