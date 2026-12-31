"""Save the Phase 7 point models and train the Phase 6 quantile models."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vayucast.modeling import development_frame  # noqa: E402
from vayucast.trainers import fit_catboost, fit_lightgbm, fit_xgboost  # noqa: E402
from vayucast.uncertainty import fit_quantile_model  # noqa: E402

FITTERS = {"lightgbm": fit_lightgbm, "xgboost": fit_xgboost, "catboost": fit_catboost}


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_model(family: str, model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if family == "lightgbm":
        booster = model.booster_ if hasattr(model, "booster_") else model
        booster.save_model(str(path))
    else:
        model.save_model(str(path))


def main() -> None:
    split = load_yaml(ROOT / "config" / "split.yaml")
    uncertainty = load_yaml(ROOT / "config" / "uncertainty.yaml")
    chosen = json.loads((ROOT / "reports" / "phase5_chosen.json").read_text(encoding="utf-8"))
    seed = int(uncertainty["seed"])
    np.random.seed(seed)

    point_dir = ROOT / "models" / "phase7"
    deploy_dir = ROOT / "models" / "deploy"
    deploy_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(ROOT / "data" / "processed" / "features_hourly.csv.gz")
    development = development_frame(features, split)

    for horizon in split["horizons_hours"]:
        frame = development[development["horizon_hours"] == horizon].copy()
        for family, spec in chosen[str(horizon)]["tuned"].items():
            point_path = point_dir / (
                f"lightgbm_{horizon}.txt" if family == "lightgbm" else f"{family}_{horizon}.model"
            )
            if not point_path.exists():
                print(f"training point {family} {horizon}", flush=True)
                bundle = FITTERS[family](frame, spec["mode"], spec["params"], seed)
                save_model(family, bundle["model"], point_path)
            shutil.copy2(point_path, deploy_dir / point_path.name)

        train = frame[frame["origin_year"] <= int(uncertainty["train_end_year"])].copy()
        for family, spec in chosen[str(horizon)]["tuned"].items():
            for quantile in uncertainty["quantiles"]:
                tag = str(quantile).replace(".", "")
                destination = deploy_dir / (
                    f"lightgbm_{horizon}_q{tag}.txt" if family == "lightgbm" else f"{family}_{horizon}_q{tag}.model"
                )
                print(f"training quantile {family} {horizon} q{quantile}", flush=True)
                bundle = fit_quantile_model(family, train, spec["mode"], spec["params"], float(quantile), seed)
                save_model(family, bundle["model"], destination)

    print("Deploy models saved")


if __name__ == "__main__":
    main()
