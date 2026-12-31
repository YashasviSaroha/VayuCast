import numpy as np
import pandas as pd

from vayucast.features import FEATURE_COLUMNS
from vayucast.holdout import (
    ablation_groups,
    columns_without_group,
    feature_group,
    holdout_frame,
    severe_scores,
)
from vayucast.modeling import development_frame, model_feature_columns


SPLIT = {
    "timezone": "Asia/Kolkata",
    "development_origin_start": "2020-01-01 00:00",
    "development_origin_end": "2025-12-28 23:00",
    "test_start": "2026-01-01 00:00",
    "test_end": "2026-12-29 23:00",
}


def test_every_feature_belongs_to_one_ablation_group():
    assigned = [name for names in ablation_groups().values() for name in names]
    assert sorted(assigned) == sorted(FEATURE_COLUMNS)
    assert len(assigned) == len(set(assigned))
    for name in FEATURE_COLUMNS:
        assert feature_group(name)


def test_ablation_keeps_station_columns_and_drops_only_the_group():
    remaining = columns_without_group("forecast_weather")
    assert "fc_temp" not in remaining
    assert "pm25_lag_0" in remaining
    assert "station_site_103" in remaining
    assert set(remaining).issubset(set(model_feature_columns()))


def test_holdout_frame_keeps_only_2026_origins():
    features = pd.DataFrame(
        {
            "station_id": ["site_103", "site_103", "site_103"],
            "origin_ist": [
                "2025-12-28 23:00:00+05:30",
                "2026-01-01 00:00:00+05:30",
                "2026-12-29 23:00:00+05:30",
            ],
            "target_ist": [
                "2025-12-29 23:00:00+05:30",
                "2026-01-02 00:00:00+05:30",
                "2026-12-30 23:00:00+05:30",
            ],
            "target_pm25": [40.0, 80.0, np.nan],
            "pm25_lag_0": [39.0, 70.0, 90.0],
        }
    )
    held = holdout_frame(features, SPLIT)
    development = development_frame(features, SPLIT)
    assert list(held["origin_ist"].astype(str).str[:10]) == ["2026-01-01"]
    assert development["origin_ist"].max() < held["origin_ist"].min()


def test_severe_precision_and_recall_use_the_stated_threshold():
    actual = np.array([100.0, 260.0, 300.0, 40.0])
    predicted = np.array([90.0, 270.0, 200.0, 255.0])
    scores = severe_scores(actual, predicted, 250.0)
    assert scores["true_positive"] == 1
    assert scores["false_positive"] == 1
    assert scores["false_negative"] == 1
    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5
