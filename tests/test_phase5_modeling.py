import numpy as np
import pandas as pd

from vayucast.modeling import decode_prediction, development_frame, encode_target, expanding_folds


def test_expanding_folds_train_only_on_earlier_years():
    frame = pd.DataFrame({"origin_year": [2020, 2020, 2021, 2022, 2022]})
    folds = expanding_folds(frame, [2021, 2022])
    year, train_index, valid_index = folds[0]
    assert year == 2021
    assert set(frame.loc[train_index, "origin_year"]) == {2020}
    assert set(frame.loc[valid_index, "origin_year"]) == {2021}
    _, train_index, valid_index = folds[1]
    assert set(frame.loc[train_index, "origin_year"]) == {2020, 2021}
    assert set(frame.loc[valid_index, "origin_year"]) == {2022}


def test_log_and_delta_targets_round_trip():
    frame = pd.DataFrame({"target_pm25": [0.0, 10.0, 80.0], "pm25_lag_0": [5.0, 12.0, 70.0]})
    for mode in ("direct", "log", "delta"):
        encoded = encode_target(frame, mode)
        decoded = decode_prediction(frame, encoded, mode)
        assert np.allclose(decoded, frame["target_pm25"].to_numpy())


def test_development_frame_excludes_the_test_year():
    split = {
        "timezone": "Asia/Kolkata",
        "development_origin_start": "2020-01-01 00:00",
        "development_origin_end": "2025-12-28 23:00",
        "test_start": "2026-01-01 00:00",
    }
    features = pd.DataFrame(
        {
            "station_id": ["site_103", "site_103", "site_103"],
            "origin_ist": [
                "2025-12-28 23:00:00+05:30",
                "2025-12-30 00:00:00+05:30",
                "2026-01-01 00:00:00+05:30",
            ],
            "target_ist": [
                "2025-12-29 23:00:00+05:30",
                "2025-12-31 00:00:00+05:30",
                "2026-01-02 00:00:00+05:30",
            ],
            "target_pm25": [40.0, 41.0, 42.0],
            "pm25_lag_0": [39.0, 40.0, 41.0],
        }
    )
    kept = development_frame(features, split)
    assert len(kept) == 1
    assert str(kept.iloc[0]["origin_ist"]).startswith("2025-12-28")


def test_delta_decode_uses_origin_persistence_only():
    frame = pd.DataFrame({"target_pm25": [40.0], "pm25_lag_0": [25.0]})
    prediction = decode_prediction(frame, np.array([3.0]), "delta")
    assert prediction[0] == 28.0
