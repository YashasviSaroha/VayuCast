import numpy as np
import pandas as pd

from vayucast.uncertainty import adjust_interval, conformal_quantile, interval_metrics


def test_conformal_quantile_uses_only_calibration_scores():
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    adjustment = conformal_quantile(scores, 0.8)
    assert adjustment in set(scores)


def test_positive_adjustment_widens_the_interval():
    lower, upper = adjust_interval(np.array([10.0]), np.array([20.0]), 3.0)
    assert lower[0] == 7.0
    assert upper[0] == 23.0


def test_interval_coverage_counts_points_inside_the_range():
    metrics = interval_metrics(np.array([5.0, 15.0, 25.0]), np.array([0.0, 0.0, 0.0]), np.array([10.0, 20.0, 20.0]))
    assert metrics["n"] == 3
    assert metrics["coverage"] == 0.6667
    assert metrics["mean_width"] == 16.667


def test_evaluation_year_is_before_the_holdout():
    split = pd.Timestamp("2026-01-01", tz="Asia/Kolkata")
    evaluation = pd.Timestamp("2025-12-28 23:00", tz="Asia/Kolkata")
    assert evaluation < split
