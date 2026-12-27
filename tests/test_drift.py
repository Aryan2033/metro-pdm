"""Tests for the drift measure and the threshold calibration."""

import numpy as np
import pandas as pd

from pdm import drift


def frame(columns: dict, start="2020-01-06"):
    """Helper: put equal-length value lists on a 1-minute time index."""
    n = len(next(iter(columns.values())))
    index = pd.date_range(start, periods=n, freq="1min")
    return pd.DataFrame(columns, index=index)


def test_identical_data_gives_zero_drift():
    values = np.random.default_rng(0).normal(0, 1, 5000)
    result = drift.feature_drift(frame({"a": values}), frame({"a": values.copy()}))

    assert result.loc[0, "drift_score"] == 0.0
    assert not result.loc[0, "drifted"]


def test_shift_by_one_standard_deviation_gives_score_near_one():
    reference = np.random.default_rng(1).normal(10, 2, 20_000)
    current = reference + reference.std()            # move everything by exactly one std

    result = drift.feature_drift(frame({"a": reference}), frame({"a": current}))
    assert abs(result.loc[0, "drift_score"] - 1.0) < 0.01


def test_constant_feature_does_not_crash():
    result = drift.feature_drift(frame({"a": [1.0] * 100}), frame({"a": [2.0] * 100}))
    assert result.loc[0, "drift_score"] == 0.0


def test_per_feature_thresholds_are_used():
    values = np.random.default_rng(2).normal(0, 1, 5000)
    reference = frame({"low": values, "high": values})
    current = frame({"low": values + 0.5, "high": values + 0.5})   # same shift for both

    result = drift.feature_drift(reference, current, threshold={"low": 0.1, "high": 10.0})
    drifted = dict(zip(result["feature"], result["drifted"]))

    assert drifted["low"] is True or drifted["low"] == True    # 0.5 std > 0.1
    assert not drifted["high"]                                   # 0.5 std < 10


def test_calibration_on_similar_weeks_gives_small_thresholds():
    # 4 weeks of 1-minute data, all from the SAME distribution
    n = 4 * 7 * 24 * 60
    rng = np.random.default_rng(3)
    reference = frame({"a": rng.normal(0, 1, n), "b": rng.normal(5, 2, n)})

    thresholds, table = drift.calibrate_thresholds(reference)

    assert table.shape[1] >= 3                       # several training weeks were used
    assert all(t < 0.1 for t in thresholds.values())  # normal weeks barely differ