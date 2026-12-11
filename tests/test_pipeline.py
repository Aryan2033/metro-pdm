"""End-to-end test: the whole pipeline must catch the fake leak."""

import pandas as pd
import pytest

from pdm import data, evaluate, fake_data, features, models


@pytest.mark.parametrize("detector_class",
                         [models.IsolationForestDetector, models.PCADetector])
def test_pipeline_catches_the_fake_leak(fake_minute, detector_class):
    # Same steps as scripts/run_baseline.py, on 2 days of fake data
    minute = data.remove_frozen(fake_minute)
    feats = features.make_features(minute)

    train = feats[feats.index < "2020-01-02"]     # day 1: normal only
    test = feats[feats.index >= "2020-01-02"]     # day 2: contains the fake leak

    detector = detector_class()
    detector.fit(train)
    threshold = models.fit_threshold(detector.score(train))
    alarms = evaluate.alarm_minutes(detector.score(test), threshold)

    leak = [(fake_data.FAKE_LEAK_START, fake_data.FAKE_LEAK_END)]
    result = evaluate.evaluate_failures(alarms, failures=leak, early_hours=6).iloc[0]

    assert result["caught"]
    assert result["lead_time_h"] >= -1.0          # alarm at most 1 h after the leak starts