"""Tests for saving/loading the model bundle and the single scoring path."""

import pandas as pd

from pdm import fake_data, features, models, serving


def make_bundle(fake_minute):
    """Train a PCA detector on day 1 of the fake data and pack it like train_mlflow.py does."""
    feats = features.make_features(fake_minute)
    train = feats[feats.index < "2020-01-02"]
    detector = models.PCADetector().fit(train)
    return {
        "detector": detector,
        "threshold": models.fit_threshold(detector.score(train)),
        "feature_columns": list(train.columns),
    }


def test_bundle_round_trip_gives_identical_results(fake_minute, tmp_path):
    bundle = make_bundle(fake_minute)
    path = tmp_path / "bundle.joblib"

    serving.save_bundle(bundle, path)
    loaded = serving.load_bundle(path)

    before = serving.score_minutes(bundle, fake_minute)
    after = serving.score_minutes(loaded, fake_minute)
    pd.testing.assert_frame_equal(before, after)


def test_score_minutes_raises_an_alarm_during_the_fake_leak(fake_minute):
    bundle = make_bundle(fake_minute)
    result = serving.score_minutes(bundle, fake_minute)

    leak = result.loc[fake_data.FAKE_LEAK_START:fake_data.FAKE_LEAK_END]
    assert leak["alarm"].any()

def test_score_minutes_with_too_little_history_returns_empty(fake_minute):
    bundle = make_bundle(fake_minute)
    ten_minutes = fake_minute.iloc[:10]           # far less than the 30 minutes the features need

    result = serving.score_minutes(bundle, ten_minutes)

    assert result.empty
    assert list(result.columns) == ["score", "above_threshold", "alarm"]