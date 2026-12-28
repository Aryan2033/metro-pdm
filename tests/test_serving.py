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


def test_explain_minutes_covers_the_scored_minutes(fake_bundle, fake_minute):
    window = fake_minute.loc["2020-01-02 10:00":"2020-01-02 16:00"]
    scored = serving.score_minutes(fake_bundle, window)
    explained = serving.explain_minutes(fake_bundle, window)

    assert list(explained.index) == list(scored.index)   # same minutes, same order
    top = explained.iloc[-1]
    assert len(top) == 3
    assert all(0 <= f["share"] <= 1 for f in top)
    assert sum(f["share"] for f in top) <= 1 + 1e-9      # top 3 can't be more than 100%


def test_explain_minutes_empty_when_too_little_history(fake_bundle, fake_minute):
    one_minute = fake_minute.iloc[[0]]
    assert serving.explain_minutes(fake_bundle, one_minute).empty