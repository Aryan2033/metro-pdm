"""Shared test fixtures. pytest loads this file automatically."""

from pdm import data, fake_data, features, models
import pytest

from pdm import data, fake_data


@pytest.fixture
def fake_csv(tmp_path):
    """Write 2 days of fake raw data to a temporary CSV and return its path."""
    path = tmp_path / "fake.csv"
    fake_data.make_fake_raw(days=2).to_csv(path, index=False)
    return path


@pytest.fixture
def fake_minute(fake_csv):
    """The fake data, loaded and resampled to 1 minute (like the real pipeline)."""
    raw = data.load_raw_csv(fake_csv)
    return data.resample_to_minutes(raw)

@pytest.fixture
def fake_bundle(fake_minute):
    """A PCA model bundle trained on day 1 of the fake data, packed like train_mlflow.py does."""
    feats = features.make_features(fake_minute)
    train = feats[feats.index < "2020-01-02"]
    detector = models.PCADetector().fit(train)
    return {
        "detector": detector,
        "threshold": models.fit_threshold(detector.score(train)),
        "feature_columns": list(train.columns),
    }