import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pdm import explain


class TinyDetector:
    """A minimal PCA detector, built the same way as ours."""

    def __init__(self, X):
        self.scaler = StandardScaler().fit(X)
        self.pca = PCA(n_components=2).fit(self.scaler.transform(X))

    def score(self, X):
        z = self.scaler.transform(X)
        rebuilt = self.pca.inverse_transform(self.pca.transform(z))
        return pd.Series(((z - rebuilt) ** 2).mean(axis=1), index=X.index)


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    return pd.DataFrame({
        "f1": a,
        "f2": 2 * a + rng.normal(scale=0.1, size=500),   # f2 follows f1
        "f3": rng.normal(size=500),
        "f4": rng.normal(size=500),
    })


def test_errors_add_up_to_score(X):
    det = TinyDetector(X)
    errors = explain.feature_errors(det, X)
    assert np.allclose(errors.mean(axis=1), det.score(X))


def test_shares_sum_to_one(X):
    shares = explain.feature_shares(explain.feature_errors(TinyDetector(X), X))
    assert np.allclose(shares.sum(axis=1), 1.0)


def test_broken_feature_gets_the_blame(X):
    det = TinyDetector(X)
    odd = X.iloc[[0]].copy()
    odd["f2"] = -2 * odd["f1"] + 8      # f2 no longer follows f1
    shares = explain.feature_shares(explain.feature_errors(det, odd))
    assert shares.iloc[0][["f1", "f2"]].sum() > 0.8


def test_no_pca_inside_raises():
    class NotPCA:
        model = "something else"
    with pytest.raises(TypeError):
        explain.find_parts(NotPCA())