"""Anomaly detectors. Both follow the same pattern:
    detector.fit(train_features)
    scores = detector.score(features)   # higher = more unusual
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from pdm import config


class IsolationForestDetector:
    name = "isolation_forest"

    def __init__(self, n_estimators: int = 200, random_state: int = config.RANDOM_SEED):
        self.scaler = StandardScaler()
        self.model = IsolationForest(n_estimators=n_estimators, random_state=random_state)

    def fit(self, X: pd.DataFrame):
        X_scaled = self.scaler.fit_transform(X)   # learn mean/std from training data
        self.model.fit(X_scaled)
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        X_scaled = self.scaler.transform(X)       # use the SAME mean/std as in training
        # sklearn: higher = more normal. We flip it so higher = more unusual.
        values = -self.model.score_samples(X_scaled)
        return pd.Series(values, index=X.index, name=self.name)


class PCADetector:
    name = "pca"

    def __init__(self, n_components: float = 0.95):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)  # 0.95 = keep 95% of the variance

    def fit(self, X: pd.DataFrame):
        X_scaled = self.scaler.fit_transform(X)
        self.pca.fit(X_scaled)
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        X_scaled = self.scaler.transform(X)
        compressed = self.pca.transform(X_scaled)            # squeeze down
        rebuilt = self.pca.inverse_transform(compressed)     # rebuild
        error = ((X_scaled - rebuilt) ** 2).mean(axis=1)     # avg squared difference per row
        return pd.Series(error, index=X.index, name=self.name)


def fit_threshold(train_scores: pd.Series, percentile: float = config.ALARM_PERCENTILE) -> float:
    """Threshold = given percentile of the TRAINING scores."""
    return float(np.percentile(train_scores, percentile))