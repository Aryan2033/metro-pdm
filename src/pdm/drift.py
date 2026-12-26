"""Data drift between reference (training) features and a current period.

Measure per feature: Wasserstein distance divided by the reference standard deviation,
roughly "how many reference standard deviations the distribution moved".
"""

import pandas as pd
from scipy.stats import wasserstein_distance

DRIFT_THRESHOLD = 0.1   # conventional default for normalized Wasserstein, not tuned on our data


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame,
                  threshold: float = DRIFT_THRESHOLD) -> pd.DataFrame:
    """One row per feature: normalized Wasserstein distance, drifted yes/no, both means."""
    rows = []
    for col in reference.columns:
        ref = reference[col].to_numpy()
        cur = current[col].to_numpy()

        std = ref.std()
        distance = wasserstein_distance(ref, cur) / std if std > 0 else 0.0

        rows.append({
            "feature": col,
            "drift_score": distance,
            "drifted": distance > threshold,
            "reference_mean": ref.mean(),
            "current_mean": cur.mean(),
        })
    return pd.DataFrame(rows).sort_values("drift_score", ascending=False).reset_index(drop=True)