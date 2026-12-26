"""Data drift between reference (training) features and a current period.

Measure per feature: Wasserstein distance divided by the reference standard deviation,
roughly "how many reference standard deviations the distribution moved".

Thresholds are calibrated on the training data itself: how much do normal
training weeks differ from the rest of the training data?
"""

import pandas as pd
from scipy.stats import wasserstein_distance

DRIFT_THRESHOLD = 0.1   # only a fallback; use calibrate_thresholds() for real decisions


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame,
                  threshold=DRIFT_THRESHOLD) -> pd.DataFrame:
    """One row per feature: drift score, its threshold, drifted yes/no, both means.

    threshold: one number for all features, or a dict {feature: threshold}.
    """
    rows = []
    for col in reference.columns:
        ref = reference[col].to_numpy()
        cur = current[col].to_numpy()

        std = ref.std()
        distance = wasserstein_distance(ref, cur) / std if std > 0 else 0.0
        limit = threshold[col] if isinstance(threshold, dict) else threshold

        rows.append({
            "feature": col,
            "drift_score": distance,
            "threshold": limit,
            "drifted": distance > limit,
            "reference_mean": ref.mean(),
            "current_mean": cur.mean(),
        })
    return pd.DataFrame(rows).sort_values("drift_score", ascending=False).reset_index(drop=True)


def calibrate_thresholds(reference: pd.DataFrame, freq: str = "W-MON",
                         min_rows: int = 1000):
    """Per-feature threshold from training data only.

    Each training week is compared with the REST of the training data (leave one week out).
    Threshold per feature = the highest drift score any normal training week reached.
    Returns (thresholds as dict, table of all scores: features x training weeks).
    """
    scores = {}
    for week_label, week in reference.groupby(pd.Grouper(freq=freq)):
        if len(week) < min_rows:
            continue
        rest = reference.drop(week.index)
        result = feature_drift(rest, week, threshold=float("inf"))
        scores[week_label] = result.set_index("feature")["drift_score"]

    table = pd.DataFrame(scores)                 # rows = features, columns = training weeks
    thresholds = table.max(axis=1).to_dict()
    return thresholds, table