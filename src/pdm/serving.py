"""Everything needed to USE a trained model: save/load the bundle and score new data.

score_minutes() is the ONE scoring path: check scripts, tests and the API all call it,
so what we evaluate and what we serve can never drift apart.
"""

import joblib
import pandas as pd

from pdm import config, data, evaluate, features


def save_bundle(bundle: dict, path=None) -> None:
    """Save detector + threshold + feature column order to one file."""
    if path is None:
        path = config.MODEL_BUNDLE
    joblib.dump(bundle, path)


def load_bundle(path=None) -> dict:
    """Load the bundle and check it has everything we need."""
    if path is None:
        path = config.MODEL_BUNDLE
    bundle = joblib.load(path)
    for key in ["detector", "threshold", "feature_columns"]:
        if key not in bundle:
            raise ValueError(f"Model bundle is missing '{key}'")
    return bundle


def score_minutes(bundle: dict, minute: pd.DataFrame) -> pd.DataFrame:
    """1-minute sensor data in -> score, above_threshold and alarm per minute out.

    Same steps as the evaluation: remove frozen data, build features,
    score with the detector, compare with the threshold, apply the alarm rule.
    Minutes without enough history for the features are not returned.
    """
    minute = data.remove_frozen(minute)
    feats = features.make_features(minute)
    feats = feats[bundle["feature_columns"]]          # same columns, same order as training

    if feats.empty:                                   # too little history for any feature row
        return pd.DataFrame(columns=["score", "above_threshold", "alarm"], index=feats.index)         # same columns, same order as training

    scores = bundle["detector"].score(feats)
    threshold = bundle["threshold"]

    return pd.DataFrame({
        "score": scores,
        "above_threshold": scores > threshold,
        "alarm": evaluate.alarm_minutes(scores, threshold),
    })

def explain_minutes(bundle: dict, minute: pd.DataFrame, top_k: int = 3) -> pd.Series:
    """For every scored minute: the top features behind its score (PCA models only).

    Uses exactly the same features as score_minutes, so the explanation
    always describes the score that was served.
    """
    from pdm import explain, features   # imported here to keep serving's start-up light

    scored = score_minutes(bundle, minute)
    if scored.empty:
        return pd.Series(dtype=object, name="top_features")

    detector = bundle["detector"]
    cols = bundle["feature_columns"]
    feats = features.make_features(minute)[cols].loc[scored.index]

    shares = explain.feature_shares(explain.feature_errors(detector, feats))
    normal = explain.normal_values(detector, cols)

    result = {}
    for ts, row in shares.iterrows():
        result[ts] = [
            {
                "feature": feat,
                "share": round(float(share), 3),
                "value": round(float(feats.loc[ts, feat]), 3),
                "normal": round(float(normal[feat]), 3),
            }
            for feat, share in row.nlargest(top_k).items()
        ]
    return pd.Series(result, name="top_features")