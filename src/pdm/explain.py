"""Explain PCA alarm scores: how much each feature adds to the reconstruction error."""

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def find_parts(detector):
    """Find the StandardScaler and the PCA inside a detector, whatever they are called."""
    candidates = list(vars(detector).values())
    # if the detector keeps them inside an sklearn Pipeline, look at its steps too
    for value in list(candidates):
        if isinstance(value, Pipeline):
            candidates += [step for _, step in value.steps]

    scaler = next((v for v in candidates if isinstance(v, StandardScaler)), None)
    pca = next((v for v in candidates if isinstance(v, PCA)), None)
    if scaler is None or pca is None:
        raise TypeError("Explanations need the PCA detector (a StandardScaler and a PCA inside it).")
    return scaler, pca


def feature_errors(detector, X):
    """Squared reconstruction error per minute and per feature (in scaled units)."""
    scaler, pca = find_parts(detector)
    z = scaler.transform(X)                              # scale, like the model does
    z_rebuilt = pca.inverse_transform(pca.transform(z))  # squeeze to 7, rebuild 14
    errors = (z - z_rebuilt) ** 2
    return pd.DataFrame(errors, index=X.index, columns=X.columns)


def feature_shares(errors):
    """Each feature's share of the total error per minute (each row sums to 1)."""
    return errors.div(errors.sum(axis=1), axis=0)


def normal_values(detector, columns):
    """The training mean of each feature: what 'normal' looks like."""
    scaler, _ = find_parts(detector)
    return pd.Series(scaler.mean_, index=columns)