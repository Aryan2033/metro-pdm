"""Retraining logic, kept free of Prefect and MLflow so plain pytest (and CI) can test it.

    split_by_date  -> training data before a date + the following evaluation month
    evaluate_on    -> leaks caught and false alarms on some data
    decide         -> the gate: should the candidate replace the current model?
"""
import numpy as np
import math

import pandas as pd

from pdm import config, data, evaluate

FA_REL_TOL = 1.10   # candidate may have at most 10% more false alarms/week ...
FA_ABS_TOL = 0.25   # ... or +0.25/week, whichever allows more


def failures_in(index: pd.DatetimeIndex, failures) -> list:
    """The failures that overlap these minutes."""
    return [f for f in failures if data.in_periods(index, [f]).any()]


def split_by_date(feats, train_end, eval_months=1, failures=None, cleanup=None):
    """Training data before train_end (known problems removed) + the next eval_months."""
    failures = list(config.FAILURES if failures is None else failures)
    cleanup = list(config.TRAIN_EXCLUDE if cleanup is None else cleanup)
    train_end = pd.Timestamp(train_end)
    eval_end = train_end + pd.DateOffset(months=eval_months)

    train = feats[feats.index < train_end]
    drop = data.in_periods(train.index, failures, buffer=f"{config.EARLY_WARNING_HOURS}h")
    drop |= data.in_periods(train.index, cleanup, buffer=config.TRAIN_EXCLUDE_BUFFER)

    window = feats[(feats.index >= train_end) & (feats.index < eval_end)]
    return train[~drop], window

def flagged_mask(detector, threshold, feats, buffer="2h") -> np.ndarray:
    """True for minutes inside (or near) an alarm episode of this model.

    Used to clean training data: the candidate learns only from minutes
    the current, trusted model considers normal.
    """
    alarms = evaluate.alarm_minutes(detector.score(feats), threshold)
    episodes = evaluate.alarm_episodes(alarms)
    pad = pd.Timedelta(buffer)
    mask = np.zeros(len(feats), dtype=bool)
    for _, ep in episodes.iterrows():
        mask |= (feats.index >= ep["start"] - pad) & (feats.index <= ep["end"] + pad)
    return mask


def evaluate_on(detector, threshold, feats, failures=None) -> dict:
    """Leaks caught and false alarms/week on these feature rows."""
    failures = list(config.FAILURES if failures is None else failures)
    scores = detector.score(feats)
    alarms = evaluate.alarm_minutes(scores, threshold)

    leaks = failures_in(feats.index, failures)
    caught = 0
    if leaks:
        caught = int(evaluate.evaluate_failures(alarms, failures=leaks)["caught"].sum())

    episodes = evaluate.alarm_episodes(alarms)
    false_eps = evaluate.false_alarm_episodes(episodes, failures=failures)
    return {
        "leaks": len(leaks),
        "caught": caught,
        "alarm_episodes": len(episodes),
        "false_alarms_per_week": float(evaluate.false_alarms_per_week(false_eps, feats.index)),
    }


def decide(candidate: dict, current: dict, reference: dict | None = None) -> tuple[bool, list[str]]:
    """The gate. Returns (promote?, reasons it failed).

    Each dict has: threshold, feature_columns,
    window (evaluate_on the evaluation month), past (evaluate_on data before train_end).
    """
    reasons = []

    t = candidate["threshold"]
    if not (math.isfinite(t) and t > 0):
        reasons.append(f"threshold {t} is not a positive number")

    if candidate["feature_columns"] != current["feature_columns"]:
        reasons.append("feature columns differ from the served model")

    w = candidate["window"]
    if w["caught"] < w["leaks"]:
        reasons.append(f"missed {w['leaks'] - w['caught']} of {w['leaks']} leak(s) in the evaluation month")

    p = candidate["past"]
    if p["caught"] < p["leaks"]:
        reasons.append(f"no longer detects {p['leaks'] - p['caught']} known past leak(s)")

        # the limit comes from the BETTER of current and reference, so the bar can't keep dropping
    base_fa = current["window"]["false_alarms_per_week"]
    if reference is not None:
        base_fa = min(base_fa, reference["window"]["false_alarms_per_week"])
    limit = max(base_fa * FA_REL_TOL, base_fa + FA_ABS_TOL)
    if w["false_alarms_per_week"] > limit:
        reasons.append(f"false alarms/week {w['false_alarms_per_week']:.2f} > allowed {limit:.2f} "
                       f"(best of current/reference: {base_fa:.2f})")

    return len(reasons) == 0, reasons