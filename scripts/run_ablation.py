"""Ablation: what changes if we do NOT remove the leak-like episodes from training?

Run from the project root:
    python3 scripts/run_ablation.py
Saves results/ablation_train_cleaning.csv
"""

import pandas as pd

from pdm import config, data, evaluate, features, models

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)

MINUTES_PER_WEEK = 7 * 24 * 60


def evaluate_setting(train, test, label):
    """Train both detectors on `train`, evaluate on `test`, return one row per model."""
    in_failure = data.in_periods(test.index, config.FAILURES)
    weeks_calendar = (test.index.max() - test.index.min()) / pd.Timedelta(days=7)
    weeks_with_data = len(test) / MINUTES_PER_WEEK      # one test row = one minute of data

    rows = []
    for detector in [models.IsolationForestDetector(), models.PCADetector()]:
        detector.fit(train)
        threshold = models.fit_threshold(detector.score(train))
        scores = detector.score(test)

        alarms = evaluate.alarm_minutes(scores, threshold)
        events = evaluate.evaluate_failures(alarms)
        episodes = evaluate.alarm_episodes(alarms)
        false_eps = evaluate.false_alarm_episodes(episodes)

        rows.append({
            "training data": label,
            "model": detector.name,
            "train rows": len(train),
            "leak minutes above thr": f"{(scores > threshold)[in_failure].mean():.1%}",
            "events detected": f"{events['caught'].sum()}/{len(events)}",
            "first alarm per event (h, + = before start)": list(events["lead_time_h"]),
            "alarm episodes": len(episodes),
            "false episodes": len(false_eps),
            "false / calendar week": round(len(false_eps) / weeks_calendar, 2),
            "false / week of data": round(len(false_eps) / weeks_with_data, 2),
        })
    return rows


def main():
    minute = data.remove_frozen(data.load_minute_data())
    feats = features.make_features(minute)

    rows = []
    train, test = data.split_train_test(feats, exclude=[])
    rows += evaluate_setting(train, test, "not cleaned")

    train, test = data.split_train_test(feats)
    rows += evaluate_setting(train, test, "cleaned (6 episodes removed)")

    weeks_calendar = (test.index.max() - test.index.min()) / pd.Timedelta(days=7)
    print(f"Test period: {test.index.min()} to {test.index.max()}")
    print(f"Calendar weeks: {weeks_calendar:.2f} | weeks with data: {len(test) / MINUTES_PER_WEEK:.2f}\n")

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "ablation_train_cleaning.csv", index=False)


if __name__ == "__main__":
    main()