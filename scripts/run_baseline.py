
"""Phase 1 baseline: train both detectors, raise alarms, evaluate per failure.

Run from the project root:
    python3 scripts/run_baseline.py
Results are saved to results/.
"""

import pandas as pd

from pdm import config, data, evaluate, features, models

pd.set_option("display.width", 200)


def run_detector(detector, train, test):
    """Fit, set threshold, score test data, turn scores into alarms and evaluate."""
    detector.fit(train)
    threshold = models.fit_threshold(detector.score(train))

    scores = detector.score(test)
    alarms = evaluate.alarm_minutes(scores, threshold)
    episodes = evaluate.alarm_episodes(alarms)

    events = evaluate.evaluate_failures(alarms)
    false_eps = evaluate.false_alarm_episodes(episodes)
    fa_per_week = evaluate.false_alarms_per_week(false_eps, test.index)

    out = pd.DataFrame({"score": scores, "alarm": alarms})
    out["threshold"] = threshold      # same value in every row
    out.to_parquet(config.RESULTS_DIR / f"{detector.name}_scores.parquet")
    
    return events, episodes, false_eps, fa_per_week


def main():
    minute = data.load_minute_data()
    n_before = len(minute)
    minute = data.remove_frozen(minute)
    print(f"Removed {n_before - len(minute)} frozen minutes "
          f"({(n_before - len(minute)) / n_before:.1%} of all data)")
    feats = features.make_features(minute)
    train, test = data.split_train_test(feats)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    for detector in [models.IsolationForestDetector(), models.PCADetector()]:
        events, episodes, false_eps, fa_per_week = run_detector(detector, train, test)

        print(f"\n=================== {detector.name} ===================")
        print(events.to_string(index=False))
        print(f"\nAlarm episodes in total: {len(episodes)}")
        print(f"False alarm episodes:    {len(false_eps)}  ({fa_per_week:.2f} per week)")
        print("\nLongest false alarm episodes:")
        print(false_eps.sort_values("minutes", ascending=False).head(10).to_string(index=False))

        events.to_csv(config.RESULTS_DIR / f"{detector.name}_events.csv", index=False)
        false_eps.to_csv(config.RESULTS_DIR / f"{detector.name}_false_alarms.csv", index=False)

        summary.append({
            "model": detector.name,
            "caught": f"{events['caught'].sum()}/{len(events)}",
            "median_lead_time_h": events["lead_time_h"].median(),
            "false_alarms_per_week": round(fa_per_week, 2),
        })

    print("\n=================== SUMMARY ===================")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()