"""Calibrate drift thresholds on the training weeks, then compute drift for every test week
and store it in Postgres.

Start the database first:  docker compose up -d db
Then:                       python3 scripts/compute_weekly_drift.py
"""

import pandas as pd

from pdm import data, db, drift, features

pd.set_option("display.width", 200)

FIRST_MONDAY = "2020-03-30"   # the Monday of the week the test period starts in
MIN_ROWS = 1000               # skip weeks with too little data (logger mostly off)


def main():
    minute = data.remove_frozen(data.load_minute_data())
    feats = features.make_features(minute)
    reference, test = data.split_train_test(feats)

    # 1. Thresholds from the training data only
    thresholds, train_scores = drift.calibrate_thresholds(reference)
    print(f"Calibrated on {train_scores.shape[1]} training weeks. Threshold per feature:")
    for feature, limit in sorted(thresholds.items(), key=lambda kv: -kv[1]):
        print(f"  {feature:26s} {limit:.3f}")
    print()

    # 2. Every test week against the whole training data
    week_starts = pd.date_range(FIRST_MONDAY, test.index.max(), freq="W-MON")

    with db.connect() as conn:
        for week_start in week_starts:
            week_end = week_start + pd.Timedelta(days=7) - pd.Timedelta("1min")
            current = test.loc[week_start:week_end]

            if len(current) < MIN_ROWS:
                print(f"{week_start.date()}: only {len(current)} rows, skipped")
                continue

            result = drift.feature_drift(reference, current, threshold=thresholds)
            db.save_drift(conn, week_start, result)

            drifted = result[result["drifted"]]["feature"].tolist()
            print(f"{week_start.date()}: {len(drifted):2d} of {len(result)} drifted  {drifted[:4]}")


if __name__ == "__main__":
    main()