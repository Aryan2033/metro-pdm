"""Find out why the detectors miss most failure minutes.

Run from the project root:
    python3 scripts/diagnose_scores.py
"""

import numpy as np
import pandas as pd

from pdm import config, data, features, models

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


def main():
    minute = data.load_minute_data()
    feats = features.make_features(minute)

    train_end = pd.Timestamp(config.TRAIN_END)
    train = feats[feats.index < train_end]
    test = feats[feats.index >= train_end]

    in_failure = np.zeros(len(test), dtype=bool)
    for start, end in config.FAILURES:
        in_failure |= (test.index >= pd.Timestamp(start)) & (test.index <= pd.Timestamp(end))
    failure = test[in_failure]

    # ---- Check idea 2: are there leak-like minutes in the TRAINING data? ----
    print("Training minutes with nonstop pumping:")
    print("  pump_frac_30min > 0.9:", (train["pump_frac_30min"] > 0.9).sum())
    print("  pump_frac_60min > 0.9:", (train["pump_frac_60min"] > 0.9).sum())
    print()

    # ---- Compare score distributions: training vs failures ----
    percentiles = [0.5, 0.9, 0.99, 0.999]
    for detector in [models.IsolationForestDetector(), models.PCADetector()]:
        detector.fit(train)
        train_scores = detector.score(train)
        failure_scores = detector.score(failure)

        table = pd.DataFrame({
            "train": train_scores.describe(percentiles=percentiles),
            "failure": failure_scores.describe(percentiles=percentiles),
        })
        print(f"=== {detector.name}: score distribution ===")
        print(table.round(4))
        print()

        # Which TRAINING minutes have the highest scores? (they set the threshold)
        top = train_scores.nlargest(5).index
        print(f"{detector.name}: the 5 most unusual TRAINING minutes")
        print(train.loc[top, ["pump_frac_60min", "pump_switches_60min",
                              "motor_current_mean_60min", "reservoirs_max_60min",
                              "oil_temp_mean_60min"]].round(2))
        print()


if __name__ == "__main__":
    main()