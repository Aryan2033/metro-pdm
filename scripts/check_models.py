"""Train both detectors on (cleaned) normal data and check minute-level results.

Run from the project root:
    python3 scripts/check_models.py
"""

import pandas as pd

from pdm import config, data, features, models


def main():
    minute = data.load_minute_data()
    feats = features.make_features(minute)

    train, test = data.split_train_test(feats)
    n_before_cleaning = (feats.index < pd.Timestamp(config.TRAIN_END)).sum()
    print(f"Train rows: {len(train)} (removed {n_before_cleaning - len(train)} leak-like rows)")
    print(f"Test rows:  {len(test)}\n")

    in_failure = data.in_periods(test.index, config.FAILURES)

    for detector in [models.IsolationForestDetector(), models.PCADetector()]:
        detector.fit(train)
        train_scores = detector.score(train)
        threshold = models.fit_threshold(train_scores)

        test_scores = detector.score(test)
        above = test_scores > threshold

        print(f"--- {detector.name} ---")
        print(f"threshold:                 {threshold:.4f}")
        print(f"train minutes above:       {(train_scores > threshold).mean():.2%}")
        print(f"failure minutes above:     {above[in_failure].mean():.2%}")
        print(f"normal test minutes above: {above[~in_failure].mean():.2%}")
        if detector.name == "pca":
            print(f"PCA components kept:       {detector.pca.n_components_}")
        print()


if __name__ == "__main__":
    main()