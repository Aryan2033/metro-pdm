"""Compare feature averages: normal training period vs. inside the known failures.

Run from the project root:
    python3 scripts/check_features.py
"""

import numpy as np
import pandas as pd

from pdm import config, data, features

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


def main():
    minute = data.load_minute_data()
    feats = features.make_features(minute)

    print("Feature table shape:", feats.shape)
    print(feats.head(), "\n")

    # True for every minute that falls inside one of the 4 failures
    in_failure = np.zeros(len(feats), dtype=bool)
    for start, end in config.FAILURES:
        in_failure |= (feats.index >= pd.Timestamp(start)) & (feats.index <= pd.Timestamp(end))

    normal = feats[feats.index < pd.Timestamp(config.TRAIN_END)]
    failure = feats[in_failure]

    comparison = pd.DataFrame({
        "normal (train)": normal.mean(),
        "during failures": failure.mean(),
    })
    print("Rows normal:", len(normal), "| rows in failures:", len(failure), "\n")
    print(comparison.round(2))


if __name__ == "__main__":
    main()