"""Plot the longest false alarm episodes of each model, to see what they really are.

Run from the project root (after run_baseline.py):
    python3 scripts/inspect_false_alarms.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from explore_failures import plot_failure
from pdm import config, data

MODEL_NAMES = ["isolation_forest", "pca"]
TOP_N = 4   # how many of the longest episodes to plot per model


def main():
    minute = data.load_minute_data()

    for name in MODEL_NAMES:
        path = config.RESULTS_DIR / f"{name}_false_alarms.csv"
        false_eps = pd.read_csv(path, parse_dates=["start", "end"])
        longest = false_eps.sort_values("minutes", ascending=False).head(TOP_N)

        for i, row in enumerate(longest.itertuples(), start=1):
            fig = plot_failure(minute, row.start, row.end, days_before=1, days_after=1)
            fig.axes[0].set_title(f"{name} FALSE ALARM {row.start} to {row.end}")
            out = config.RESULTS_DIR / f"false_alarm_{name}_{i}.png"
            fig.savefig(out, dpi=120)
            plt.close(fig)
            print("saved", out)


if __name__ == "__main__":
    main()