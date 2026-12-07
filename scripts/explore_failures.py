"""Plot sensor signals around each known failure, to see what an air leak looks like.

Run from the project root:
    python3 scripts/explore_failures.py
Pictures are saved to results/.
"""

import matplotlib.pyplot as plt
import pandas as pd

from pdm import config, data

# The signals we want to look at
COLS_TO_PLOT = ["TP2", "Reservoirs", "Motor_current", "Oil_temperature", "COMP"]


def plot_failure(minute: pd.DataFrame, start: str, end: str,
                 days_before: int = 2, days_after: int = 1):
    """Make one figure: one row per sensor, failure period shaded red."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    # Cut out the time window around the failure
    window = minute.loc[start - pd.Timedelta(days=days_before):
                        end + pd.Timedelta(days=days_after)]

    # Put missing minutes back as NaN so the plot shows gaps
    window = window.asfreq("1min")

    fig, axes = plt.subplots(len(COLS_TO_PLOT), 1, figsize=(14, 10), sharex=True)

    for ax, col in zip(axes, COLS_TO_PLOT):
        ax.plot(window.index, window[col], linewidth=0.5)
        ax.axvspan(start, end, color="red", alpha=0.2)   # red band = failure
        ax.set_ylabel(col)

    axes[0].set_title(f"Air leak {start} to {end}")
    fig.tight_layout()
    return fig


def main():
    minute = data.load_minute_data()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for i, (start, end) in enumerate(config.FAILURES, start=1):
        fig = plot_failure(minute, start, end)
        path = config.RESULTS_DIR / f"failure_{i}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()