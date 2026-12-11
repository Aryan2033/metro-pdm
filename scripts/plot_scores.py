"""Plot anomaly scores, threshold and alarms around each documented failure.

Run from the project root (after run_baseline.py):
    python3 scripts/plot_scores.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from pdm import config

MODELS = ["isolation_forest", "pca"]
HOURS_BEFORE = 12   # how much to show before the failure
HOURS_AFTER = 3     # and after


def main():
    # Load saved scores for each model into a dictionary: {"isolation_forest": table, "pca": table}
    scores = {name: pd.read_parquet(config.RESULTS_DIR / f"{name}_scores.parquet")
              for name in MODELS}

    for i, (start, end) in enumerate(config.FAILURES, start=1):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        t0 = start - pd.Timedelta(hours=HOURS_BEFORE)
        t1 = end + pd.Timedelta(hours=HOURS_AFTER)

        fig, axes = plt.subplots(len(MODELS), 1, figsize=(14, 7), sharex=True)

        for ax, name in zip(axes, MODELS):
            threshold = scores[name]["threshold"].iloc[0]
            df = scores[name].loc[t0:t1].asfreq("1min")          # gaps become NaN
            alarm = df["alarm"].astype(float).fillna(0) > 0        # True/False, gaps = no alarm

            ax.plot(df.index, df["score"], linewidth=0.7, label="score")
            ax.axhline(threshold, color="black", linestyle="--", label="threshold")
            ax.fill_between(df.index, 0, 1, where=alarm, transform=ax.get_xaxis_transform(),
                            color="orange", alpha=0.4, label="alarm")
            ax.axvspan(start, end, color="red", alpha=0.15, label="documented failure")
            ax.axvline(start - pd.Timedelta(hours=config.EARLY_WARNING_HOURS),
                       color="green", linestyle=":", label="6 h before")
            if name == "pca":
                ax.set_yscale("log")    # PCA errors span several orders of magnitude
            ax.set_ylabel(name)

        axes[0].legend(loc="upper left", fontsize=8)
        axes[0].set_title(f"Anomaly scores around failure {i}: {start} to {end}")
        fig.tight_layout()

        out = config.RESULTS_DIR / f"scores_failure_{i}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()