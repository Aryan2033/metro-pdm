"""Find and plot 'leak-like' episodes inside the TRAINING data.

Run from the project root:
    python3 scripts/inspect_train_episodes.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from explore_failures import plot_failure   # reuse your plot function
from pdm import config, data, features


def main():
    minute = data.load_minute_data()
    feats = features.make_features(minute)
    train = feats[feats.index < pd.Timestamp(config.TRAIN_END)]

    # Timestamps of all nonstop-pumping minutes in training
    times = train.index[train["pump_frac_60min"] > 0.9].to_series()

    # A new episode starts when the gap to the previous flagged minute is > 30 min
    new_episode = times.diff() > pd.Timedelta("30min")
    episode_id = new_episode.cumsum()

    episodes = times.groupby(episode_id).agg(["min", "max", "count"])
    episodes.columns = ["start", "end", "minutes"]
    episodes = episodes.sort_values("minutes", ascending=False)

    print(f"Found {len(episodes)} episodes\n")
    print(episodes.to_string(index=False))

    # Plot the 3 longest episodes
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(episodes.head(3).itertuples(), start=1):
        fig = plot_failure(minute, row.start, row.end, days_before=1, days_after=1)
        fig.axes[0].set_title(f"TRAINING episode {row.start} to {row.end} ({row.minutes} min)")
        path = config.RESULTS_DIR / f"train_episode_{i}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()