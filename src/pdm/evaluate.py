"""Turn anomaly scores into alarms and evaluate them per failure event."""

import numpy as np
import pandas as pd

from pdm import config


def alarm_minutes(scores: pd.Series, threshold: float,
                  window: str = None, min_hits: int = None) -> pd.Series:
    """True for minutes where at least `min_hits` of the last `window` minutes were above threshold."""
    if window is None:
        window = f"{config.ALARM_WINDOW}min"
    if min_hits is None:
        min_hits = config.ALARM_MIN_HITS

    above = (scores > threshold).astype(float)      # 1 = above, 0 = below
    hits = above.rolling(window).sum()              # how many of the last 10 min were above
    return hits >= min_hits


def group_episodes(times: pd.DatetimeIndex, max_gap: str) -> pd.DataFrame:
    """Group timestamps into episodes. A gap bigger than max_gap starts a new episode."""
    if len(times) == 0:
        return pd.DataFrame(columns=["start", "end", "minutes"])

    t = times.to_series()
    new_episode = t.diff() > pd.Timedelta(max_gap)
    episode_id = new_episode.cumsum()

    episodes = t.groupby(episode_id).agg(["min", "max", "count"])
    episodes.columns = ["start", "end", "minutes"]
    return episodes.reset_index(drop=True)


def alarm_episodes(alarms: pd.Series, max_gap: str = None) -> pd.DataFrame:
    """Table of alarm episodes: start, end, number of alarm minutes."""
    if max_gap is None:
        max_gap = config.ALARM_MERGE_GAP
    alarm_times = alarms.index[alarms.to_numpy()]
    return group_episodes(alarm_times, max_gap)


def evaluate_failures(alarms: pd.Series, failures=None, early_hours: float = None) -> pd.DataFrame:
    """One row per failure: was it caught, first alarm, lead time, and when that alarm episode began."""
    if failures is None:
        failures = config.FAILURES
    if early_hours is None:
        early_hours = config.EARLY_WARNING_HOURS

    episodes = alarm_episodes(alarms)
    rows = []

    for start, end in failures:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        window_start = start - pd.Timedelta(hours=early_hours)

        in_window = alarms[(alarms.index >= window_start) & (alarms.index <= end)]
        alarm_times = in_window.index[in_window.to_numpy()]

        if len(alarm_times) == 0:
            rows.append({"failure_start": start, "caught": False, "first_alarm": pd.NaT,
                         "lead_time_h": np.nan, "episode_start": pd.NaT, "alarm_on_since_h": np.nan})
            continue   # go straight to the next failure

        first = alarm_times[0]
        lead_h = (start - first) / pd.Timedelta(hours=1)          # + = early, - = late

        # Which alarm episode contains the first alarm? When did it really start?
        containing = episodes[(episodes["start"] <= first) & (episodes["end"] >= first)]
        episode_start = containing["start"].iloc[0]
        on_since_h = (start - episode_start) / pd.Timedelta(hours=1)

        rows.append({"failure_start": start, "caught": True, "first_alarm": first,
                     "lead_time_h": round(lead_h, 2),
                     "episode_start": episode_start, "alarm_on_since_h": round(on_since_h, 2)})

    return pd.DataFrame(rows)

def false_alarm_episodes(episodes: pd.DataFrame, failures=None,
                         early_hours: float = None, post_buffer: str = None) -> pd.DataFrame:
    """Keep only alarm episodes that do NOT touch any failure window."""
    if failures is None:
        failures = config.FAILURES
    if early_hours is None:
        early_hours = config.EARLY_WARNING_HOURS
    if post_buffer is None:
        post_buffer = config.POST_FAILURE_BUFFER

    is_false = []
    for _, ep in episodes.iterrows():
        touches_failure = False
        for start, end in failures:
            window_start = pd.Timestamp(start) - pd.Timedelta(hours=early_hours)
            window_end = pd.Timestamp(end) + pd.Timedelta(post_buffer)
            # Two periods overlap if each one starts before the other ends
            if ep["start"] <= window_end and ep["end"] >= window_start:
                touches_failure = True
        is_false.append(not touches_failure)

    return episodes[np.array(is_false, dtype=bool)]


def false_alarms_per_week(false_episodes: pd.DataFrame, index: pd.DatetimeIndex) -> float:
    """Number of false alarm episodes divided by the number of weeks covered by `index`."""
    weeks = (index.max() - index.min()) / pd.Timedelta(days=7)
    return len(false_episodes) / weeks