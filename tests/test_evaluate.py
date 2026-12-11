"""Tests for the alarm rule, episode grouping and event evaluation."""

import pandas as pd

from pdm import evaluate


def minute_series(values, start="2020-01-01"):
    """Helper: put a list of values on a 1-minute time index."""
    index = pd.date_range(start, periods=len(values), freq="1min")
    return pd.Series(values, index=index)


def day_of_alarms(alarm_from, alarm_to):
    """Helper: one day of minutes, alarm=True only between alarm_from and alarm_to."""
    alarms = minute_series([False] * (24 * 60))
    alarms.loc[alarm_from:alarm_to] = True
    return alarms


# ---------- alarm rule ----------

def test_four_of_ten_minutes_is_not_an_alarm():
    scores = minute_series([0.0] * 6 + [1.0] * 4)          # only 4 minutes above 0.5
    alarms = evaluate.alarm_minutes(scores, threshold=0.5, window="10min", min_hits=5)
    assert not alarms.any()


def test_five_of_ten_minutes_is_an_alarm():
    scores = minute_series([0.0] * 5 + [1.0] * 5)          # 5 minutes above 0.5
    alarms = evaluate.alarm_minutes(scores, threshold=0.5, window="10min", min_hits=5)
    assert alarms.iloc[-1]                                  # the last minute raises the alarm
    assert alarms.sum() == 1                                # and only that one


# ---------- episodes ----------

def test_group_episodes_merges_small_gaps_and_splits_big_ones():
    times = pd.to_datetime([
        "2020-01-01 00:00", "2020-01-01 00:01", "2020-01-01 00:02",   # 3 minutes
        "2020-01-01 00:12", "2020-01-01 00:13",                       # 10 min gap -> same episode
        "2020-01-01 01:30",                                           # 77 min gap -> new episode
    ])
    episodes = evaluate.group_episodes(pd.DatetimeIndex(times), max_gap="30min")

    assert len(episodes) == 2
    assert list(episodes["minutes"]) == [5, 1]


# ---------- per-failure evaluation ----------

def test_alarm_before_failure_gives_positive_lead_time():
    alarms = day_of_alarms("2020-01-01 10:00", "2020-01-01 11:00")
    failures = [("2020-01-01 10:30", "2020-01-01 12:00")]

    result = evaluate.evaluate_failures(alarms, failures=failures, early_hours=6)
    row = result.iloc[0]

    assert row["caught"]
    assert row["first_alarm"] == pd.Timestamp("2020-01-01 10:00")
    assert row["lead_time_h"] == 0.5                        # 30 minutes early


def test_failure_without_alarm_is_not_caught():
    alarms = day_of_alarms("2020-01-01 01:00", "2020-01-01 02:00")
    failures = [("2020-01-01 20:00", "2020-01-01 21:00")]   # far away from the alarm

    result = evaluate.evaluate_failures(alarms, failures=failures, early_hours=6)
    assert not result.iloc[0]["caught"]


def test_episode_start_shows_alarm_that_began_before_the_window():
    # Alarm on from 03:00, failure at 10:00 -> window starts at 04:00
    alarms = day_of_alarms("2020-01-01 03:00", "2020-01-01 10:00")
    failures = [("2020-01-01 10:00", "2020-01-01 11:00")]

    row = evaluate.evaluate_failures(alarms, failures=failures, early_hours=6).iloc[0]

    assert row["lead_time_h"] == 6.0                        # capped at the window start
    assert row["episode_start"] == pd.Timestamp("2020-01-01 03:00")
    assert row["alarm_on_since_h"] == 7.0                   # the real story


# ---------- false alarms ----------

def test_only_episodes_away_from_failures_are_false():
    episodes = pd.DataFrame({
        "start": pd.to_datetime(["2020-01-01 09:00", "2020-01-01 20:00"]),
        "end":   pd.to_datetime(["2020-01-01 09:30", "2020-01-01 20:30"]),
        "minutes": [30, 30],
    })
    failures = [("2020-01-01 12:00", "2020-01-01 13:00")]   # window: 06:00 to 16:00

    false_eps = evaluate.false_alarm_episodes(episodes, failures=failures,
                                              early_hours=6, post_buffer="3h")

    assert len(false_eps) == 1
    assert false_eps.iloc[0]["start"] == pd.Timestamp("2020-01-01 20:00")