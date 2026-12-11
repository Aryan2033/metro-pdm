"""Tests for loading, resampling, frozen-data detection and period masks."""

import numpy as np
import pandas as pd

from pdm import data


def test_load_raw_csv_cleans_the_table(fake_csv):
    df = data.load_raw_csv(fake_csv)

    assert not any(col.startswith("Unnamed") for col in df.columns)   # index column dropped
    assert list(df.columns) == data.SENSOR_COLS                        # exactly our sensor columns
    assert isinstance(df.index, pd.DatetimeIndex)                      # time is the index
    assert df.index.is_monotonic_increasing                            # sorted by time
    assert (df.dtypes == "float32").all()                              # memory-saving type


def test_resample_takes_the_mean_and_drops_empty_minutes():
    times = pd.to_datetime(["2020-01-01 00:00:00",
                            "2020-01-01 00:00:30",
                            "2020-01-01 00:02:10"])
    df = pd.DataFrame({"x": [1.0, 3.0, 7.0]}, index=times)

    out = data.resample_to_minutes(df)

    # 00:00 -> mean(1, 3) = 2 ; 00:01 has no data -> dropped ; 00:02 -> 7
    assert list(out["x"]) == [2.0, 7.0]


def make_minutes(values, start="2020-01-01"):
    """Helper: put a list of oil temperatures on a 1-minute time index."""
    index = pd.date_range(start, periods=len(values), freq="1min")
    return pd.DataFrame({"Oil_temperature": values}, index=index)


def test_find_frozen_marks_long_constant_runs():
    values = [60.0] * 40 + list(np.linspace(60.5, 61.5, 20))   # 40 stuck minutes, then changing
    frozen = data.find_frozen(make_minutes(values), min_minutes=30)

    assert frozen[:40].all()        # the 40 stuck minutes are frozen
    assert not frozen[40:].any()    # the changing minutes are not


def test_find_frozen_ignores_short_constant_runs():
    values = [60.0] * 10 + list(np.linspace(60.5, 61.5, 20))   # only 10 equal minutes
    frozen = data.find_frozen(make_minutes(values), min_minutes=30)

    assert not frozen.any()


def test_in_periods_with_buffer():
    index = pd.date_range("2020-01-01 00:00", periods=5, freq="1h")   # 00, 01, 02, 03, 04 o'clock
    mask = data.in_periods(index, [("2020-01-01 02:00", "2020-01-01 02:00")], buffer="1h")

    assert list(mask) == [False, True, True, True, False]   # 02:00 plus/minus 1 h