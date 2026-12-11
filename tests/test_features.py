"""Tests for the rolling-window features."""

import pandas as pd

from pdm import features


def make_minute_table(comp, start="2020-01-01"):
    """Helper: a small 1-minute table. COMP = 0 means pumping, 1 means not pumping."""
    index = pd.date_range(start, periods=len(comp), freq="1min")
    pumping = [c == 0 for c in comp]
    return pd.DataFrame({
        "COMP": comp,
        "Motor_current": [5.8 if p else 0.04 for p in pumping],
        "Reservoirs": [8.5] * len(comp),
        "Oil_temperature": [70.0] * len(comp),
    }, index=index)


def test_features_do_not_use_future_data(fake_minute):
    cut = fake_minute.index[len(fake_minute) // 2]          # a time in the middle
    original = features.make_features(fake_minute)

    # Change EVERYTHING after the cut to crazy values
    changed_input = fake_minute.copy()
    after = changed_input.index > cut
    changed_input.loc[after] = changed_input.loc[after] * 10 + 99
    changed = features.make_features(changed_input)

    # Features up to the cut must be exactly the same
    pd.testing.assert_frame_equal(original.loc[:cut], changed.loc[:cut])


def test_always_pumping_gives_full_pump_frac_and_no_switches():
    minute = make_minute_table([0.0] * 60)                 # pumping for 60 minutes
    feats = features.make_features(minute, windows=["30min"])
    last = feats.iloc[-1]

    assert last["pump_frac_30min"] == 1.0
    assert last["pump_switches_30min"] == 0.0
    assert last["motor_off_frac_30min"] == 0.0


def test_switch_across_a_data_gap_is_not_counted():
    # 20 min not pumping, then a gap of 2 h 40 min, then 20 min pumping
    before = make_minute_table([1.0] * 20, start="2020-01-01 00:00")
    after = make_minute_table([0.0] * 20, start="2020-01-01 03:00")
    with_gap = pd.concat([before, after])

    feats = features.make_features(with_gap, windows=["30min"])
    assert feats["pump_switches_30min"].iloc[-1] == 0.0

    # Control: the same values WITHOUT a gap do count one switch
    no_gap = make_minute_table([1.0] * 20 + [0.0] * 20)
    feats = features.make_features(no_gap, windows=["30min"])
    assert feats["pump_switches_30min"].iloc[-1] == 1.0