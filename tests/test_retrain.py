import pandas as pd

from pdm import retrain

COLS = ["a", "b"]


def result(leaks=1, caught=1, fa=1.0):
    return {"leaks": leaks, "caught": caught, "alarm_episodes": 0, "false_alarms_per_week": fa}


def model(threshold=1.0, window=None, past=None, cols=COLS):
    return {"threshold": threshold, "feature_columns": cols,
            "window": window or result(), "past": past or result()}


def test_good_candidate_is_promoted():
    ok, reasons = retrain.decide(model(), model())
    assert ok and reasons == []


def test_missed_leak_blocks():
    ok, reasons = retrain.decide(model(window=result(leaks=1, caught=0)), model())
    assert not ok and "missed" in reasons[0]


def test_forgetting_a_past_leak_blocks():
    ok, reasons = retrain.decide(model(past=result(leaks=2, caught=1)), model())
    assert not ok and "past leak" in reasons[0]


def test_slightly_more_false_alarms_is_allowed():
    ok, _ = retrain.decide(model(window=result(fa=1.05)), model(window=result(fa=1.0)))
    assert ok


def test_clearly_more_false_alarms_blocks():
    ok, reasons = retrain.decide(model(window=result(fa=2.0)), model(window=result(fa=1.0)))
    assert not ok and "false alarms" in reasons[0]


def test_bad_threshold_and_columns_both_reported():
    ok, reasons = retrain.decide(model(threshold=float("nan"), cols=["x"]), model())
    assert not ok and len(reasons) == 2


def test_split_by_date_boundaries():
    idx = pd.date_range("2020-03-01", "2020-05-31 23:59", freq="1min")
    feats = pd.DataFrame({"a": 0.0}, index=idx)
    train, window = retrain.split_by_date(feats, "2020-04-01", failures=[], cleanup=[])
    assert train.index.max() < pd.Timestamp("2020-04-01")
    assert window.index.min() == pd.Timestamp("2020-04-01")
    assert window.index.max() < pd.Timestamp("2020-05-01")


class ColumnScore:
    """Fake detector: the score is simply column 'a'."""
    def score(self, X):
        return X["a"]


def test_flagged_mask_covers_alarm_episode_with_buffer():
    idx = pd.date_range("2020-01-01", periods=24 * 60, freq="1min")
    feats = pd.DataFrame({"a": 0.0}, index=idx)
    feats.loc["2020-01-01 12:00":"2020-01-01 12:30", "a"] = 10.0   # a 30-minute anomaly

    mask = retrain.flagged_mask(ColumnScore(), 1.0, feats, buffer="2h")
    flagged = feats.index[mask]

    assert flagged.min() <= pd.Timestamp("2020-01-01 10:30")   # buffer before
    assert flagged.max() >= pd.Timestamp("2020-01-01 14:00")   # buffer after
    assert not mask[0] and not mask[-1]                         # far away stays clean

def test_reference_stops_the_bar_from_dropping():
    # current already slipped to 0.45; reference is 0.23; candidate 0.68
    candidate = model(window=result(fa=0.68))
    current = model(window=result(fa=0.45))
    reference = model(window=result(fa=0.23))

    ok_without, _ = retrain.decide(candidate, current)            # old gate: allowed
    ok_with, reasons = retrain.decide(candidate, current, reference)
    assert ok_without
    assert not ok_with and "best of current/reference" in reasons[0]