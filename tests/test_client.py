"""Tests for the API client helpers (table <-> JSON)."""

import pandas as pd

from pdm import client


def test_to_payload_gives_one_record_per_minute(fake_minute):
    minute = fake_minute.iloc[:3]
    body = client.to_payload(minute)

    assert len(body["readings"]) == 3
    first = body["readings"][0]
    assert set(first) == {"timestamp", *client.COLUMNS}          # exactly these keys
    assert first["timestamp"] == "2020-01-01T00:00:00"           # ISO text, no timezone
    assert all(isinstance(first[c], float) for c in client.COLUMNS)  # plain floats for JSON


def test_results_to_frame_reads_the_api_answer():
    answer = {"results": [
        {"timestamp": "2020-01-01T01:00:00", "score": 0.5, "above_threshold": False, "alarm": False},
        {"timestamp": "2020-01-01T01:01:00", "score": 2.0, "above_threshold": True, "alarm": True},
    ]}
    df = client.results_to_frame(answer)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert list(df["alarm"]) == [False, True]


def test_results_to_frame_handles_an_empty_answer():
    df = client.results_to_frame({"results": []})
    assert df.empty
    assert list(df.columns) == ["score", "above_threshold", "alarm"]