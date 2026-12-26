"""Helpers for programs that CALL the API: build the request JSON, read the answer."""

import pandas as pd

COLUMNS = ["COMP", "Motor_current", "Reservoirs", "Oil_temperature"]


def to_payload(minute: pd.DataFrame) -> dict:
    """1-minute table (time index named 'timestamp') -> JSON body for POST /score."""
    rows = minute[COLUMNS].astype(float).reset_index()
    rows["timestamp"] = rows["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return {"readings": rows.to_dict(orient="records")}


def results_to_frame(answer: dict) -> pd.DataFrame:
    """JSON answer of POST /score -> table with time index and score, above_threshold, alarm."""
    df = pd.DataFrame(answer["results"])
    if df.empty:
        return pd.DataFrame(columns=["score", "above_threshold", "alarm"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.set_index("timestamp")