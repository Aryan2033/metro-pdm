"""Tests for the FastAPI service, using a model trained on fake data."""

import json

import pytest
from fastapi.testclient import TestClient

from pdm import api, fake_data, serving

COLUMNS = ["COMP", "Motor_current", "Reservoirs", "Oil_temperature"]


@pytest.fixture
def client(fake_bundle, tmp_path, monkeypatch):
    """Start the API with a fake-data model instead of the real one in models/."""
    bundle_path = tmp_path / "bundle.joblib"
    serving.save_bundle(fake_bundle, bundle_path)

    info_path = tmp_path / "model_info.json"
    info_path.write_text(json.dumps({"model": "pca", "mlflow_run_id": "test", "git_commit": "test"}))

    monkeypatch.setenv("PDM_MODEL_BUNDLE", str(bundle_path))
    monkeypatch.setenv("PDM_MODEL_INFO", str(info_path))

    with TestClient(api.app) as test_client:     # runs the lifespan: loads the fake model
        yield test_client


def payload(minute, start, end):
    """Turn a slice of 1-minute data into the JSON body the API expects."""
    rows = minute.loc[start:end, COLUMNS].astype(float).reset_index()
    rows["timestamp"] = rows["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return {"readings": rows.to_dict(orient="records")}


# ---------- normal use ----------

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model"] == "pca"
    assert len(info["feature_columns"]) == 14
    assert info["threshold"] > 0


def test_leak_data_raises_an_alarm(client, fake_minute):
    # 2 h before the fake leak starts (12:00) until 2 h into it
    body = payload(fake_minute, "2020-01-02 10:00", "2020-01-02 14:00")
    response = client.post("/score", json=body)

    assert response.status_code == 200
    answer = response.json()
    assert answer["latest_alarm"] is True
    assert answer["minutes_scored"] < answer["minutes_received"]   # first minutes lack history


# ---------- bad or unusual input ----------

def test_too_little_history_gives_clear_422(client, fake_minute):
    body = payload(fake_minute, "2020-01-02 10:00", "2020-01-02 10:09")   # 10 minutes only
    response = client.post("/score", json=body)

    assert response.status_code == 422
    assert "Not enough history" in response.json()["detail"]


def test_text_instead_of_number_gives_422(client):
    body = {"readings": [{"timestamp": "2020-01-02T10:00:00", "COMP": "on",
                          "Motor_current": 5.8, "Reservoirs": 8.5, "Oil_temperature": 70.0}]}
    assert client.post("/score", json=body).status_code == 422


def test_empty_list_gives_422(client):
    assert client.post("/score", json={"readings": []}).status_code == 422


def test_shuffled_readings_give_the_same_answer(client, fake_minute):
    body = payload(fake_minute, "2020-01-02 10:00", "2020-01-02 14:00")
    shuffled = {"readings": list(reversed(body["readings"]))}

    sorted_answer = client.post("/score", json=body).json()
    shuffled_answer = client.post("/score", json=shuffled).json()
    assert sorted_answer == shuffled_answer
 