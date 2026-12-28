"""Integration tests for the Postgres functions. Skipped if no database is running.

Start the database first:  docker compose up -d db
Run only these:            pytest -m integration
"""
import os
import pandas as pd
import psycopg
import pytest

from pdm import db

pytestmark = pytest.mark.integration      # every test in this file is an integration test

TEST_RUN_ID = "pytest-run"
TEST_START = "1999-01-01 00:00"           # far away from the real 2020 data


@pytest.fixture
def conn():
    """A database connection; skip the test if Postgres isn't running. Cleans up afterwards."""
    try:
        connection = db.connect(timeout=2)
    except psycopg.OperationalError:
        if os.environ.get("PDM_REQUIRE_DB"):
            raise          # in CI: a missing database is an error, not a reason to skip
        pytest.skip("Postgres is not running (start it with: docker compose up -d db)")

    yield connection

    # Clean-up runs even if the test failed
    with connection.cursor() as cur:
        cur.execute("DELETE FROM predictions WHERE model_run_id = %s", (TEST_RUN_ID,))
        cur.execute("DELETE FROM sensor_readings WHERE minute_ts < '2000-01-01'")
        cur.execute("DELETE FROM feature_drift WHERE week_start < '2000-01-01'")
    connection.commit()
    connection.close()


def make_results(n=3):
    return pd.DataFrame(
        {"score": [0.1 * i for i in range(n)],
         "above_threshold": [False] * (n - 1) + [True],
         "alarm": [False] * (n - 1) + [True]},
        index=pd.date_range(TEST_START, periods=n, freq="1min"),
    )


def test_saving_predictions_twice_gives_no_duplicates(conn):
    results = make_results()
    db.save_predictions(conn, results, "pca", TEST_RUN_ID, threshold=1.0)
    db.save_predictions(conn, results, "pca", TEST_RUN_ID, threshold=1.0)

    back = db.read_predictions(conn, TEST_RUN_ID)
    assert len(back) == 3


def test_saving_again_updates_the_values(conn):
    results = make_results()
    db.save_predictions(conn, results, "pca", TEST_RUN_ID, threshold=1.0)

    changed = results.copy()
    changed["score"] = 9.9
    db.save_predictions(conn, changed, "pca", TEST_RUN_ID, threshold=1.0)

    back = db.read_predictions(conn, TEST_RUN_ID)
    assert (back["score"] == 9.9).all()


def test_readings_are_stored_once(conn):
    minute = pd.DataFrame(
        {"COMP": [1.0, 0.0], "Motor_current": [0.04, 5.8],
         "Reservoirs": [9.0, 8.5], "Oil_temperature": [60.0, 61.0]},
        index=pd.date_range(TEST_START, periods=2, freq="1min"),
    )
    db.save_readings(conn, minute)
    db.save_readings(conn, minute)

    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM sensor_readings WHERE minute_ts < '2000-01-01'")
        count = cur.fetchone()[0]
    assert count == 2

def test_saving_drift_twice_gives_no_duplicates(conn):
    result = pd.DataFrame({
        "feature": ["a", "b"], "drift_score": [0.5, 2.0], "threshold": [1.0, 1.0],
        "drifted": [False, True], "reference_mean": [0.0, 0.0], "current_mean": [0.1, 0.4],
    })
    week = pd.Timestamp("1999-01-04")

    db.save_drift(conn, week, result)
    db.save_drift(conn, week, result)

    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM feature_drift WHERE week_start = %s", (week.to_pydatetime(),))
        assert cur.fetchone()[0] == 2
