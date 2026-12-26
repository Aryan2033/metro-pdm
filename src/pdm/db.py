"""Read and write the Postgres database (sensor readings and predictions).

Connection settings come from the environment variable PDM_DATABASE_URL;
the default matches docker-compose.yml.
"""

import os

import pandas as pd
import psycopg

DEFAULT_URL = "postgresql://pdm:pdm@localhost:5432/pdm"


def connect(timeout: int = 5):
    """Open a connection to the database. Gives up after `timeout` seconds."""
    url = os.environ.get("PDM_DATABASE_URL", DEFAULT_URL)
    return psycopg.connect(url, connect_timeout=timeout)


SAVE_READINGS_SQL = """
    INSERT INTO sensor_readings (minute_ts, comp, motor_current, reservoirs, oil_temperature)
    VALUES (%s, %s, %s, %s, %s)
    ON CONFLICT (minute_ts) DO NOTHING
"""

SAVE_PREDICTIONS_SQL = """
    INSERT INTO predictions
        (minute_ts, model, model_run_id, score, threshold, above_threshold, alarm)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (minute_ts, model_run_id) DO UPDATE SET
        score = EXCLUDED.score,
        threshold = EXCLUDED.threshold,
        above_threshold = EXCLUDED.above_threshold,
        alarm = EXCLUDED.alarm,
        scored_at = now()
"""


def save_readings(conn, minute: pd.DataFrame) -> int:
    """Store 1-minute readings (time index + COMP, Motor_current, Reservoirs, Oil_temperature)."""
    rows = [
        (ts.to_pydatetime(), float(r.COMP), float(r.Motor_current),
         float(r.Reservoirs), float(r.Oil_temperature))
        for ts, r in zip(minute.index, minute.itertuples())
    ]
    with conn.cursor() as cur:
        cur.executemany(SAVE_READINGS_SQL, rows)
    conn.commit()
    return len(rows)


def save_predictions(conn, results: pd.DataFrame, model: str,
                     run_id: str, threshold: float) -> int:
    """Store results from score_minutes()/the API (time index + score, above_threshold, alarm)."""
    rows = [
        (ts.to_pydatetime(), model, run_id, float(r.score), float(threshold),
         bool(r.above_threshold), bool(r.alarm))
        for ts, r in zip(results.index, results.itertuples())
    ]
    with conn.cursor() as cur:
        cur.executemany(SAVE_PREDICTIONS_SQL, rows)
    conn.commit()
    return len(rows)


def read_predictions(conn, run_id: str) -> pd.DataFrame:
    """All stored predictions of one model run, oldest first, with time as the index."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT minute_ts, score, above_threshold, alarm FROM predictions "
            "WHERE model_run_id = %s ORDER BY minute_ts",
            (run_id,),
        )
        rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=["minute_ts", "score", "above_threshold", "alarm"])
    return df.set_index("minute_ts")


SAVE_DRIFT_SQL = """
    INSERT INTO feature_drift
        (week_start, feature, drift_score, threshold, drifted, reference_mean, current_mean)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (week_start, feature) DO UPDATE SET
        drift_score = EXCLUDED.drift_score,
        threshold = EXCLUDED.threshold,
        drifted = EXCLUDED.drifted,
        reference_mean = EXCLUDED.reference_mean,
        current_mean = EXCLUDED.current_mean,
        computed_at = now()
"""


def save_drift(conn, week_start: pd.Timestamp, result: pd.DataFrame) -> int:
    """Store one week's drift result (one row per feature) from drift.feature_drift()."""
    rows = [
        (week_start.to_pydatetime(), r.feature, float(r.drift_score), float(r.threshold),
         bool(r.drifted), float(r.reference_mean), float(r.current_mean))
        for r in result.itertuples()
    ]
    with conn.cursor() as cur:
        cur.executemany(SAVE_DRIFT_SQL, rows)
    conn.commit()
    return len(rows)