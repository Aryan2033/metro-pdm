-- Runs automatically the FIRST time the Postgres container starts with an empty volume.

-- One row per minute of input data (the 4 signals the model uses)
CREATE TABLE IF NOT EXISTS sensor_readings (
    minute_ts        TIMESTAMP        PRIMARY KEY,
    comp             DOUBLE PRECISION NOT NULL,
    motor_current    DOUBLE PRECISION NOT NULL,
    reservoirs       DOUBLE PRECISION NOT NULL,
    oil_temperature  DOUBLE PRECISION NOT NULL,
    inserted_at      TIMESTAMPTZ      NOT NULL DEFAULT now()
);

-- One row per minute per model run: what the deployed model said
CREATE TABLE IF NOT EXISTS predictions (
    minute_ts        TIMESTAMP        NOT NULL,
    model            TEXT             NOT NULL,
    model_run_id     TEXT             NOT NULL,
    score            DOUBLE PRECISION NOT NULL,
    threshold        DOUBLE PRECISION NOT NULL,
    above_threshold  BOOLEAN          NOT NULL,
    alarm            BOOLEAN          NOT NULL,
    scored_at        TIMESTAMPTZ      NOT NULL DEFAULT now(),
    PRIMARY KEY (minute_ts, model_run_id)
);

-- Makes "give me all alarms in a time range" fast
CREATE INDEX IF NOT EXISTS predictions_alarm_idx ON predictions (alarm, minute_ts);

-- One row per week per feature: how far the feature moved away from the training data
CREATE TABLE IF NOT EXISTS feature_drift (
    week_start       TIMESTAMP        NOT NULL,
    feature          TEXT             NOT NULL,
    drift_score      DOUBLE PRECISION NOT NULL,
    threshold        DOUBLE PRECISION NOT NULL,
    drifted          BOOLEAN          NOT NULL,
    reference_mean   DOUBLE PRECISION NOT NULL,
    current_mean     DOUBLE PRECISION NOT NULL,
    computed_at      TIMESTAMPTZ      NOT NULL DEFAULT now(),
    PRIMARY KEY (week_start, feature)
);