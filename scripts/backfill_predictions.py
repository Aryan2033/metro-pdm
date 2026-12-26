"""Write readings and predictions for the whole test period into Postgres in one batch.

Uses serving.score_minutes(), the same function the API uses; Phase 3 showed that
this gives the same results as the live stream (score difference 1e-14, 0 alarm differences).

Start the database first:  docker compose up -d db
Then:                       python3 scripts/backfill_predictions.py
"""

import json
import time

from pdm import client, config, data, db, serving

START = config.TRAIN_END        # from 1 April 2020: the test period


def main():
    info = json.loads(config.MODEL_INFO.read_text())
    bundle = serving.load_bundle()

    minute = data.load_minute_data()

    # Score ALL minutes, so the first April minutes already have their 60 minutes of history
    t0 = time.time()
    results = serving.score_minutes(bundle, minute).loc[START:]
    readings = minute.loc[START:, client.COLUMNS]
    print(f"Scored {len(results)} minutes in {time.time() - t0:.1f} s")

    with db.connect() as conn:
        t0 = time.time()
        n_readings = db.save_readings(conn, readings)
        n_predictions = db.save_predictions(conn, results, info["model"],
                                            info["mlflow_run_id"], bundle["threshold"])
        print(f"Wrote {n_readings} readings and {n_predictions} predictions "
              f"in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()