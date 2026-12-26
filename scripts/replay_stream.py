"""Replay historical data minute by minute through the API and store everything in Postgres.

Start the services first:   docker compose up -d
Then:                       python3 scripts/replay_stream.py
"""

import time

import httpx
import pandas as pd

from pdm import client, data, db

API_URL = "http://127.0.0.1:8000"
START = "2020-07-14 00:00"
END = "2020-07-15 23:59"
HISTORY = pd.Timedelta("120min")     # how much past data each request carries
SECONDS_PER_MINUTE = 0.0             # 0 = as fast as possible, 1.0 = 1 data minute per second


def main():
    minute = data.load_minute_data()[client.COLUMNS]
    stream = minute.loc[START:END]

    # Start "warm": the buffer already holds the 120 minutes before START
    start = pd.Timestamp(START)
    buffer = minute.loc[start - HISTORY : start - pd.Timedelta("1min")]

    with httpx.Client(base_url=API_URL, timeout=30) as http, db.connect() as conn:
        # Ask the API which model it serves, so every stored row says where it came from
        info = http.get("/model-info").json()
        model, run_id, threshold = info["model"], info["mlflow_run_id"], info["threshold"]
        print(f"Replaying {len(stream)} minutes, {START} to {END}")
        print(f"Model: {model} (run {run_id}), threshold {threshold:.3f}\n")

        stored = skipped = 0
        was_alarm = False

        for ts in stream.index:
            # 1-2. a new minute arrives -> into the buffer, keep only the last 120 minutes
            new = stream.loc[[ts]]
            buffer = pd.concat([buffer, new])
            buffer = buffer[buffer.index > ts - HISTORY]

            # 3. store the reading
            db.save_readings(conn, new)

            # 4. score the buffer
            response = http.post("/score", json=client.to_payload(buffer))
            if response.status_code == 422:          # not enough history (e.g. after a data gap)
                skipped += 1
                continue
            response.raise_for_status()               # any other error: stop and show it

            # 5. keep only the newest minute's result
            results = client.results_to_frame(response.json())
            if ts not in results.index:               # e.g. this minute was removed as frozen
                skipped += 1
                continue
            latest = results.loc[[ts]]

            # 6. store the prediction
            db.save_predictions(conn, latest, model, run_id, threshold)
            stored += 1

            # 7. report alarm changes, and progress now and then
            is_alarm = bool(latest["alarm"].iloc[0])
            if is_alarm and not was_alarm:
                print(f"{ts}  ALARM ON   (score {latest['score'].iloc[0]:.2f})")
            if was_alarm and not is_alarm:
                print(f"{ts}  alarm off")
            was_alarm = is_alarm

            if stored % 500 == 0:
                print(f"... {stored} minutes stored (now at {ts})")

            if SECONDS_PER_MINUTE > 0:
                time.sleep(SECONDS_PER_MINUTE)

    print(f"\nDone. Predictions stored: {stored} | minutes skipped: {skipped}")


if __name__ == "__main__":
    main()