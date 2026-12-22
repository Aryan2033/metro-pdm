"""Check the database connection: write, read back, write again (no duplicates), clean up.

Start the database first:  docker compose up -d
Then:                       python3 scripts/check_db.py
"""

import pandas as pd

from pdm import db

CHECK_RUN_ID = "db-check"


def main():
    results = pd.DataFrame(
        {"score": [0.1, 0.2, 2.5], "above_threshold": [False, False, True],
         "alarm": [False, False, True]},
        index=pd.date_range("2020-07-15 13:55", periods=3, freq="1min"),
    )

    with db.connect() as conn:
        db.save_predictions(conn, results, model="check", run_id=CHECK_RUN_ID, threshold=1.0)
        db.save_predictions(conn, results, model="check", run_id=CHECK_RUN_ID, threshold=1.0)  # again

        back = db.read_predictions(conn, CHECK_RUN_ID)
        print(back)
        print(f"\nRows stored after writing twice: {len(back)} (should be 3)")

        with conn.cursor() as cur:
            cur.execute("DELETE FROM predictions WHERE model_run_id = %s", (CHECK_RUN_ID,))
        conn.commit()
        print("Check rows deleted.")


if __name__ == "__main__":
    main()