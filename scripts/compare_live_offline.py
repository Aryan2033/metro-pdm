"""Compare the predictions stored by the stream (Postgres) with the offline Phase 1 results.

Run after replay_stream.py, with the database running:
    python3 scripts/compare_live_offline.py
"""

import json

import pandas as pd

from pdm import config, db, evaluate

pd.set_option("display.width", 200)

START = "2020-07-14 00:00"
END = "2020-07-15 23:59"


def main():
    info = json.loads(config.MODEL_INFO.read_text())

    # Live: what the stream stored in Postgres
    with db.connect() as conn:
        live = db.read_predictions(conn, info["mlflow_run_id"])
    live = live.loc[START:END]

    # Offline: what run_baseline.py computed in Phase 1
    offline = pd.read_parquet(config.RESULTS_DIR / f"{info['model']}_scores.parquet")
    offline = offline.loc[START:END]

    # 1. Which minutes are where?
    both = live.index.intersection(offline.index)
    only_live = live.index.difference(offline.index)
    only_offline = offline.index.difference(live.index)
    print(f"Minutes live: {len(live)} | offline: {len(offline)} | in both: {len(both)}")
    print(f"Only live: {len(only_live)} | only offline: {len(only_offline)}")
    if len(only_live) or len(only_offline):
        print("  first few only live:   ", list(only_live[:5]))
        print("  first few only offline:", list(only_offline[:5]))

    # 2. How different are the scores?
    score_diff = (live.loc[both, "score"] - offline.loc[both, "score"]).abs()
    print(f"\nLargest score difference: {score_diff.max():.2e}")
    print(f"Mean score difference:    {score_diff.mean():.2e}")

    # 3. How many alarm minutes differ?
    alarm_differs = live.loc[both, "alarm"].astype(bool) != offline.loc[both, "alarm"].astype(bool)
    print(f"\nAlarm minutes that differ: {alarm_differs.sum()}")
    if alarm_differs.any():
        side_by_side = pd.DataFrame({
            "live_score": live.loc[both, "score"], "offline_score": offline.loc[both, "score"],
            "live_alarm": live.loc[both, "alarm"], "offline_alarm": offline.loc[both, "alarm"],
        })[alarm_differs]
        print(side_by_side)

    # 4. Do the alarm episodes match?
    print("\nLive alarm episodes:")
    print(evaluate.alarm_episodes(live["alarm"].astype(bool)).to_string(index=False))
    print("\nOffline alarm episodes:")
    print(evaluate.alarm_episodes(offline["alarm"].astype(bool)).to_string(index=False))


if __name__ == "__main__":
    main()