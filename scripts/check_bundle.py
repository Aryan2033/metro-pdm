"""Check that the exported bundle + score_minutes() reproduce the Phase 1 scores.

Run from the project root (after run_baseline.py and export_model.py):
    python3 scripts/check_bundle.py
"""

import json

import pandas as pd

from pdm import config, data, serving


def main():
    info = json.loads(config.MODEL_INFO.read_text())
    name = info["model"]
    bundle = serving.load_bundle()

    minute = data.load_minute_data()
    result = serving.score_minutes(bundle, minute)

    saved = pd.read_parquet(config.RESULTS_DIR / f"{name}_scores.parquet")

    # Compare on the test period. Skip the first hour: the alarm rule there
    # looks back into March in score_minutes, but not in run_baseline.
    common = saved.index.intersection(result.index)
    common = common[common >= pd.Timestamp("2020-04-01 01:00")]

    score_diff = (result.loc[common, "score"] - saved.loc[common, "score"]).abs().max()
    alarm_mismatches = (result.loc[common, "alarm"] != saved.loc[common, "alarm"]).sum()

    print(f"Model: {name} (run {info['mlflow_run_id']})")
    print(f"Minutes compared:        {len(common)}")
    print(f"Largest score difference: {score_diff:.2e}")
    print(f"Alarm minutes that differ: {alarm_mismatches}")


if __name__ == "__main__":
    main()