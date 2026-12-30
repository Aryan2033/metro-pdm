"""Prefect flow: retrain the PCA detector, run the gate, promote only if it passes.

Run in the flows environment, from the project root:
    source .venv-flows/bin/activate
    python flows/retrain_flow.py            # one run, train_end = 2020-05-01
    python flows/retrain_flow.py replay     # monthly replay: May, June, July, August
    python flows/retrain_flow.py serve      # register the monthly schedule and wait for runs
"""

import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from pdm import config, data, features, models, retrain, serving

EXPERIMENT = "metro-pdm-retraining"
SIM_DIR = config.MODELS_DIR / "retrain_sim"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=config.PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


@task(cache_policy=NO_CACHE)
def load_features():
    minute = data.remove_frozen(data.load_minute_data())
    return features.make_features(minute)


@task(cache_policy=NO_CACHE)
def train_candidate(train):
    detector = models.PCADetector().fit(train)
    threshold = float(models.fit_threshold(detector.score(train)))
    return {"detector": detector, "threshold": threshold, "feature_columns": list(train.columns)}


@task(cache_policy=NO_CACHE)
def evaluate_bundle(bundle, window, past):
    det, thr, cols = bundle["detector"], bundle["threshold"], bundle["feature_columns"]
    return {
        "threshold": thr,
        "feature_columns": cols,
        "window": retrain.evaluate_on(det, thr, window[cols]),
        "past": retrain.evaluate_on(det, thr, past[cols]),
    }


@task(cache_policy=NO_CACHE)
def log_to_mlflow(train_end, train_rows, cand_eval, cur_eval, ref_eval, promoted, reasons, bundle):
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"retrain-{train_end}") as run:
        mlflow.set_tags({"git_commit": git_commit(), "promoted": str(promoted)})
        mlflow.log_params({"train_end": train_end, "train_rows": train_rows,
                           "gate_reasons": "; ".join(reasons) or "passed"})
        metrics = {}
        for name, ev in [("candidate", cand_eval), ("current", cur_eval), ("reference", ref_eval)]:
            metrics[f"{name}_threshold"] = ev["threshold"]
            for part in ["window", "past"]:
                for key, value in ev[part].items():
                    metrics[f"{name}_{part}_{key}"] = value
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_bundle.joblib"
            joblib.dump(bundle, path)
            mlflow.log_artifact(str(path), artifact_path="model")
        return run.info.run_id


@task(cache_policy=NO_CACHE)
def promote(bundle, models_dir, run_id, train_end):
    bundle_path = models_dir / config.MODEL_BUNDLE.name
    info_path = models_dir / config.MODEL_INFO.name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    # keep the old model, so a bad promotion can be rolled back
    archive = models_dir / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    for path in [bundle_path, info_path]:
        if path.exists():
            shutil.copy(path, archive / f"{stamp}_{path.name}")

    serving.save_bundle(bundle, bundle_path)
    info = {"model": "pca", "mlflow_run_id": run_id, "git_commit": git_commit(),
            "train_end": train_end,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    info_path.write_text(pd.Series(info).to_json(indent=2))


@flow(name="retrain-pca", log_prints=True)
def retrain_flow(train_end: str = "2020-05-01", models_dir: str = str(SIM_DIR)):
    logger = get_run_logger()
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # the "current" model: on the very first run, start from the served one
    current_path = models_dir / config.MODEL_BUNDLE.name
    if not current_path.exists():
        shutil.copy(config.MODEL_BUNDLE, current_path)
        shutil.copy(config.MODEL_INFO, models_dir / config.MODEL_INFO.name)
        logger.info(f"Started {models_dir} from the served model")
    current = serving.load_bundle(current_path)
    reference = serving.load_bundle(config.MODEL_BUNDLE)   # the hand-validated model in models/

    feats = load_features()
    train, window = retrain.split_by_date(feats, train_end)
    past = feats[feats.index < pd.Timestamp(train_end)]
    if window.empty:
        raise ValueError(f"No data after {train_end} to evaluate on")

    # clean the training data with the current model: drop its alarm episodes (±2 h)
    cols = current["feature_columns"]
    flagged = retrain.flagged_mask(current["detector"], current["threshold"], train[cols])
    logger.info(f"Removed {flagged.sum():,} of {len(train):,} training minutes flagged by the current model")
    train = train[~flagged]

    candidate = train_candidate(train)
    cand_eval = evaluate_bundle(candidate, window, past)
    cur_eval = evaluate_bundle(current, window, past)
    ref_eval = evaluate_bundle(reference, window, past)

    promoted, reasons = retrain.decide(cand_eval, cur_eval, ref_eval)
    run_id = log_to_mlflow(train_end, len(train), cand_eval, cur_eval, ref_eval,
                           promoted, reasons, candidate)
    if promoted:
        promote(candidate, models_dir, run_id, train_end)

    w, c = cand_eval["window"], cur_eval["window"]
    print(f"train_end {train_end}: {'PROMOTED' if promoted else 'KEPT current'} | "
          f"leaks {w['caught']}/{w['leaks']} | FA/week candidate {w['false_alarms_per_week']:.2f} "
          f"vs current {c['false_alarms_per_week']:.2f} / reference {ref_eval['window']['false_alarms_per_week']:.2f}"
          f" | past leaks {cand_eval['past']['caught']}/{cand_eval['past']['leaks']}"
          + ("" if promoted else f" | reasons: {'; '.join(reasons)}"))
    return {"train_end": train_end, "promoted": promoted, "reasons": reasons}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "once"

    if mode == "replay":
        for month in ["2020-05-01", "2020-06-01", "2020-07-01", "2020-08-01"]:
            retrain_flow(train_end=month)

    elif mode == "serve":
        # 03:00 on the 1st of every month. Our data ends in 2020, so "today" is fixed;
        # in production train_end would be the current date.
        retrain_flow.serve(
            name="monthly-retrain",
            cron="0 3 1 * *",
            parameters={"train_end": "2020-08-01"},
        )

    else:
        retrain_flow()