"""Train both detectors on the Phase 1 setup and log everything to MLflow.

Run from the project root:
    python3 scripts/train_mlflow.py
Look at the results in the browser:
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
"""

import subprocess
import tempfile
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from pdm import config, data, evaluate, features, models

TRACKING_URI = f"sqlite:///{config.PROJECT_ROOT / 'mlflow.db'}"
EXPERIMENT_NAME = "metro-pdm-baselines"
MINUTES_PER_WEEK = 7 * 24 * 60


def git_commit() -> str:
    """Short hash of the current git commit, so every run points to its code."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      cwd=config.PROJECT_ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def model_params(detector) -> dict:
    """The settings of each model type."""
    if detector.name == "isolation_forest":
        return {"n_estimators": detector.model.n_estimators,
                "random_state": detector.model.random_state}
    return {"pca_variance_kept": detector.pca.n_components}


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Same data steps as run_baseline.py
    minute = data.remove_frozen(data.load_minute_data())
    feats = features.make_features(minute)
    train, test = data.split_train_test(feats)
    in_failure = data.in_periods(test.index, config.FAILURES)
    weeks_with_data = len(test) / MINUTES_PER_WEEK

    for detector in [models.IsolationForestDetector(), models.PCADetector()]:
        with mlflow.start_run(run_name=detector.name):

            # ---- tags and params: what code and which settings ----
            mlflow.set_tags({"git_commit": git_commit(), "phase": "1-baseline"})
            mlflow.log_params({
                "model": detector.name,
                "train_end": config.TRAIN_END,
                "feature_windows": ",".join(config.FEATURE_WINDOWS),
                "train_cleanup_episodes": len(config.TRAIN_EXCLUDE),
                "frozen_min_minutes": config.FROZEN_MIN_MINUTES,
                "alarm_percentile": config.ALARM_PERCENTILE,
                "alarm_rule": f"{config.ALARM_MIN_HITS} of {config.ALARM_WINDOW} min",
                "train_rows": len(train),
                **model_params(detector),
            })

            # ---- train and evaluate (same as Phase 1) ----
            detector.fit(train)
            threshold = models.fit_threshold(detector.score(train))
            scores = detector.score(test)

            alarms = evaluate.alarm_minutes(scores, threshold)
            events = evaluate.evaluate_failures(alarms)
            episodes = evaluate.alarm_episodes(alarms)
            false_eps = evaluate.false_alarm_episodes(episodes)

            if detector.name == "pca":
                mlflow.log_param("pca_components_kept", detector.pca.n_components_)

            # ---- metrics: what came out ----
            metrics = {
                "threshold": threshold,
                "events_detected": int(events["caught"].sum()),
                "leak_minute_share_above": float((scores > threshold)[in_failure].mean()),
                "alarm_episodes": len(episodes),
                "false_alarm_episodes": len(false_eps),
                "false_alarms_per_week": evaluate.false_alarms_per_week(false_eps, test.index),
                "false_alarms_per_week_with_data": len(false_eps) / weeks_with_data,
            }
            for i, lead in enumerate(events["lead_time_h"], start=1):
                if pd.notna(lead):                       # a missed leak has no lead time
                    metrics[f"lead_time_h_leak{i}"] = float(lead)
            mlflow.log_metrics(metrics)

            # ---- artifacts: files this run produced ----
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                events.to_csv(tmp / "events.csv", index=False)
                false_eps.to_csv(tmp / "false_alarms.csv", index=False)
                mlflow.log_artifact(str(tmp / "events.csv"), artifact_path="evaluation")
                mlflow.log_artifact(str(tmp / "false_alarms.csv"), artifact_path="evaluation")

                # The trained model + everything needed to use it later
                bundle = {
                    "detector": detector,
                    "threshold": threshold,
                    "feature_columns": list(train.columns),
                }
                joblib.dump(bundle, tmp / "model_bundle.joblib")
                mlflow.log_artifact(str(tmp / "model_bundle.joblib"), artifact_path="model")

            print(f"{detector.name}: events {metrics['events_detected']}/4, "
                  f"false alarms/week {metrics['false_alarms_per_week']:.2f}")


if __name__ == "__main__":
    main()