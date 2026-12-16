"""Export the model bundle of the newest MLflow run into models/ for serving.

Run from the project root (after train_mlflow.py):
    python3 scripts/export_model.py
"""

import json
import shutil
import tempfile
from datetime import datetime, timezone

import mlflow

from pdm import config

MODEL_TO_EXPORT = "pca"   # or "isolation_forest"


def main():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)

    # Newest run with this name in our experiment
    runs = mlflow.search_runs(
        experiment_names=[config.MLFLOW_EXPERIMENT],
        filter_string=f"tags.mlflow.runName = '{MODEL_TO_EXPORT}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit(f"No MLflow run named '{MODEL_TO_EXPORT}'. Run train_mlflow.py first.")
    run = runs.iloc[0]
    run_id = run["run_id"]

    # Download the bundle from MLflow and copy it to models/
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local_path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="model/model_bundle.joblib", dst_path=tmp)
        shutil.copy(local_path, config.MODEL_BUNDLE)

    # Record where it came from
    info = {
        "model": MODEL_TO_EXPORT,
        "mlflow_run_id": run_id,
        "git_commit": run.get("tags.git_commit", "unknown"),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    config.MODEL_INFO.write_text(json.dumps(info, indent=2))

    print(f"Exported {MODEL_TO_EXPORT} from run {run_id} to {config.MODEL_BUNDLE}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()