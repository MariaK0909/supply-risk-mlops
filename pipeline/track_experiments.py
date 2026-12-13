
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
import numpy as np

from mlflow.models import infer_signature
from pipeline.features import BASE_FEATURES


ROOT = Path(__file__).resolve().parents[1]

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "Supply Risk Predictor"

MODEL_NAMES = [
    "baseline_v1",
    "candidate_v2"
]


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def get_git_commit():

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()


def track_experiments():

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    git_commit = get_git_commit()

    train_path = ROOT / "data" / "train_v1.csv"
    eval_path = ROOT / "eval" / "eval_v1.csv"

    validation_metrics = pd.read_csv(
        ROOT / "artifacts" / "validation_metrics.csv"
    )

    example = pd.read_csv(
        train_path
    )[BASE_FEATURES].head(3)

    run_ids = {}

    for model_name in MODEL_NAMES:

        model = joblib.load(
            ROOT / "models" / f"{model_name}.joblib"
        )

        metrics_path = (
            ROOT / "artifacts"
            / f"{model_name}_eval_metrics.json"
        )

        gate_path = (
            ROOT / "artifacts"
            / f"{model_name}_gate_report.json"
        )

        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)

        with open(gate_path, encoding="utf-8") as f:
            gate = json.load(f)

        with mlflow.start_run(
            run_name=model_name
        ) as run:

            # Model parameters
            classifier = model.named_steps["classifier"]

            mlflow.log_params({
                "algorithm": type(classifier).__name__,
                "seed": 42,
                "train_samples": 1600,
                "validation_samples": 400,
                "horizon_days": 14,
                "feature_version": (
                    "v1" if model_name == "baseline_v1"
                    else "v2"
                )
            })

            mlflow.log_params(
                classifier.get_params()
            )

            # Evaluation metrics
            for key, value in metrics.items():

                if isinstance(value, (int, float)):
                    mlflow.log_metric(
                        f"eval_{key}", value
                    )

            # Validation metrics
            row = validation_metrics[
                validation_metrics["model"] == model_name
            ].iloc[0]

            for key in [
                "accuracy", "precision", "recall", "f1"
            ]:
                mlflow.log_metric(
                    f"validation_{key}",
                    float(row[key])
                )

            # Lineage and environment
            mlflow.set_tags({
                "model_version": model_name,
                "git_commit": git_commit,
                "data_version": "v1",
                "eval_version": "v1",
                "data_hash": file_hash(train_path),
                "eval_hash": file_hash(eval_path),
                "python_version": platform.python_version(),
                "sklearn_version": sklearn.__version__,
                "pandas_version": pd.__version__,
                "numpy_version": np.__version__,
                "mlflow_version": mlflow.__version__,
                "quality_gate": (
                    "PASS" if gate["passed"] else "FAIL"
                ),
                "training_command": "python -m pipeline.train",
                "evaluation_command": "python -m pipeline.evaluate"
            })

            # Evaluation artifacts
            mlflow.log_artifact(str(metrics_path))
            mlflow.log_artifact(str(gate_path))

            mlflow.log_artifact(str(
                ROOT / "artifacts"
                / f"{model_name}_eval_details.csv"
            ))

            mlflow.log_artifact(str(
                ROOT / "artifacts"
                / "validation_metrics.csv"
            ))

            mlflow.log_artifact(str(
                ROOT / "requirements.txt"
            ))

            # Model signature
            signature = infer_signature(
                example,
                model.predict(example)
            )


            # Save trained model to MLflow
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=example,
                code_paths=[str(ROOT / "pipeline")],
                skops_trusted_types=(
                    [
                        "pipeline.features.add_features",
                        "sklearn.tree._tree.Tree"
                    ]
                    if model_name == "candidate_v2"
                    else []
                )
            )

            run_ids[model_name] = {
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
                "quality_gate": gate["passed"]
            }


            print(f"\nTracked: {model_name}")
            print(f"Run ID: {run.info.run_id}")
            print(f"Model URI: {model_info.model_uri}")

    output_path = ROOT / "artifacts" / "mlflow_runs.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(run_ids, f, indent=4)

    print("\nAll experiments tracked successfully")


if __name__ == "__main__":
    track_experiments()
