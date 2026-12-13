
import json
import os
from pathlib import Path

import mlflow

from mlflow import MlflowClient
from pipeline.quality_gate import check_quality


ROOT = Path(__file__).resolve().parents[1]

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

REGISTERED_MODEL_NAME = "SupplyRiskClassifier"


def publish_models():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    with open(
        ROOT / "artifacts" / "mlflow_runs.json",
        encoding="utf-8"
    ) as f:
        runs = json.load(f)

    with open(
        ROOT / "eval" / "quality_gate.json",
        encoding="utf-8"
    ) as f:
        thresholds = json.load(f)

    # Validate both models before publishing
    for model_name in ["baseline_v1", "candidate_v2"]:

        metrics_path = (
            ROOT / "artifacts"
            / f"{model_name}_eval_metrics.json"
        )

        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)

        passed, checks = check_quality(
            metrics, thresholds
        )

        run = client.get_run(
            runs[model_name]["run_id"]
        )

        if (
            not passed
            or not runs[model_name]["quality_gate"]
            or run.info.status != "FINISHED"
            or run.data.tags.get("quality_gate") != "PASS"
        ):
            raise RuntimeError(
                f"Release blocked: {model_name}"
            )

        for key in ["f1", "recall", "invalid_pass_rate"]:
            if run.data.metrics.get(f"eval_{key}") != metrics[key]:
                raise RuntimeError(
                    f"Metric mismatch: {model_name}, {key}"
                )

    registered_versions = {}

    for model_name in ["baseline_v1", "candidate_v2"]:

        info = runs[model_name]

        # Reuse an existing version for the same run
        existing_versions = client.search_model_versions(
            f"name = '{REGISTERED_MODEL_NAME}'"
        )

        existing = next(
            (
                version
                for version in existing_versions
                if version.run_id == info["run_id"]
                and version.status == "READY"
            ),
            None
        )

        if existing is not None:
            version = existing
        else:
            version = mlflow.register_model(
                model_uri=info["model_uri"],
                name=REGISTERED_MODEL_NAME
            )

        if version.status != "READY":
            raise RuntimeError(
                f"Model version is not ready: {model_name}"
            )

        client.set_model_version_tag(
            REGISTERED_MODEL_NAME,
            version.version,
            "source_model",
            model_name
        )

        client.set_model_version_tag(
            REGISTERED_MODEL_NAME,
            version.version,
            "quality_gate",
            "PASS"
        )

        registered_versions[model_name] = {
            "registry_version": str(version.version),
            "run_id": info["run_id"],
            "model_uri": info["model_uri"]
        }

        print(
            f"Registered: {model_name}, "
            f"version={version.version}"
        )

    # Assign aliases
    baseline_version = registered_versions[
        "baseline_v1"
    ]["registry_version"]

    candidate_version = registered_versions[
        "candidate_v2"
    ]["registry_version"]

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "previous",
        baseline_version
    )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        candidate_version
    )

    release = {
        "registered_model": REGISTERED_MODEL_NAME,
        "champion": candidate_version,
        "previous": baseline_version,
        "models": registered_versions
    }

    output_path = ROOT / "artifacts" / "release.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(release, f, indent=4)

    print("\nMODEL RELEASE SUCCESSFUL")
    print(f"Champion: version {candidate_version}")
    print(f"Previous: version {baseline_version}")


if __name__ == "__main__":
    publish_models()
