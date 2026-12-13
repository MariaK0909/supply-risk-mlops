
import argparse
import subprocess
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier

from pipeline.features import BASE_FEATURES, TARGET
from pipeline.evaluate import evaluate_version
from pipeline.quality_gate import run_quality_gate


ROOT = Path(__file__).resolve().parents[1]


def run_step(name, module, *args):

    print(f"\n{'=' * 50}", flush=True)
    print(f"STEP: {name}", flush=True)
    print("=" * 50, flush=True)

    start = time.perf_counter()

    subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=ROOT,
        check=True
    )

    duration = time.perf_counter() - start

    print(
        f"STEP COMPLETED: {name} "
        f"({duration:.2f} sec)",
        flush=True
    )


def create_degraded_model():

    df = pd.read_csv(
        ROOT / "data" / "train_v1.csv"
    )

    X = df[BASE_FEATURES]
    y = df[TARGET]

    model = DummyClassifier(
        strategy="constant",
        constant=0
    )

    model.fit(X, y)

    joblib.dump(
        model,
        ROOT / "models" / "degraded_v3.joblib"
    )

    print("Degraded model created")


def run_pipeline(scenario):

    start = time.perf_counter()

    print(f"\nPIPELINE STARTED: {scenario}")

    # Step 1: Prepare
    run_step(
        "PREPARE DATA",
        "pipeline.generate_data"
    )

    run_step(
        "TRAIN MODELS",
        "pipeline.train"
    )

    # Step 2: Evaluate
    if scenario == "degraded":

        create_degraded_model()

        evaluate_version("degraded_v3")

        # Step 3: Validate degraded model
        result = run_quality_gate("degraded_v3")

        if result != 0:
            raise RuntimeError(
                "Release blocked: "
                "degraded model failed quality gate"
            )

        raise RuntimeError(
            "Unexpected result: "
            "degraded model passed quality gate"
        )

    run_step(
        "EVALUATE",
        "pipeline.evaluate"
    )

    # Step 3: Validate
    for model_name in [
        "baseline_v1",
        "candidate_v2"
    ]:

        run_step(
            f"VALIDATE {model_name}",
            "pipeline.quality_gate",
            "--model",
            model_name
        )

    # Step 4: Track
    run_step(
        "TRACK EXPERIMENTS",
        "pipeline.track_experiments"
    )

    # Step 5: Publish
    run_step(
        "PUBLISH",
        "pipeline.publish"
    )

    duration = time.perf_counter() - start

    print("\nPIPELINE COMPLETED SUCCESSFULLY")
    print(f"Total duration: {duration:.2f} sec")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=["normal", "degraded"],
        default="normal"
    )

    args = parser.parse_args()

    try:

        run_pipeline(args.scenario)

    except (
        subprocess.CalledProcessError,
        RuntimeError
    ) as error:

        print(f"\nPIPELINE FAILED: {error}")
        print("Further pipeline steps blocked")

        raise SystemExit(1)
