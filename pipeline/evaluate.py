
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from pipeline.features import BASE_FEATURES
from pipeline.validation import validate_input


ROOT = Path(__file__).resolve().parents[1]

MODEL_NAMES = [
    "baseline_v1",
    "candidate_v2"
]


def evaluate_version(model_name):

    model = joblib.load(
        ROOT / "models" / f"{model_name}.joblib"
    )

    df = pd.read_csv(
        ROOT / "eval" / "eval_v1.csv"
    )

    y_true = []
    y_pred = []
    details = []

    invalid_total = 0
    invalid_passed = 0

    for _, row in df.iterrows():

        data = {
            feature: row[feature]
            for feature in BASE_FEATURES
        }

        expected = str(row["expected"])

        if expected == "error":
            invalid_total += 1

        try:
            validate_input(data)

        except ValueError:

            actual = "error"

            if expected == "error":
                invalid_passed += 1
            else:
                raise RuntimeError(
                    f"Valid eval case rejected: "
                    f"{row['case_id']}"
                )

        else:

            X = pd.DataFrame(
                [data],
                columns=BASE_FEATURES
            )

            actual = str(int(model.predict(X)[0]))

            if expected != "error":
                y_true.append(int(expected))
                y_pred.append(int(actual))

        details.append({
            "case_id": row["case_id"],
            "category": row["category"],
            "expected": expected,
            "actual": actual,
            "passed": expected == actual
        })

    metrics = {
        "model": model_name,
        "eval_version": "v1",
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "invalid_pass_rate": (
            invalid_passed / invalid_total
            if invalid_total else 0.0
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist()
    }

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)

    details_df = pd.DataFrame(details)

    details_df.to_csv(
        artifacts / f"{model_name}_eval_details.csv",
        index=False
    )

    with open(
        artifacts / f"{model_name}_eval_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print(f"\nEvaluation: {model_name}")
    print(json.dumps(metrics, indent=4))

    print("\nFailed cases:")
    print(
        details_df[
            ~details_df["passed"]
        ].to_string(index=False)
    )

    return metrics


def evaluate_all():

    for model_name in MODEL_NAMES:
        evaluate_version(model_name)


if __name__ == "__main__":
    evaluate_all()
