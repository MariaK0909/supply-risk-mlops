
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from pipeline.features import (
    BASE_FEATURES,
    TARGET,
    add_features
)


ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def evaluate_model(model, X, y, name):

    predictions = model.predict(X)

    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        )
    }

    print(f"\n{name}")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("Confusion matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    return metrics


def train_models():

    df = pd.read_csv(ROOT / "data" / "train_v1.csv")

    X = df[BASE_FEATURES]
    y = df[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    # Version 1: Baseline
    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=SEED
        ))
    ])

    # Version 2: Candidate
    candidate = Pipeline([
        ("features", FunctionTransformer(
            add_features,
            validate=False
        )),
        ("classifier", DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=15,
            random_state=SEED
        ))
    ])

    models = {
        "baseline_v1": baseline,
        "candidate_v2": candidate
    }

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    results = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model, X_val, y_val, name
        )

        joblib.dump(
            model,
            models_dir / f"{name}.joblib"
        )

        results.append({
            "model": name,
            **metrics
        })

    results_df = pd.DataFrame(results)

    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        artifacts_dir / "validation_metrics.csv",
        index=False
    )

    print("\nModel comparison:")
    print(results_df.round(4).to_string(index=False))

    print("\nTraining completed successfully")


if __name__ == "__main__":
    train_models()
