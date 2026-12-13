
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOG_FILE = ROOT / "logs" / "requests.jsonl"
REPORT_FILE = ROOT / "artifacts" / "monitoring_report.json"

THRESHOLDS = {
    "max_error_rate_pct": 1.0,
    "max_invalid_rate_pct": 5.0,
    "max_p95_latency_ms": 500.0,
    "min_sample_size": 30
}


def generate_report():

    if not LOG_FILE.exists():
        raise FileNotFoundError("Request log not found")

    df = pd.read_json(LOG_FILE, lines=True)

    if df.empty:
        raise ValueError("Request log is empty")

    # All API requests
    total_requests = len(df)

    server_errors = int(
        (df["status_code"] >= 500).sum()
    )

    error_rate = 100 * server_errors / total_requests

    # Prediction requests only
    predict_df = df[
        (df["endpoint"] == "/predict")
        & (df["method"] == "POST")
    ]

    successful = predict_df[
        predict_df["status_code"] == 200
    ]

    invalid = predict_df[
        predict_df["status_code"] == 422
    ]

    predict_count = len(predict_df)
    success_count = len(successful)

    invalid_rate = (
        100 * len(invalid) / predict_count
        if predict_count else None
    )

    p95_latency = (
        float(successful["latency_ms"].quantile(0.95))
        if success_count else None
    )

    mean_latency = (
        float(successful["latency_ms"].mean())
        if success_count else None
    )

    risk_count = int(
        (successful["prediction"] == 1).sum()
    )

    risk_rate = (
        100 * risk_count / success_count
        if success_count else None
    )

    # Monitoring alerts
    alerts = []

    if error_rate > THRESHOLDS["max_error_rate_pct"]:
        alerts.append("HIGH_SERVER_ERROR_RATE")

    if (
        invalid_rate is not None
        and invalid_rate > THRESHOLDS["max_invalid_rate_pct"]
    ):
        alerts.append("HIGH_INVALID_REQUEST_RATE")

    if (
        p95_latency is not None
        and p95_latency > THRESHOLDS["max_p95_latency_ms"]
    ):
        alerts.append("HIGH_P95_LATENCY")

    if success_count < THRESHOLDS["min_sample_size"]:
        alerts.append("INSUFFICIENT_SAMPLE_SIZE")

    def rounded(value):
        return round(value, 2) if value is not None else None

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "all available request logs",
        "total_requests": total_requests,
        "prediction_requests": predict_count,
        "successful_predictions": success_count,
        "server_errors": server_errors,
        "server_error_rate_pct": rounded(error_rate),
        "invalid_requests": len(invalid),
        "invalid_request_rate_pct": rounded(invalid_rate),
        "mean_prediction_latency_ms": rounded(mean_latency),
        "p95_prediction_latency_ms": rounded(p95_latency),
        "stockout_risk_predictions": risk_count,
        "stockout_risk_rate_pct": rounded(risk_rate),
        "model_versions": (
            df["model_version"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        ),
        "thresholds": THRESHOLDS,
        "alerts": alerts,
        "status": "WARNING" if alerts else "OK"
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    print(f"\nReport saved: {REPORT_FILE}")


if __name__ == "__main__":
    generate_report()
