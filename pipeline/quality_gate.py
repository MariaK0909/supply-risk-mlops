
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def check_quality(metrics, thresholds):

    checks = {
        "f1": (
            metrics["f1"] >= thresholds["min_f1"]
        ),
        "recall": (
            metrics["recall"] >= thresholds["min_recall"]
        ),
        "invalid_pass_rate": (
            metrics["invalid_pass_rate"]
            >= thresholds["min_invalid_pass_rate"]
        ),
        "eval_version": (
            metrics["eval_version"]
            == thresholds["eval_version"]
        )
    }

    passed = all(checks.values())

    return passed, checks


def run_quality_gate(model_name):

    metrics_path = (
        ROOT / "artifacts"
        / f"{model_name}_eval_metrics.json"
    )

    thresholds_path = (
        ROOT / "eval" / "quality_gate.json"
    )

    with open(metrics_path, encoding="utf-8") as file:
        metrics = json.load(file)

    with open(thresholds_path, encoding="utf-8") as file:
        thresholds = json.load(file)

    passed, checks = check_quality(
        metrics, thresholds
    )

    print(f"\nQuality Gate: {model_name}")

    for name, result in checks.items():
        status = "PASS" if result else "FAIL"
        print(f"{name}: {status}")

    report = {
        "model": model_name,
        "passed": passed,
        "checks": checks,
        "metrics": metrics,
        "thresholds": thresholds
    }

    report_path = (
        ROOT / "artifacts"
        / f"{model_name}_gate_report.json"
    )

    with open(
        report_path, "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    if passed:
        print("\nQUALITY GATE PASSED")
        return 0

    print("\nQUALITY GATE FAILED")
    return 1


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=["baseline_v1", "candidate_v2"]
    )

    args = parser.parse_args()

    raise SystemExit(
        run_quality_gate(args.model)
    )
