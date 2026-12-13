
from pipeline.quality_gate import check_quality


THRESHOLDS = {
    "eval_version": "v1",
    "min_f1": 0.80,
    "min_recall": 0.80,
    "min_invalid_pass_rate": 1.0
}


def test_quality_gate_pass():

    metrics = {
        "eval_version": "v1",
        "f1": 0.95,
        "recall": 0.90,
        "invalid_pass_rate": 1.0
    }

    passed, checks = check_quality(
        metrics, THRESHOLDS
    )

    assert passed is True
    assert all(checks.values())


def test_quality_gate_low_f1():

    metrics = {
        "eval_version": "v1",
        "f1": 0.70,
        "recall": 0.90,
        "invalid_pass_rate": 1.0
    }

    passed, checks = check_quality(
        metrics, THRESHOLDS
    )

    assert passed is False
    assert checks["f1"] is False


def test_quality_gate_low_recall():

    metrics = {
        "eval_version": "v1",
        "f1": 0.85,
        "recall": 0.60,
        "invalid_pass_rate": 1.0
    }

    passed, checks = check_quality(
        metrics, THRESHOLDS
    )

    assert passed is False
    assert checks["recall"] is False


def test_quality_gate_invalid_inputs():

    metrics = {
        "eval_version": "v1",
        "f1": 0.95,
        "recall": 0.90,
        "invalid_pass_rate": 0.75
    }

    passed, checks = check_quality(
        metrics, THRESHOLDS
    )

    assert passed is False
    assert checks["invalid_pass_rate"] is False


def test_quality_gate_wrong_eval_version():

    metrics = {
        "eval_version": "v2",
        "f1": 0.95,
        "recall": 0.90,
        "invalid_pass_rate": 1.0
    }

    passed, checks = check_quality(
        metrics, THRESHOLDS
    )

    assert passed is False
    assert checks["eval_version"] is False


def test_quality_gate_boundary():

    metrics = {
        "eval_version": "v1",
        "f1": 0.80,
        "recall": 0.80,
        "invalid_pass_rate": 1.0
    }

    passed, checks = check_quality(
        metrics, THRESHOLDS
    )

    assert passed is True
