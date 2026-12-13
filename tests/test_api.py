
import pytest
import pandas as pd

from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from unittest.mock import Mock

from app.main import app
from pipeline.features import BASE_FEATURES


VALID_PAYLOAD = {
    "stock": 300,
    "daily_demand": 100,
    "inbound_qty": 500,
    "lead_time_days": 10,
    "safety_stock": 300
}


@pytest.fixture
def client(tmp_path, monkeypatch):

    X = pd.DataFrame(
        [VALID_PAYLOAD],
        columns=BASE_FEATURES
    )

    model = DummyClassifier(
        strategy="constant",
        constant=1
    )

    model.fit(X, [1])

    app.state.model = Mock(wraps=model)
    app.state.model_version = "test-v1"
    app.state.run_id = "test-run"

    monkeypatch.setattr(
        "app.main.LOG_FILE",
        tmp_path / "requests.jsonl"
    )

    test_client = TestClient(app)

    yield test_client

    test_client.close()


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_version(client):

    response = client.get("/version")

    assert response.status_code == 200
    assert response.json()["model_version"] == "test-v1"
    assert response.json()["run_id"] == "test-run"


def test_predict_valid(client):

    response = client.post(
        "/predict",
        json=VALID_PAYLOAD
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1
    assert result["risk"] == "STOCKOUT_RISK"
    assert result["model_version"] == "test-v1"
    assert "request_id" in result

    assert (
        response.headers["X-Request-ID"]
        == result["request_id"]
    )

    app.state.model.predict.assert_called_once()


@pytest.mark.parametrize(
    "field,value",
    [
        ("stock", -100),
        ("daily_demand", 0),
        ("inbound_qty", -200),
        ("lead_time_days", -3),
        ("stock", "invalid"),
        ("stock", 1000001),
        ("lead_time_days", 366)
    ]
)
def test_predict_invalid(client, field, value):

    payload = VALID_PAYLOAD.copy()
    payload[field] = value

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

    app.state.model.predict.assert_not_called()


def test_missing_field(client):

    payload = VALID_PAYLOAD.copy()
    del payload["stock"]

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

    app.state.model.predict.assert_not_called()


def test_extra_field(client):

    payload = VALID_PAYLOAD.copy()
    payload["unknown_field"] = 100

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

    app.state.model.predict.assert_not_called()
