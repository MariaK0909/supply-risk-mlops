import joblib
import json
import os
import time
import uuid

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from mlflow import MlflowClient

from app.schemas import PredictionRequest
from pipeline.features import BASE_FEATURES
from pipeline.validation import validate_input


ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODEL_NAME = os.getenv(
    "REGISTERED_MODEL_NAME",
    "SupplyRiskClassifier"
)

MODEL_ALIAS = os.getenv(
    "MODEL_ALIAS",
    "champion"
)
MODEL_SOURCE = os.getenv(
    "MODEL_SOURCE", "registry"
)

MODEL_PATH = ROOT / os.getenv(
    "MODEL_PATH",
    "models/candidate_v2.joblib"
)
LOG_DIR = ROOT / os.getenv(
    "LOG_DIR", "logs"
)

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "requests.jsonl"



@asynccontextmanager
async def lifespan(app: FastAPI):

    if MODEL_SOURCE == "registry":

        mlflow.set_tracking_uri(TRACKING_URI)

        client = MlflowClient()

        version = client.get_model_version_by_alias(
            MODEL_NAME,
            MODEL_ALIAS
        )

        model_uri = (
            f"models:/{MODEL_NAME}/{version.version}"
        )

        app.state.model = mlflow.sklearn.load_model(
            model_uri
        )

        app.state.model_version = str(version.version)
        app.state.run_id = version.run_id

    elif MODEL_SOURCE == "local":

        app.state.model = joblib.load(MODEL_PATH)

        with open(
            ROOT / "artifacts" / "release.json",
            encoding="utf-8"
        ) as file:

            release = json.load(file)

        metadata = release["models"]["candidate_v2"]

        app.state.model_version = metadata[
            "registry_version"
        ]

        app.state.run_id = metadata["run_id"]

    else:

        raise ValueError(
            f"Unknown MODEL_SOURCE: {MODEL_SOURCE}"
        )

    print(
        f"Model loaded: {MODEL_NAME}, "
        f"version={app.state.model_version}, "
        f"source={MODEL_SOURCE}"
    )

    yield


app = FastAPI(
    title="Supply Risk Predictor",
    description=(
        "ML service for predicting "
        "stockout risk within 14 days"
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.middleware("http")
async def log_requests(request: Request, call_next):

    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start = time.perf_counter()

    status_code = 500

    try:

        response = await call_next(request)

        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    finally:

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        record = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "request_id": request_id,
            "method": request.method,
            "endpoint": request.url.path,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 2),
            "model_version": getattr(
                app.state, "model_version", None
            ),
            "run_id": getattr(
                app.state, "run_id", None
            ),
            "prediction": getattr(
                request.state, "prediction", None
            )
        }

        with open(
            LOG_FILE, "a", encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(record) + "\n"
            )

        print(json.dumps(record))


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.get("/version")
def version():

    return {
        "service_version": "1.0.0",
        "model_name": MODEL_NAME,
        "model_version": app.state.model_version,
        "model_alias": MODEL_ALIAS,
        "run_id": app.state.run_id
    }


@app.post("/predict")
def predict(
    payload: PredictionRequest,
    request: Request
):

    data = payload.model_dump()

    try:

        validate_input(data)

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    X = pd.DataFrame(
        [data],
        columns=BASE_FEATURES
    )

    prediction = int(
        app.state.model.predict(X)[0]
    )

    request.state.prediction = prediction

    return {
        "prediction": prediction,
        "risk": (
            "STOCKOUT_RISK"
            if prediction == 1
            else "NO_STOCKOUT_RISK"
        ),
        "model_version": app.state.model_version,
        "request_id": request.state.request_id
    }
