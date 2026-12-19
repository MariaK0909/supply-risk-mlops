
import os
import subprocess
from pathlib import Path
from datetime import timedelta

import pendulum

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.python import get_current_context
from airflow.exceptions import AirflowException
from airflow.models.param import Param


PROJECT_DIR = Path("/opt/airflow/workspace/repo")

ML_PYTHON = os.getenv(
    "ML_PYTHON",
    "/opt/airflow/ml-venv/bin/python"
)


def get_scenario():

    context = get_current_context()
    conf = context["dag_run"].conf or {}

    scenario = conf.get("scenario", "normal")

    if scenario not in ("normal", "degraded"):
        raise AirflowException("Invalid scenario")

    return scenario


def run_command(*args):

    print(f"Executing: {ML_PYTHON} {' '.join(args)}", flush=True)

    subprocess.run(
        [ML_PYTHON, *args],
        cwd=PROJECT_DIR,
        check=True
    )


def prepare_data():

    get_scenario()

    for folder in ("data", "models", "artifacts"):
        (PROJECT_DIR / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    run_command(
        "-m",
        "pipeline.generate_data"
    )


def train_models():

    run_command(
        "-m",
        "pipeline.train"
    )

    if get_scenario() == "degraded":

        run_command(
            "-c",
            "from pipeline.run_pipeline import "
            "create_degraded_model; "
            "create_degraded_model()"
        )


def evaluate_models():

    if get_scenario() == "degraded":

        run_command(
            "-c",
            "from pipeline.evaluate import "
            "evaluate_version; "
            "evaluate_version('degraded_v3')"
        )

    else:

        run_command(
            "-m",
            "pipeline.evaluate"
        )


def validate_models():

    if get_scenario() == "degraded":

        run_command(
            "-c",
            "from pipeline.quality_gate import "
            "run_quality_gate; "
            "raise SystemExit("
            "run_quality_gate('degraded_v3'))"
        )

        raise AirflowException(
            "Unexpected result: degraded model "
            "passed quality gate. Release blocked."
        )

    for model_name in ("baseline_v1", "candidate_v2"):

        run_command(
            "-m",
            "pipeline.quality_gate",
            "--model",
            model_name
        )


def track_experiments():

    run_command(
        "-m",
        "pipeline.track_experiments"
    )


def publish_models():

    run_command(
        "-m",
        "pipeline.publish"
    )


with DAG(

    dag_id="supply_risk_ml_pipeline",

    description=(
        "End-to-end ML lifecycle for "
        "FMCG stockout risk prediction"
    ),

    start_date=pendulum.datetime(
        2026, 1, 1, tz="UTC"
    ),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    default_args={
        "owner": "mlops",
        "retries": 0,
        "execution_timeout": timedelta(minutes=20)
    },

    params={
        "scenario": Param(
            "normal",
            type="string",
            enum=["normal", "degraded"]
        )
    },

    tags=["mlops", "fmcg", "supply-chain"]

) as dag:

    prepare = PythonOperator(
        task_id="prepare_data",
        python_callable=prepare_data
    )

    train = PythonOperator(
        task_id="train_models",
        python_callable=train_models
    )

    evaluate = PythonOperator(
        task_id="evaluate_models",
        python_callable=evaluate_models
    )

    validate = PythonOperator(
        task_id="validate_quality_gate",
        python_callable=validate_models
    )

    track = PythonOperator(
        task_id="track_experiments",
        python_callable=track_experiments
    )

    publish = PythonOperator(
        task_id="publish_models",
        python_callable=publish_models
    )

    prepare >> train >> evaluate >> validate >> track >> publish
