import json
import pickle
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import psycopg2
import requests
import sklearn
from airflow.sdk import BaseOperator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


CANDIDATE_MODELS = {
    "logistic_regression": (
        LogisticRegression(random_state=42),
        {"model_type": "LogisticRegression", "max_iter": "100"},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=50, random_state=42),
        {"model_type": "RandomForestClassifier", "n_estimators": "50"},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(n_estimators=50, random_state=42),
        {"model_type": "GradientBoostingClassifier", "n_estimators": "50"},
    ),
}


def _get_or_create_experiment(mlflow_uri, name):
    r = requests.get(
        f"{mlflow_uri}/api/2.0/mlflow/experiments/get-by-name",
        params={"experiment_name": name},
        timeout=15,
    )
    if r.status_code == 200:
        return r.json()["experiment"]["experiment_id"]
    r = requests.post(
        f"{mlflow_uri}/api/2.0/mlflow/experiments/create",
        json={"name": name},
        timeout=15,
    )
    r.raise_for_status()
    return r.json()["experiment_id"]


def _get_champion_info(mlflow_uri, model_name):
    r = requests.get(
        f"{mlflow_uri}/api/2.0/mlflow/registered-models/alias",
        params={"name": model_name, "alias": "champion"},
        timeout=15,
    )
    if r.status_code != 200:
        return None, None
    mv = r.json().get("model_version")
    if not mv:
        return None, None
    run_r = requests.get(
        f"{mlflow_uri}/api/2.0/mlflow/runs/get",
        params={"run_id": mv["run_id"]},
        timeout=15,
    )
    run_r.raise_for_status()
    metrics = {
        m["key"]: m["value"]
        for m in run_r.json()["run"]["data"].get("metrics", [])
    }
    return mv["version"], metrics.get("f1", 0.0)


def _upload_model_artifact(mlflow_uri, experiment_id, run_id, model):
    """Téléverse model.pkl + MLmodel dans l'artifact store MLflow via HTTP."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
    model_bytes = pickle.dumps(model)

    mlmodel_yaml = (
        f"flavors:\n"
        f"  python_function:\n"
        f"    loader_module: mlflow.sklearn\n"
        f"    model_path: model.pkl\n"
        f"    predict_fn: predict\n"
        f"    python_version: {py_ver}\n"
        f"  sklearn:\n"
        f"    code: null\n"
        f"    pickled_model: model.pkl\n"
        f"    serialization_format: pickle\n"
        f"    sklearn_version: {sklearn.__version__}\n"
        f"run_id: {run_id}\n"
        f"utc_time_created: '{now_str}'\n"
    )

    base = f"{mlflow_uri}/api/2.0/mlflow-artifacts/artifacts/{experiment_id}/{run_id}/artifacts/model"
    r1 = requests.put(f"{base}/model.pkl", data=model_bytes, timeout=30)
    r1.raise_for_status()
    r2 = requests.put(f"{base}/MLmodel", data=mlmodel_yaml.encode(), timeout=30)
    r2.raise_for_status()
    return f"mlflow-artifacts:/{experiment_id}/{run_id}/artifacts/model"


class MLflowTrainOperator(BaseOperator):
    """Opérateur Airflow personnalisé : entraîne et compare plusieurs modèles,
    journalise les métriques dans MLflow (REST API) et enregistre le meilleur
    candidat sous l'alias @staging.
    """

    def __init__(
        self,
        mlflow_uri: str = "http://mlflow:5000",
        experiment_name: str = "air_quality",
        model_name: str = "air_anomaly",
        db_config: dict | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mlflow_uri = mlflow_uri.rstrip("/")
        self.experiment_name = experiment_name
        self.model_name = model_name
        self.db_config = db_config or {
            "host": "postgres",
            "dbname": "air",
            "user": "postgres",
            "password": "dev",
        }

    def execute(self, context):
        conn = psycopg2.connect(**self.db_config)
        try:
            df = pd.read_sql(
                "SELECT pm2_5::float AS pm2_5, injected::text::boolean AS injected "
                "FROM measurements WHERE injected IS NOT NULL",
                conn,
            )
        finally:
            conn.close()

        if len(df) < 10 or df["injected"].nunique() < 2:
            raise ValueError("Pas assez de données labellisées (0 et 1) pour entraîner.")

        X, y = df[["pm2_5"]], df["injected"].astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )

        exp_id = _get_or_create_experiment(self.mlflow_uri, self.experiment_name)
        best = None
        best_model = None

        for name, (model, params) in CANDIDATE_MODELS.items():
            now_ms = int(time.time() * 1000)
            run_r = requests.post(
                f"{self.mlflow_uri}/api/2.0/mlflow/runs/create",
                json={"experiment_id": exp_id, "start_time": now_ms, "run_name": f"airflow_{name}"},
                timeout=15,
            )
            run_r.raise_for_status()
            run_id = run_r.json()["run"]["info"]["run_id"]

            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]
            metrics = {
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred, zero_division=0)),
                "f1": float(f1_score(y_test, pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, proba)),
                "n_train": float(len(X_train)),
                "n_test": float(len(X_test)),
            }

            requests.post(
                f"{self.mlflow_uri}/api/2.0/mlflow/runs/log-batch",
                json={
                    "run_id": run_id,
                    "params": [{"key": k, "value": str(v)} for k, v in params.items()],
                    "metrics": [
                        {"key": k, "value": v, "timestamp": now_ms, "step": 0}
                        for k, v in metrics.items()
                    ],
                    "tags": [{"key": "source", "value": "airflow_mlflow_operator"}],
                },
                timeout=15,
            ).raise_for_status()

            requests.put(
                f"{self.mlflow_uri}/api/2.0/mlflow-artifacts/artifacts/{exp_id}/{run_id}/artifacts/metrics_report.json",
                data=json.dumps({"model": name, **metrics}, indent=2).encode(),
                timeout=15,
            ).raise_for_status()

            requests.post(
                f"{self.mlflow_uri}/api/2.0/mlflow/runs/update",
                json={"run_id": run_id, "status": "FINISHED", "end_time": int(time.time() * 1000)},
                timeout=15,
            ).raise_for_status()

            self.log.info("[%s] run=%s f1=%.3f precision=%.3f recall=%.3f",
                          name, run_id, metrics["f1"], metrics["precision"], metrics["recall"])

            if best is None or metrics["f1"] > best["f1"]:
                best = {"name": name, "run_id": run_id, "experiment_id": exp_id, **metrics}
                best_model = model

        # Enregistre le meilleur modèle et le place en @staging
        source_uri = _upload_model_artifact(
            self.mlflow_uri, best["experiment_id"], best["run_id"], best_model
        )
        # Crée le registered model s'il n'existe pas encore
        requests.post(
            f"{self.mlflow_uri}/api/2.0/mlflow/registered-models/create",
            json={"name": self.model_name},
            timeout=15,
        )
        mv_r = requests.post(
            f"{self.mlflow_uri}/api/2.0/mlflow/model-versions/create",
            json={"name": self.model_name, "source": source_uri, "run_id": best["run_id"]},
            timeout=15,
        )
        mv_r.raise_for_status()
        version = mv_r.json()["model_version"]["version"]

        requests.post(
            f"{self.mlflow_uri}/api/2.0/mlflow/registered-models/alias",
            json={"name": self.model_name, "alias": "staging", "version": version},
            timeout=15,
        ).raise_for_status()

        best["version"] = version
        self.log.info("Meilleur candidat en @staging : %s v%s (f1=%.3f)", best["name"], version, best["f1"])
        return best


class MLflowPromoteOperator(BaseOperator):
    """Opérateur Airflow personnalisé : promeut la version @staging vers @champion
    dans le MLflow Model Registry."""

    def __init__(
        self,
        candidate_task_id: str,
        mlflow_uri: str = "http://mlflow:5000",
        model_name: str = "air_anomaly",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.candidate_task_id = candidate_task_id
        self.mlflow_uri = mlflow_uri.rstrip("/")
        self.model_name = model_name

    def execute(self, context):
        candidate = context["ti"].xcom_pull(task_ids=self.candidate_task_id)
        version = candidate["version"]
        requests.post(
            f"{self.mlflow_uri}/api/2.0/mlflow/registered-models/alias",
            json={"name": self.model_name, "alias": "champion", "version": version},
            timeout=15,
        ).raise_for_status()
        self.log.info("Modèle %s v%s promu @champion (f1=%.3f)", self.model_name, version, candidate["f1"])
        return {"promoted_version": version, "f1": candidate["f1"]}
