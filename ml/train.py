import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import psycopg2
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "air_quality"
MODEL_NAME = "air_anomaly"

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "dbname": os.getenv("POSTGRES_DB", "air"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "dev"),
}

CANDIDATE_MODELS = {
    "logistic_regression": (
        LogisticRegression(random_state=42),
        {"model_type": "LogisticRegression", "max_iter": 100},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=50, random_state=42),
        {"model_type": "RandomForestClassifier", "n_estimators": 50},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(n_estimators=50, random_state=42),
        {"model_type": "GradientBoostingClassifier", "n_estimators": 50},
    ),
}


def load_data():
    conn = psycopg2.connect(**DB_CONFIG)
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
    return df


def save_artifacts(tmpdir, name, y_test, pred, metrics):
    report_path = os.path.join(tmpdir, "metrics_report.json")
    with open(report_path, "w") as f:
        json.dump({"model": name, **metrics}, f, indent=2)

    cm_path = os.path.join(tmpdir, "confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False)
    ax.set_title(f"Matrice de confusion - {name}")
    fig.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)
    return report_path, cm_path


def get_champion_f1(client):
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None, None
    run = client.get_run(mv.run_id)
    return mv.version, run.data.metrics.get("f1", 0.0)


def run_training(promote_if_better=True):
    df = load_data()
    print(f"{len(df)} mesures, {int(df.injected.sum())} anomalies")

    X, y = df[["pm2_5"]], df["injected"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    best = None
    for name, (model, params) in CANDIDATE_MODELS.items():
        with mlflow.start_run(run_name=name) as run:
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
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            with tempfile.TemporaryDirectory() as tmpdir:
                report_path, cm_path = save_artifacts(tmpdir, name, y_test, pred, metrics)
                mlflow.log_artifact(report_path)
                mlflow.log_artifact(cm_path)

            info = mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format="cloudpickle",
            )
            print(f"[{name}] f1={metrics['f1']:.3f} precision={metrics['precision']:.3f} "
                  f"recall={metrics['recall']:.3f} roc_auc={metrics['roc_auc']:.3f}")

            if best is None or metrics["f1"] > best["f1"]:
                best = {
                    "name": name,
                    "run_id": run.info.run_id,
                    "model_uri": info.model_uri,
                    **metrics,
                }

    # Enregistre uniquement le meilleur modèle et le place en @staging
    mv = mlflow.register_model(best["model_uri"], MODEL_NAME)
    best["version"] = mv.version
    client.set_registered_model_alias(MODEL_NAME, "staging", best["version"])
    print(f"Meilleur candidat en @staging : {best['name']} v{best['version']} (f1={best['f1']:.3f})")

    if promote_if_better:
        champ_ver, champ_f1 = get_champion_f1(client)
        if champ_ver is None or best["f1"] > champ_f1:
            client.set_registered_model_alias(MODEL_NAME, "champion", best["version"])
            print(f"Promu @champion : v{best['version']} (ancien: v{champ_ver}, f1={champ_f1})")
            best["promoted"] = True
        else:
            print(f"Conservé @champion : v{champ_ver} (f1={champ_f1:.3f} >= {best['f1']:.3f})")
            best["promoted"] = False
    return best


if __name__ == "__main__":
    run_training()
