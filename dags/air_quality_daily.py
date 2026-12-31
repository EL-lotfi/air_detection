import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import psycopg2
from airflow.sdk import dag, task
from airflow.sdk.bases.sensor import PokeReturnValue

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alerts import notify_failure
from operators.mlflow_operator import (
    MLflowPromoteOperator,
    MLflowTrainOperator,
    _get_champion_info,
)

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "postgres"),
    "dbname": os.getenv("POSTGRES_DB", "air"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "dev"),
}
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = "air_anomaly"
DATA_WINDOW_HOURS = int(os.getenv("DATA_WINDOW_HOURS", "24"))
MAX_FRESHNESS_HOURS = float(os.getenv("MAX_FRESHNESS_HOURS", "24"))


def _query(sql, params=None, fetch=True):
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        with conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone() if fetch else None
    finally:
        conn.close()


@dag(
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
        "on_failure_callback": notify_failure,
    },
    tags=["air_quality", "mlops"],
)
def air_quality_daily():
    # 1. Sensors Airflow : disponibilité + fraîcheur streaming
    @task.sensor(poke_interval=30, timeout=180, mode="reschedule")
    def wait_new_data() -> PokeReturnValue:
        (n,) = _query(
            "SELECT count(*) FROM measurements WHERE ts > now() - make_interval(hours => %s)",
            (DATA_WINDOW_HOURS,),
        )
        print(f"Sensor données disponibles : {n} mesures sur les dernières {DATA_WINDOW_HOURS}h")
        return PokeReturnValue(is_done=n > 0, xcom_value=n)

    @task.sensor(poke_interval=30, timeout=180, mode="reschedule")
    def wait_streaming_fresh() -> PokeReturnValue:
        (age_hours,) = _query(
            "SELECT EXTRACT(EPOCH FROM (now() - max(ts))) / 3600.0 FROM measurements"
        )
        is_fresh = age_hours is not None and age_hours <= MAX_FRESHNESS_HOURS
        print(f"Sensor fraîcheur streaming : âge={age_hours:.2f}h (max={MAX_FRESHNESS_HOURS}h)")
        return PokeReturnValue(is_done=is_fresh, xcom_value=float(age_hours or -1))

    # 2. Extract / Batch quotidien dans metrics_daily
    @task
    def extract_sensors_data():
        _query(
            """
            INSERT INTO metrics_daily (
              day, sensor_id, pm2_5_moyen, pm2_5_max, pm2_5_min,
              nb_mesures, nb_anomalies, taux_anomalie, updated_at
            )
            SELECT
              ts::date AS day,
              sensor_id,
              round(avg(pm2_5)::numeric, 2)::float,
              round(max(pm2_5)::numeric, 2)::float,
              round(min(pm2_5)::numeric, 2)::float,
              count(*)::int,
              count(*) FILTER (WHERE is_anomaly)::int,
              avg(is_anomaly::int)::float,
              now()
            FROM measurements
            WHERE ts > now() - make_interval(hours => %s)
            GROUP BY ts::date, sensor_id
            ON CONFLICT (day, sensor_id) DO UPDATE SET
              pm2_5_moyen   = EXCLUDED.pm2_5_moyen,
              pm2_5_max     = EXCLUDED.pm2_5_max,
              pm2_5_min     = EXCLUDED.pm2_5_min,
              nb_mesures    = EXCLUDED.nb_mesures,
              nb_anomalies  = EXCLUDED.nb_anomalies,
              taux_anomalie = EXCLUDED.taux_anomalie,
              updated_at    = now();
            """,
            (DATA_WINDOW_HOURS,),
            fetch=False,
        )
        (n,) = _query(
            "SELECT count(*) FROM measurements WHERE ts > now() - make_interval(hours => %s)",
            (DATA_WINDOW_HOURS,),
        )
        print(f"Agrégats quotidiens mis à jour ({n} mesures analysées)")
        return n

    # 3. Validation qualité
    @task
    def validate_quality(n: int):
        (rate, null_pm) = _query(
            """
            SELECT
              coalesce(avg(is_anomaly::int)::float, 0.0),
              count(*) FILTER (WHERE pm2_5 IS NULL)
            FROM measurements
            WHERE ts > now() - make_interval(hours => %s)
            """,
            (DATA_WINDOW_HOURS,),
        )
        print(f"{n} mesures, {rate:.1%} d'anomalies, {null_pm} valeurs nulles")
        if null_pm > 0:
            raise ValueError(f"Données incomplètes : {null_pm} valeurs pm2_5 nulles")
        if rate > 0.10:
            raise ValueError(f"Trop d'anomalies ({rate:.1%}) : vérifier les capteurs")
        return {"count": n, "anomaly_rate": rate}

    # 4. Entraînement ML via opérateur personnalisé MLflow
    train_model = MLflowTrainOperator(
        task_id="train_model",
        mlflow_uri=MLFLOW_URI,
        experiment_name="air_quality",
        model_name=MODEL_NAME,
        db_config=DB_CONFIG,
    )

    # 5. Évaluation : compare le candidat @staging avec le @champion actuel
    @task
    def evaluate_model(candidate: dict):
        champ_ver, champ_f1 = _get_champion_info(MLFLOW_URI, MODEL_NAME)
        improved = champ_ver is None or candidate["f1"] > champ_f1
        result = {
            "candidate_version": candidate["version"],
            "candidate_name": candidate["name"],
            "candidate_f1": candidate["f1"],
            "champion_version": champ_ver,
            "champion_f1": champ_f1,
            "improved": improved,
        }
        print(f"Évaluation : candidat v{candidate['version']} (f1={candidate['f1']:.3f}) "
              f"vs champion v{champ_ver} (f1={champ_f1}) -> improved={improved}")
        return result

    # 6. Décision : déployer si meilleur, sinon terminer
    @task.branch
    def model_improvement(eval_result: dict) -> str:
        return "deploy_if_better" if eval_result["improved"] else "keep_current_model"

    deploy_if_better = MLflowPromoteOperator(
        task_id="deploy_if_better",
        candidate_task_id="train_model",
        mlflow_uri=MLFLOW_URI,
        model_name=MODEL_NAME,
    )

    @task
    def keep_current_model():
        print("Aucun gain de performance : le modèle @champion actuel est conservé.")

    # Graphe du pipeline
    data_ready = wait_new_data()
    stream_fresh = wait_streaming_fresh()
    extracted = extract_sensors_data()
    quality = validate_quality(extracted)
    [data_ready, stream_fresh] >> extracted
    quality >> train_model
    eval_res = evaluate_model(train_model.output)
    branch = model_improvement(eval_res)
    branch >> [deploy_if_better, keep_current_model()]


air_quality_daily()
