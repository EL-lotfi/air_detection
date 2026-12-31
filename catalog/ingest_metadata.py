import os

import psycopg2

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "dbname": os.getenv("POSTGRES_DB", "air"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "dev"),
}

ASSETS = [
    ("raw_data", "kafka_topic", "Mesures brutes envoyées par les capteurs IoT", "producer/iot_sim.py",
     "sensor_id, timestamp, pm2_5, injected_anomaly"),
    ("processed_data", "kafka_topic", "Mesures validées et enrichies du flag is_anomaly", "streaming/consumer.py",
     "sensor_id, timestamp, pm2_5, is_anomaly, injected_anomaly"),
    ("anomalies", "kafka_topic", "Alertes d'anomalies détectées (pm2_5 > 100)", "streaming/consumer.py",
     "sensor_id, timestamp, pm2_5, is_anomaly"),
    ("measurements", "table", "Historique temps réel des mesures validées", "streaming/consumer.py",
     "sensor_id, ts, pm2_5, is_anomaly, injected"),
    ("metrics_minute", "view", "Agrégats temps réel par minute et par capteur", "sql/metrics.sql",
     "sensor_id, minute, pm2_5_moyen, pm2_5_max, nb_mesures, nb_anomalies"),
    ("metrics_daily", "table", "Agrégats quotidiens (batch & backfill Airflow)", "dags/air_quality_daily.py",
     "day, sensor_id, pm2_5_moyen, pm2_5_max, pm2_5_min, nb_mesures, nb_anomalies, taux_anomalie"),
    ("air_anomaly", "model", "Modèle de détection d'anomalies géré par MLflow Registry", "ml/train.py",
     "feature: pm2_5 -> target: anomaly (0/1), aliases: @staging, @champion"),
    ("POST /predict", "api", "API FastAPI servant le modèle @champion en production", "api/main.py",
     "input: {pm2_5} -> output: {pm2_5, anomaly, model_version}"),
]

LINEAGE = [
    ("raw_data", "processed_data", "Validation 0 <= pm2_5 <= 1000 et règle is_anomaly = pm2_5 > 100"),
    ("raw_data", "anomalies", "Filtrage des événements où pm2_5 > 100"),
    ("raw_data", "measurements", "Insertion idempotente PostgreSQL (consumer ETL)"),
    ("measurements", "metrics_minute", "Vue SQL agrégée par minute et sensor_id"),
    ("measurements", "metrics_daily", "Batch quotidien et backfill Airflow"),
    ("measurements", "air_anomaly", "Entraînement supervisé (LogisticRegression / RF / GB) via MLflow"),
    ("air_anomaly", "POST /predict", "Chargement du modèle @champion depuis MLflow Registry"),
]


def _compute_quality(cur):
    results = []

    # measurements
    cur.execute(
        """
        SELECT
          count(*)::bigint,
          coalesce(100.0 * count(*) FILTER (
            WHERE sensor_id IS NOT NULL AND ts IS NOT NULL AND pm2_5 IS NOT NULL AND is_anomaly IS NOT NULL
          ) / NULLIF(count(*), 0), 0.0),
          EXTRACT(EPOCH FROM (now() - max(ts)))
        FROM measurements
        """
    )
    row = cur.fetchone()
    results.append(("measurements", row[0], round(row[1], 2), round(row[2], 1) if row[2] is not None else None))

    # metrics_minute
    cur.execute(
        """
        SELECT
          count(*)::bigint,
          coalesce(100.0 * count(*) FILTER (WHERE pm2_5_moyen IS NOT NULL) / NULLIF(count(*), 0), 0.0),
          EXTRACT(EPOCH FROM (now() - max(minute)))
        FROM metrics_minute
        """
    )
    row = cur.fetchone()
    results.append(("metrics_minute", row[0], round(row[1], 2), round(row[2], 1) if row[2] is not None else None))

    # metrics_daily
    cur.execute(
        """
        SELECT
          count(*)::bigint,
          coalesce(100.0 * count(*) FILTER (WHERE pm2_5_moyen IS NOT NULL) / NULLIF(count(*), 0), 0.0),
          EXTRACT(EPOCH FROM (now() - max(updated_at)))
        FROM metrics_daily
        """
    )
    row = cur.fetchone()
    results.append(("metrics_daily", row[0], round(row[1], 2), round(row[2], 1) if row[2] is not None else None))

    return results


def ingest():
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        with conn, conn.cursor() as cur:
            for asset in ASSETS:
                cur.execute(
                    """
                    INSERT INTO catalog_assets (asset_name, asset_type, description, owner, schema_info, updated_at)
                    VALUES (%s, %s, %s, %s, %s, now())
                    ON CONFLICT (asset_name) DO UPDATE SET
                      asset_type  = EXCLUDED.asset_type,
                      description = EXCLUDED.description,
                      owner       = EXCLUDED.owner,
                      schema_info = EXCLUDED.schema_info,
                      updated_at  = now();
                    """,
                    asset,
                )

            for link in LINEAGE:
                cur.execute(
                    """
                    INSERT INTO catalog_lineage (source_asset, target_asset, transformation, updated_at)
                    VALUES (%s, %s, %s, now())
                    ON CONFLICT (source_asset, target_asset) DO UPDATE SET
                      transformation = EXCLUDED.transformation,
                      updated_at     = now();
                    """,
                    link,
                )

            quality_rows = _compute_quality(cur)
            for q in quality_rows:
                cur.execute(
                    """
                    INSERT INTO catalog_quality (asset_name, row_count, completeness_pct, freshness_seconds, checked_at)
                    VALUES (%s, %s, %s, %s, now())
                    ON CONFLICT (asset_name) DO UPDATE SET
                      row_count         = EXCLUDED.row_count,
                      completeness_pct  = EXCLUDED.completeness_pct,
                      freshness_seconds = EXCLUDED.freshness_seconds,
                      checked_at        = now();
                    """,
                    q,
                )
        print(f"Catalogue mis à jour : {len(ASSETS)} assets, {len(LINEAGE)} liens de lignée, {len(quality_rows)} contrôles qualité.")
    finally:
        conn.close()


if __name__ == "__main__":
    ingest()
