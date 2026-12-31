import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import psycopg2
from airflow.sdk import Param, dag, task

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alerts import notify_failure

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "postgres"),
    "dbname": os.getenv("POSTGRES_DB", "air"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "dev"),
}


@dag(
    schedule=None,
    start_date=datetime(2026, 12, 1),
    catchup=False,
    params={
        "start_date": Param(
            default=(date.today() - timedelta(days=7)).isoformat(),
            type="string",
            description="Date de début du backfill (YYYY-MM-DD)",
        ),
        "end_date": Param(
            default=date.today().isoformat(),
            type="string",
            description="Date de fin du backfill (YYYY-MM-DD)",
        ),
    },
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=1),
        "on_failure_callback": notify_failure,
    },
    tags=["air_quality", "backfill"],
)
def air_quality_backfill():
    @task
    def recompute_daily_metrics(params):
        start_d = date.fromisoformat(params["start_date"])
        end_d = date.fromisoformat(params["end_date"])
        if start_d > end_d:
            raise ValueError(f"start_date ({start_d}) > end_date ({end_d})")

        conn = psycopg2.connect(**DB_CONFIG)
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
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
                    WHERE ts::date BETWEEN %s AND %s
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
                    (start_d, end_d),
                )
                rows_upserted = cur.rowcount
        finally:
            conn.close()

        print(f"Backfill terminé ({start_d} -> {end_d}) : {rows_upserted} lignes mises à jour dans metrics_daily")
        return {"start_date": str(start_d), "end_date": str(end_d), "rows": rows_upserted}

    recompute_daily_metrics()


air_quality_backfill()
