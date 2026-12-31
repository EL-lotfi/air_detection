# air_detection — Plateforme DataOps / MLOps Qualité de l'Air

> **Travail de groupe** réalisé dans le cadre du module *DataOps & MLOps* (Master Intelligence Artificielle Embarquée — MIAE) par :
> - **Ibrahim El-Lotfi**
> - **Ayyoub Boufoul**

Plateforme complète de surveillance de la qualité de l'air basée sur **Kafka**, **PostgreSQL**, **Apache Airflow**, **MLflow** et **FastAPI**.

## Architecture

```
Capteurs IoT (iot_sim.py)
  -> Kafka [raw_data]
  -> ETL Streaming (consumer.py)
       -> Kafka [processed_data, anomalies]
       -> PostgreSQL [measurements -> metrics_minute]
  -> Airflow
       -> air_quality_daily    (sensors -> agrégats -> qualité -> MLflow train/eval/promote)
       -> air_quality_backfill (recalcul historique metrics_daily)
  -> MLflow Tracking & Registry (@staging -> @champion)
  -> FastAPI Prediction API (:8000)
  -> Dashboard & Data Catalog (:8001)
```

## Structure du projet

```
air_detection/
├── docker-compose.yml            # Kafka, PostgreSQL, Airflow, MLflow
├── sql/
│   ├── schema.sql                # Tables measurements, metrics_daily
│   ├── metrics.sql               # Vue metrics_minute
│   └── catalog.sql               # Tables Data Catalog (assets, lineage, quality)
├── producer/iot_sim.py           # Simulation capteurs IoT -> Kafka raw_data
├── streaming/consumer.py         # ETL Kafka -> validation -> PostgreSQL + anomalies
├── dags/
│   ├── alerts.py                 # Callback d'alerte (log + webhook optionnel)
│   ├── operators/mlflow_operator.py  # Opérateurs Airflow personnalisés MLflow
│   ├── air_quality_daily.py      # Pipeline quotidien complet
│   └── air_quality_backfill.py   # Réexécution historique (start_date / end_date)
├── ml/train.py                   # Comparaison de 3 modèles + MLflow Registry
├── api/main.py                   # API FastAPI (/predict, /health, /reload)
├── catalog/ingest_metadata.py    # Ingestion auto métadonnées, lignée, qualité
└── dashboard/app.py              # Interface web Dashboard + Data Catalog
```

## Démarrage rapide

### 1. Lancer l'infrastructure Docker

```bash
docker compose up -d
```

Interfaces :
- **Airflow** : http://localhost:8080
- **MLflow** : http://localhost:5000

### 2. Initialiser le schéma PostgreSQL

```bash
docker exec -i air_detection-postgres-1 psql -U postgres -d air < sql/schema.sql
docker exec -i air_detection-postgres-1 psql -U postgres -d air < sql/metrics.sql
docker exec -i air_detection-postgres-1 psql -U postgres -d air < sql/catalog.sql
```

### 3. Lancer l'ingestion streaming (Phase 1)

Dans deux terminaux :

```bash
.venv/bin/python streaming/consumer.py
```

```bash
.venv/bin/python producer/iot_sim.py
```

### 4. Entraîner et comparer les modèles MLflow (Phase 3)

```bash
.venv/bin/python ml/train.py
```

Le script compare `LogisticRegression`, `RandomForestClassifier` et `GradientBoostingClassifier`, journalise paramètres/métriques/artefacts (`metrics_report.json`, `confusion_matrix.png`), enregistre le meilleur candidat en `@staging` et ne promeut vers `@champion` que si le score F1 s'améliore.

### 5. Orchestration Airflow (Phase 2)

- **`air_quality_daily`** : vérifie la disponibilité et la fraîcheur via 2 sensors, met à jour `metrics_daily`, contrôle la qualité, entraîne via `MLflowTrainOperator`, compare `@staging` vs `@champion` et promeut via `MLflowPromoteOperator` uniquement si meilleur.
- **`air_quality_backfill`** : déclenchable manuellement avec `start_date` et `end_date` pour recalculer `metrics_daily`.
- **Alertes** : définir la variable d'environnement `ALERT_WEBHOOK_URL` (Slack/Discord) dans le service `airflow` pour activer l'envoi d'alertes HTTP en cas d'échec.

### 6. API de prédiction FastAPI (Phase 3)

```bash
.venv/bin/uvicorn api.main:app --port 8000
```

Exemple :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pm2_5": 180}'
```

Endpoints : `GET /health`, `POST /predict`, `POST /reload`, documentation `/docs`.

### 7. Data Catalog & Dashboard (Phase 4)

Mettre à jour les métadonnées, la lignée et les métriques de qualité :

```bash
.venv/bin/python catalog/ingest_metadata.py
```

Lancer l'interface web :

```bash
.venv/bin/uvicorn dashboard.app:app --port 8001
```

Ouvrir http://localhost:8001.
