import json
import os

import requests


def notify_failure(context):
    """Callback d'alerte simple en cas d'échec d'une tâche Airflow.

    Logue toujours l'erreur et envoie un webhook HTTP (ex: Slack/Discord)
    si la variable d'environnement ALERT_WEBHOOK_URL est définie.
    """
    ti = context.get("task_instance")
    dag_id = context["dag"].dag_id if context.get("dag") else "unknown"
    task_id = ti.task_id if ti else "unknown"
    exc = context.get("exception")
    message = f"[AIRFLOW ALERTE] Échec tâche `{dag_id}.{task_id}` : {exc}"
    print(message)

    webhook_url = os.getenv("ALERT_WEBHOOK_URL")
    if webhook_url:
        try:
            requests.post(
                webhook_url,
                data=json.dumps({"text": message}),
                headers={"Content-Type": "application/json"},
                timeout=10,
            ).raise_for_status()
            print(f"Alerte envoyée au webhook {webhook_url}")
        except Exception as err:
            print(f"Impossible d'envoyer l'alerte webhook : {err}")
