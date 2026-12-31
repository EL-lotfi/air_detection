import os

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import BaseModel, Field

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "air_anomaly")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

mlflow.set_tracking_uri(MLFLOW_URI)
app = FastAPI(title="Détection d'anomalies, qualité de l'air")

_state = {"model": None, "version": None}


def load_champion():
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    _state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    _state["version"] = mv.version


load_champion()


class Measure(BaseModel):
    pm2_5: float = Field(ge=0, le=1000)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS,
        "version": _state["version"],
    }


@app.post("/reload")
def reload_model():
    load_champion()
    return {"reloaded": True, "version": _state["version"]}


@app.post("/predict")
def predict(m: Measure):
    pred = _state["model"].predict(pd.DataFrame([{"pm2_5": m.pm2_5}]))[0]
    return {
        "pm2_5": m.pm2_5,
        "anomaly": bool(pred),
        "model_version": _state["version"],
    }
