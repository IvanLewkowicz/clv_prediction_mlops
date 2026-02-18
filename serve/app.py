"""FastAPI prediction service."""

import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow.xgboost
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = os.getenv("MODEL_NAME", "clv-xgboost")
MODEL_STAGE = os.getenv("MODEL_STAGE", "latest")

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    model = mlflow.xgboost.load_model(model_uri)
    print(f"Model loaded from {model_uri}")
    yield
    model = None


app = FastAPI(title="CLV Prediction API", version="1.0.0", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    recency: float = Field(..., description="Days since last purchase", example=30)
    frequency: float = Field(..., description="Number of unique invoices", example=5)
    monetary: float = Field(..., description="Total spend to date", example=500.0)
    avg_order_value: float = Field(..., description="Average order value", example=100.0)
    num_products: float = Field(..., description="Unique products purchased", example=10)


class PredictionResponse(BaseModel):
    clv_90d: float
    customer_segment: str


def segment(clv: float) -> str:
    if clv >= 1000:
        return "high_value"
    elif clv >= 300:
        return "medium_value"
    else:
        return "low_value"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([features.model_dump()])
    log_pred = model.predict(df)[0]
    clv = float(np.expm1(log_pred))

    return PredictionResponse(clv_90d=round(clv, 2), customer_segment=segment(clv))


@app.post("/predict/batch")
def predict_batch(customers: list[CustomerFeatures]) -> list[dict[str, Any]]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([c.model_dump() for c in customers])
    log_preds = model.predict(df)
    clvs = np.expm1(log_preds)

    return [
        {"clv_90d": round(float(clv), 2), "customer_segment": segment(float(clv))}
        for clv in clvs
    ]
