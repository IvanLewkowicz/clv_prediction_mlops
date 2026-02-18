"""FastAPI service for CLV predictions."""

import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from clv.predict import FEATURE_COLS, predict_from_dict
from clv.train import MLFLOW_TRACKING_URI, load_production_model

# Global model cache
model_cache: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_cache["model"] = load_production_model()
    print("Model loaded successfully.")
    yield
    model_cache.clear()


app = FastAPI(
    title="CLV Prediction API",
    description="Predict Customer Lifetime Value using RFM features.",
    version="1.0.0",
    lifespan=lifespan,
)


class CLVInput(BaseModel):
    Recency: int = Field(..., description="Days since last purchase", example=30)
    Frequency: int = Field(..., description="Number of unique invoices", example=5)
    Monetary: float = Field(..., description="Total revenue from customer", example=250.0)
    AvgOrderValue: float = Field(..., description="Average order value", example=50.0)
    NumProducts: int = Field(..., description="Number of unique products purchased", example=10)


class CLVOutput(BaseModel):
    predicted_clv: float
    currency: str = "GBP"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in model_cache}


@app.post("/predict", response_model=CLVOutput)
def predict(input_data: CLVInput):
    if "model" not in model_cache:
        raise HTTPException(status_code=503, detail="Model not loaded")
    features = input_data.model_dump()
    predicted_clv = predict_from_dict(model_cache["model"], features)
    return CLVOutput(predicted_clv=round(predicted_clv, 2))


@app.get("/")
def root():
    return {"message": "CLV Prediction API - visit /docs for the Swagger UI"}
