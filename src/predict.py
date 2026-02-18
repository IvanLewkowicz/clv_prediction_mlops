"""Load model from MLflow registry and run predictions."""

import os
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = "clv-xgboost"
MODEL_STAGE = os.getenv("MODEL_STAGE", "latest")  # or "Production"


def load_model():
    """Load latest registered model from MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    model = mlflow.xgboost.load_model(model_uri)
    return model


def predict(features: dict | pd.DataFrame) -> float | list[float]:
    """
    Predict CLV (90-day revenue) for one or more customers.

    features: dict with keys recency, frequency, monetary, avg_order_value, num_products
              OR a DataFrame with those columns
    Returns CLV in original currency scale.
    """
    model = load_model()
    if isinstance(features, dict):
        df = pd.DataFrame([features])
    else:
        df = features

    log_pred = model.predict(df)
    clv = np.expm1(log_pred)  # reverse log1p transform
    return float(clv[0]) if len(clv) == 1 else clv.tolist()


if __name__ == "__main__":
    sample = {
        "recency": 30,
        "frequency": 5,
        "monetary": 500.0,
        "avg_order_value": 100.0,
        "num_products": 10,
    }
    result = predict(sample)
    print(f"Predicted 90-day CLV: £{result:.2f}")
