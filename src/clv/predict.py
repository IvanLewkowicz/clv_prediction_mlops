"""Prediction utilities for CLV model."""

import numpy as np
import pandas as pd

from clv.data import compute_rfm

FEATURE_COLS = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "NumProducts"]


def prepare_features(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute RFM features from a transactions dataframe."""
    rfm = compute_rfm(df, snapshot_date=snapshot_date)
    return rfm[["CustomerID"] + FEATURE_COLS]


def predict_clv(model, features_df: pd.DataFrame) -> pd.DataFrame:
    """Run model predictions and convert log-scale back to currency."""
    X = features_df[FEATURE_COLS]
    log_preds = model.predict(X)
    preds = np.expm1(log_preds)  # inverse of log1p

    result = features_df[["CustomerID"]].copy()
    result["predicted_clv"] = preds
    return result


def predict_from_dict(model, input_data: dict) -> float:
    """Single prediction from a feature dict (used by the API)."""
    df = pd.DataFrame([input_data])
    log_pred = model.predict(df[FEATURE_COLS])[0]
    return float(np.expm1(log_pred))
