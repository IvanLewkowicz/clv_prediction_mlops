"""Model training with MLflow experiment tracking and model registry."""

import os
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.data import PROCESSED_FILE, get_feature_columns

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "clv-prediction"


def load_features(path: Path | None = None) -> pd.DataFrame:
    path = path or PROCESSED_FILE
    return pd.read_parquet(path)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train(
    n_estimators: int = 200,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    register: bool = True,
) -> str:
    """Train XGBoost model, log to MLflow, register if requested. Returns run_id."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_features()
    feature_cols = get_feature_columns()
    X = df[feature_cols]
    y = df["clv_90d_log"]  # predict log-transformed CLV

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "random_state": 42,
        "tree_method": "hist",
    }

    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))

        model = XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        val_preds = model.predict(X_val)
        metrics = evaluate(y_val.values, val_preds)
        mlflow.log_metrics(metrics)

        # Also compute metrics in original scale
        metrics_orig = evaluate(np.expm1(y_val.values), np.expm1(val_preds))
        mlflow.log_metrics({f"orig_{k}": v for k, v in metrics_orig.items()})

        print(f"Validation metrics (log scale): {metrics}")
        print(f"Validation metrics (orig scale): {metrics_orig}")

        mlflow.xgboost.log_model(model, artifact_path="model")

        if register:
            model_uri = f"runs:/{run.info.run_id}/model"
            mlflow.register_model(model_uri, "clv-xgboost")
            print(f"Model registered as 'clv-xgboost'")

        return run.info.run_id


if __name__ == "__main__":
    run_id = train()
    print(f"Training complete. Run ID: {run_id}")
