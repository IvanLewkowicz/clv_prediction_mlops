"""Model training with MLflow experiment tracking and model registry."""

import os

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "clv-prediction"
REGISTERED_MODEL_NAME = "clv-xgboost"


def get_or_create_experiment(name: str = EXPERIMENT_NAME) -> str:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(name)
    else:
        experiment_id = experiment.experiment_id
    return experiment_id


def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_log(X, y, params: dict | None = None) -> str:
    """Train XGBoost model, log to MLflow, register best model. Returns run_id."""
    if params is None:
        params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        }

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    experiment_id = get_or_create_experiment()
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        model = XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        y_pred = model.predict(X_val)
        metrics = evaluate(y_val, y_pred)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_param("feature_cols", list(X.columns))
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))

        print(f"  RMSE: {metrics['rmse']:.4f} | MAE: {metrics['mae']:.4f} | R2: {metrics['r2']:.4f}")

        # Register model
        model_uri = f"runs:/{run.info.run_id}/model"
        mlflow.sklearn.log_model(model, "model")
        mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

        return run.info.run_id


def load_production_model():
    """Load the latest registered model version."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    if not versions:
        raise RuntimeError("No registered model found. Run training first.")
    latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{latest.version}"
    print(f"Loading model: {REGISTERED_MODEL_NAME} v{latest.version}")
    return mlflow.sklearn.load_model(model_uri)
