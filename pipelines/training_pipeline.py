"""Prefect workflow for the CLV training pipeline."""

from pathlib import Path

from prefect import flow, task

from clv.data import DATA_PATH, download_data, load_raw, make_dataset, preprocess
from clv.train import train_and_log


@task(name="download-data", retries=2)
def task_download_data():
    if not DATA_PATH.exists():
        download_data(DATA_PATH)
    else:
        print(f"Data already exists at {DATA_PATH}, skipping download.")


@task(name="load-and-preprocess")
def task_load_and_preprocess():
    df = load_raw(DATA_PATH)
    df = preprocess(df)
    print(f"Loaded {len(df):,} transactions from {df['CustomerID'].nunique():,} customers.")
    return df


@task(name="feature-engineering")
def task_feature_engineering(df):
    X, y, feature_cols = make_dataset(df, train_months=9)
    print(f"Dataset shape: {X.shape}, target mean: {y.mean():.3f}")
    return X, y, feature_cols


@task(name="train-model")
def task_train_model(X, y):
    print("Training XGBoost model...")
    run_id = train_and_log(X, y)
    print(f"MLflow run_id: {run_id}")
    return run_id


@flow(name="clv-training-pipeline", log_prints=True)
def training_pipeline():
    """End-to-end CLV training pipeline."""
    task_download_data()
    df = task_load_and_preprocess()
    X, y, feature_cols = task_feature_engineering(df)
    run_id = task_train_model(X, y)
    print(f"Pipeline complete. Run ID: {run_id}")
    return run_id


if __name__ == "__main__":
    training_pipeline()
