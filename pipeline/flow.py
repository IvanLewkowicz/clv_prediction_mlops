"""Prefect workflow orchestration for the full CLV training pipeline."""

from pathlib import Path

from prefect import flow, task, get_run_logger

from src.data import download_data, prepare_dataset
from src.monitor import check_drift_alert, generate_drift_report
from src.train import train


@task(name="download-data", retries=2)
def task_download():
    logger = get_run_logger()
    path = download_data()
    logger.info(f"Data downloaded to {path}")
    return path


@task(name="prepare-features")
def task_prepare(raw_path: Path):
    logger = get_run_logger()
    features = prepare_dataset(raw_path)
    logger.info(f"Built features for {len(features)} customers")
    return features


@task(name="train-model")
def task_train():
    logger = get_run_logger()
    run_id = train(n_estimators=200, max_depth=4, learning_rate=0.05, register=True)
    logger.info(f"Training complete. MLflow run_id: {run_id}")
    return run_id


@task(name="generate-monitoring-report")
def task_monitor():
    logger = get_run_logger()
    report_path = generate_drift_report()
    drift_detected = check_drift_alert()
    if drift_detected:
        logger.warning("Data drift detected! Retraining was triggered.")
    logger.info(f"Monitoring report at {report_path}")
    return drift_detected


@flow(name="clv-training-pipeline", log_prints=True)
def clv_pipeline(force_download: bool = False):
    """Full end-to-end pipeline: download -> features -> train -> monitor."""
    raw_path = task_download()
    task_prepare(raw_path)
    run_id = task_train()
    task_monitor()
    print(f"Pipeline complete. Run ID: {run_id}")
    return run_id


if __name__ == "__main__":
    clv_pipeline()
