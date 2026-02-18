"""
Batch monitoring with Evidently.

Compares reference data (training distribution) against new production data
and generates an HTML report + raises alerts on drift.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, RegressionPreset
from evidently.report import Report

from clv.data import DATA_PATH, compute_rfm, load_raw, preprocess
from clv.train import load_production_model

FEATURE_COLS = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "NumProducts"]
REPORTS_DIR = Path("monitoring/reports")


def build_reference_and_current(df: pd.DataFrame):
    """
    Use first 9 months as reference, last 3 months as 'current' production data.
    Both sets have RFM features + model predictions as target proxy.
    """
    start = df["InvoiceDate"].min()
    cutoff = start + pd.DateOffset(months=9)

    ref_df = df[df["InvoiceDate"] < cutoff]
    cur_df = df[df["InvoiceDate"] >= cutoff]

    ref_rfm = compute_rfm(ref_df, snapshot_date=cutoff)[["CustomerID"] + FEATURE_COLS]
    cur_rfm = compute_rfm(cur_df, snapshot_date=df["InvoiceDate"].max())[["CustomerID"] + FEATURE_COLS]

    return ref_rfm, cur_rfm


def run_monitoring_report(output_path: Path = None) -> dict:
    """Generate Evidently drift report and return summary."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = REPORTS_DIR / "drift_report.html"

    df = preprocess(load_raw(DATA_PATH))
    model = load_production_model()

    ref_rfm, cur_rfm = build_reference_and_current(df)

    # Add predictions
    ref_rfm["prediction"] = np.expm1(model.predict(ref_rfm[FEATURE_COLS]))
    cur_rfm["prediction"] = np.expm1(model.predict(cur_rfm[FEATURE_COLS]))

    column_mapping = ColumnMapping(
        target=None,
        prediction="prediction",
        numerical_features=FEATURE_COLS,
    )

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=ref_rfm,
        current_data=cur_rfm,
        column_mapping=column_mapping,
    )

    report.save_html(str(output_path))
    print(f"Report saved to {output_path}")

    # Extract drift summary
    result = report.as_dict()
    drift_metrics = result["metrics"][0]["result"]
    n_drifted = drift_metrics.get("number_of_drifted_columns", 0)
    share_drifted = drift_metrics.get("share_of_drifted_columns", 0.0)

    summary = {
        "n_drifted_features": n_drifted,
        "share_drifted": share_drifted,
        "alert": share_drifted > 0.5,
    }

    if summary["alert"]:
        print(f"⚠️  ALERT: {n_drifted} features drifted ({share_drifted:.0%}). Consider retraining!")
    else:
        print(f"✅ No significant drift detected ({n_drifted} features drifted).")

    summary_path = REPORTS_DIR / "drift_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    return summary


if __name__ == "__main__":
    run_monitoring_report()
