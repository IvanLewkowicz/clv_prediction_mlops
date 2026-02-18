"""Model monitoring with Evidently - data drift + prediction drift reports."""

from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, RegressionPreset
from evidently.report import Report

from src.data import PROCESSED_FILE, get_feature_columns

MONITORING_DIR = Path(__file__).parent.parent / "monitoring" / "reports"


def generate_drift_report(
    reference_path: Path | None = None,
    current_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """
    Generate an Evidently HTML data drift report.

    Uses first 70% of data as reference, last 30% as current production batch.
    """
    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    output_path = output_path or MONITORING_DIR / "drift_report.html"

    df = pd.read_parquet(reference_path or PROCESSED_FILE)
    feature_cols = get_feature_columns()

    split = int(len(df) * 0.7)
    reference = df.iloc[:split][feature_cols + ["clv_90d_log"]]
    current = df.iloc[split:][feature_cols + ["clv_90d_log"]]

    column_mapping = ColumnMapping(target="clv_90d_log", numerical_features=feature_cols)

    report = Report(metrics=[DataDriftPreset(), RegressionPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=column_mapping)
    report.save_html(str(output_path))
    print(f"Drift report saved to {output_path}")
    return output_path


def check_drift_alert(reference_path: Path | None = None) -> bool:
    """
    Returns True if significant data drift is detected (triggers retraining alert).
    Checks if more than 50% of features have drifted.
    """
    from evidently.test_suite import TestSuite
    from evidently.tests import TestNumberOfDriftedColumns

    df = pd.read_parquet(reference_path or PROCESSED_FILE)
    feature_cols = get_feature_columns()
    split = int(len(df) * 0.7)

    reference = df.iloc[:split][feature_cols]
    current = df.iloc[split:][feature_cols]

    suite = TestSuite(tests=[TestNumberOfDriftedColumns(lt=len(feature_cols) // 2 + 1)])
    suite.run(reference_data=reference, current_data=current)
    result = suite.as_dict()
    passed = result["summary"]["all_passed"]

    if not passed:
        print("⚠️  ALERT: Significant data drift detected! Consider retraining.")
    else:
        print("✅ No significant data drift detected.")
    return not passed


if __name__ == "__main__":
    generate_drift_report()
    check_drift_alert()
