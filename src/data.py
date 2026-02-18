"""Data download and feature engineering for CLV prediction."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_FILE = DATA_DIR / "online_retail.xlsx"
PROCESSED_FILE = DATA_DIR / "features.parquet"


def download_data(force: bool = False) -> Path:
    """Download UCI Online Retail dataset if not already present."""
    DATA_DIR.mkdir(exist_ok=True)
    if RAW_FILE.exists() and not force:
        print(f"Data already exists at {RAW_FILE}")
        return RAW_FILE

    print("Downloading Online Retail dataset from UCI ML Repository...")
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    RAW_FILE.write_bytes(response.content)
    print(f"Saved to {RAW_FILE}")
    return RAW_FILE


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load and do minimal cleaning on raw data."""
    path = path or RAW_FILE
    df = pd.read_excel(path, dtype={"CustomerID": str})
    df = df.dropna(subset=["CustomerID"])
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def build_rfm_features(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Build RFM (Recency, Frequency, Monetary) features + CLV label.

    CLV label = total revenue in the 90 days AFTER the snapshot date.
    We train on data before snapshot and predict future revenue.
    """
    if snapshot_date is None:
        # Use midpoint so we have both train features and label
        max_date = df["InvoiceDate"].max()
        snapshot_date = max_date - pd.Timedelta(days=90)

    train_df = df[df["InvoiceDate"] <= snapshot_date]
    future_df = df[df["InvoiceDate"] > snapshot_date]

    # RFM on train window
    rfm = (
        train_df.groupby("CustomerID")
        .agg(
            last_purchase=("InvoiceDate", "max"),
            frequency=("InvoiceNo", "nunique"),
            monetary=("Revenue", "sum"),
            avg_order_value=("Revenue", "mean"),
            num_products=("StockCode", "nunique"),
        )
        .reset_index()
    )
    rfm["recency"] = (snapshot_date - rfm["last_purchase"]).dt.days
    rfm = rfm.drop(columns=["last_purchase"])

    # CLV label = revenue in next 90 days
    future_clv = (
        future_df.groupby("CustomerID")["Revenue"]
        .sum()
        .reset_index()
        .rename(columns={"Revenue": "clv_90d"})
    )

    features = rfm.merge(future_clv, on="CustomerID", how="left")
    features["clv_90d"] = features["clv_90d"].fillna(0)
    # Log-transform target to reduce skew
    features["clv_90d_log"] = np.log1p(features["clv_90d"])

    return features


def get_feature_columns() -> list[str]:
    return ["recency", "frequency", "monetary", "avg_order_value", "num_products"]


def prepare_dataset(raw_path: Path | None = None, save: bool = True) -> pd.DataFrame:
    """End-to-end: load raw → build features → optionally save."""
    df = load_raw(raw_path)
    features = build_rfm_features(df)
    if save:
        features.to_parquet(PROCESSED_FILE, index=False)
        print(f"Saved features to {PROCESSED_FILE}")
    return features


if __name__ == "__main__":
    download_data()
    prepare_dataset()
