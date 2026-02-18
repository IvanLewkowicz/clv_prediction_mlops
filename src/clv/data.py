"""Data loading, preprocessing and feature engineering for CLV prediction."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
DATA_PATH = Path("data/online_retail.xlsx")


def download_data(path: Path = DATA_PATH) -> None:
    """Download the UCI Online Retail dataset."""
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from UCI repository...")
    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)
    print(f"Saved to {path}")


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw Excel file."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `make download-data` first."
        )
    return pd.read_excel(path, engine="openpyxl")


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataframe."""
    df = df.dropna(subset=["CustomerID"]).copy()
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary features per customer."""
    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
            AvgOrderValue=("Revenue", "mean"),
            NumProducts=("StockCode", "nunique"),
        )
        .reset_index()
    )
    return rfm


def make_dataset(df: pd.DataFrame, train_months: int = 9):
    """
    Split into observation period (train_months) and target period (remainder).

    Returns X (features), y (CLV target) and the feature column names.
    """
    start = df["InvoiceDate"].min()
    cutoff = start + pd.DateOffset(months=train_months)

    train_df = df[df["InvoiceDate"] < cutoff]
    target_df = df[df["InvoiceDate"] >= cutoff]

    rfm = compute_rfm(train_df, snapshot_date=cutoff)

    # Target = total revenue per customer in the remaining period
    target = (
        target_df.groupby("CustomerID")["Revenue"]
        .sum()
        .reset_index()
        .rename(columns={"Revenue": "CLV"})
    )

    merged = rfm.merge(target, on="CustomerID", how="left")
    merged["CLV"] = merged["CLV"].fillna(0)
    # Log-transform target to reduce skewness
    merged["CLV"] = np.log1p(merged["CLV"])

    feature_cols = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "NumProducts"]
    X = merged[feature_cols]
    y = merged["CLV"]

    return X, y, feature_cols
