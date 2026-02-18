"""Unit tests for data processing."""

import numpy as np
import pandas as pd
import pytest

from src.data import build_rfm_features, get_feature_columns


def make_sample_df() -> pd.DataFrame:
    """Create minimal fake retail dataframe."""
    return pd.DataFrame(
        {
            "CustomerID": ["C1", "C1", "C1", "C2", "C2", "C3"],
            "InvoiceNo": ["INV1", "INV1", "INV2", "INV3", "INV4", "INV5"],
            "StockCode": ["P1", "P2", "P1", "P3", "P4", "P5"],
            "Quantity": [2, 3, 1, 5, 2, 4],
            "UnitPrice": [10.0, 5.0, 10.0, 8.0, 15.0, 20.0],
            "InvoiceDate": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-01",
                    "2011-03-01",
                    "2011-02-01",
                    "2011-05-01",
                    "2011-04-15",
                ]
            ),
            "Revenue": [20.0, 15.0, 10.0, 40.0, 30.0, 80.0],
        }
    )


def test_build_rfm_features_returns_dataframe():
    df = make_sample_df()
    snapshot = pd.Timestamp("2011-04-01")
    result = build_rfm_features(df, snapshot_date=snapshot)
    assert isinstance(result, pd.DataFrame)


def test_rfm_has_expected_columns():
    df = make_sample_df()
    result = build_rfm_features(df, snapshot_date=pd.Timestamp("2011-04-01"))
    expected = {"CustomerID", "recency", "frequency", "monetary", "avg_order_value", "num_products", "clv_90d", "clv_90d_log"}
    assert expected.issubset(set(result.columns))


def test_recency_is_positive():
    df = make_sample_df()
    result = build_rfm_features(df, snapshot_date=pd.Timestamp("2011-04-01"))
    assert (result["recency"] >= 0).all()


def test_clv_log_is_log1p_of_clv():
    df = make_sample_df()
    result = build_rfm_features(df, snapshot_date=pd.Timestamp("2011-04-01"))
    np.testing.assert_allclose(result["clv_90d_log"], np.log1p(result["clv_90d"]))


def test_clv_non_negative():
    df = make_sample_df()
    result = build_rfm_features(df, snapshot_date=pd.Timestamp("2011-04-01"))
    assert (result["clv_90d"] >= 0).all()


def test_feature_columns_count():
    assert len(get_feature_columns()) == 5


def test_no_null_features_in_rfm():
    df = make_sample_df()
    result = build_rfm_features(df, snapshot_date=pd.Timestamp("2011-04-01"))
    feature_cols = get_feature_columns()
    assert result[feature_cols].isnull().sum().sum() == 0
