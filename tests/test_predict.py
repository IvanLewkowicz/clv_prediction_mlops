"""Unit tests for prediction logic (mocking MLflow)."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch


def make_mock_model(return_value=np.array([3.5])):
    """Create a mock XGBoost model."""
    model = MagicMock()
    model.predict.return_value = return_value
    return model


def test_predict_returns_float():
    """predict() with a single customer dict returns a float."""
    with patch("src.predict.load_model") as mock_load:
        mock_load.return_value = make_mock_model(np.array([3.5]))
        from src.predict import predict
        result = predict({"recency": 30, "frequency": 5, "monetary": 500.0, "avg_order_value": 100.0, "num_products": 10})
        assert isinstance(result, float)
        assert result > 0


def test_predict_reverses_log_transform():
    """CLV prediction should be expm1 of model output."""
    log_pred = 4.0
    expected_clv = float(np.expm1(log_pred))
    with patch("src.predict.load_model") as mock_load:
        mock_load.return_value = make_mock_model(np.array([log_pred]))
        from src.predict import predict
        result = predict({"recency": 10, "frequency": 3, "monetary": 200.0, "avg_order_value": 66.0, "num_products": 5})
        assert abs(result - expected_clv) < 0.01


def test_predict_batch_returns_list():
    """predict() with a DataFrame returns a list."""
    with patch("src.predict.load_model") as mock_load:
        mock_load.return_value = make_mock_model(np.array([3.0, 4.0]))
        from src.predict import predict
        df = pd.DataFrame([
            {"recency": 10, "frequency": 3, "monetary": 200.0, "avg_order_value": 66.0, "num_products": 5},
            {"recency": 20, "frequency": 8, "monetary": 800.0, "avg_order_value": 100.0, "num_products": 15},
        ])
        result = predict(df)
        assert isinstance(result, list)
        assert len(result) == 2


def test_predict_zero_clv_for_very_low_prediction():
    """Log pred of 0 should map to expm1(0) = 0."""
    with patch("src.predict.load_model") as mock_load:
        mock_load.return_value = make_mock_model(np.array([0.0]))
        from src.predict import predict
        result = predict({"recency": 365, "frequency": 1, "monetary": 10.0, "avg_order_value": 10.0, "num_products": 1})
        assert abs(result) < 0.01
