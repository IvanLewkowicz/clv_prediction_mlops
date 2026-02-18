"""
Integration test: spin up the FastAPI app in-process and call the /predict endpoint.
The model is mocked so no real MLflow server is needed.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


@pytest.fixture
def client():
    """Create a TestClient with a mocked model."""
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([4.0])

    with patch("serve.app.mlflow.xgboost.load_model", return_value=mock_model):
        # Override lifespan by directly setting the module-level model
        import serve.app as app_module
        app_module.model = mock_model
        from serve.app import app
        with TestClient(app) as c:
            yield c
        app_module.model = None


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_endpoint_returns_clv(client):
    payload = {
        "recency": 30,
        "frequency": 5,
        "monetary": 500.0,
        "avg_order_value": 100.0,
        "num_products": 10,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "clv_90d" in data
    assert "customer_segment" in data
    assert data["clv_90d"] > 0


def test_predict_endpoint_segment_high_value(client):
    """High monetary customers should be segmented as high_value."""
    import serve.app as app_module
    app_module.model.predict.return_value = np.array([8.0])  # expm1(8) ~ 2980

    payload = {
        "recency": 5,
        "frequency": 50,
        "monetary": 10000.0,
        "avg_order_value": 200.0,
        "num_products": 80,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["customer_segment"] == "high_value"


def test_predict_batch_endpoint(client):
    import serve.app as app_module
    app_module.model.predict.return_value = np.array([3.0, 5.0])

    payload = [
        {"recency": 30, "frequency": 5, "monetary": 500.0, "avg_order_value": 100.0, "num_products": 10},
        {"recency": 10, "frequency": 20, "monetary": 2000.0, "avg_order_value": 100.0, "num_products": 30},
    ]
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    results = resp.json()
    assert len(results) == 2
    assert all("clv_90d" in r for r in results)
