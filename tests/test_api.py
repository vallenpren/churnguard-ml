"""Integration tests for ChurnGuard FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def high_risk_customer() -> dict:
    return {
        "tenure_months": 3,
        "monthly_charges": 124.5,
        "total_charges": 373.5,
        "contract_type": "Month-to-month",
        "payment_method": "Manual transfer",
        "support_tickets": 7,
        "login_freq_last_30d": 1,
        "days_since_last_activity": 42,
        "has_discount": 0,
    }


@pytest.fixture
def low_risk_customer() -> dict:
    return {
        "tenure_months": 58,
        "monthly_charges": 54.0,
        "total_charges": 3020.0,
        "contract_type": "Two year",
        "payment_method": "Auto-debit",
        "support_tickets": 0,
        "login_freq_last_30d": 25,
        "days_since_last_activity": 1,
        "has_discount": 1,
    }


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] in {"Logistic Regression", "Random Forest", "XGBoost"}
    assert 0.0 < body["optimal_threshold"] < 1.0


def test_metrics_endpoint(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "best_model" in body
    assert "optimal_threshold" in body
    assert "models" in body
    assert len(body["models"]) == 3


def test_predict_valid_input(client: TestClient, high_risk_customer: dict) -> None:
    response = client.post("/predict", json=high_risk_customer)
    assert response.status_code == 200
    body = response.json()

    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["predicted_churn"], bool)
    assert body["risk_tier"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert len(body["top_risk_factors"]) == 3
    for factor in body["top_risk_factors"]:
        assert factor["direction"] in {"+", "-"}
        assert isinstance(factor["shap_value"], float)
        assert factor["display_name"]
    assert isinstance(body["recommended_action"], str)
    assert len(body["recommended_action"]) > 10


def test_predict_invalid_input_returns_422(client: TestClient, high_risk_customer: dict) -> None:
    invalid_payload = {
        **high_risk_customer,
        "tenure_months": 120,  # Out of valid range (1-72)
        "contract_type": "Invalid plan",  # Invalid enum literal
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


def test_predict_batch_endpoint(
    client: TestClient,
    high_risk_customer: dict,
    low_risk_customer: dict,
) -> None:
    payload = {"customers": [high_risk_customer, low_risk_customer]}
    response = client.post("/predict-batch", json=payload)
    assert response.status_code == 200
    body = response.json()

    assert body["total_customers"] == 2
    assert len(body["predictions"]) == 2
    assert 0.0 <= body["average_churn_probability"] <= 1.0

    summary = body["risk_tier_summary"]
    assert set(summary.keys()) == {"Low Risk", "Medium Risk", "High Risk"}
    assert sum(summary.values()) == 2

    # Sanity check directional ranking: high-risk profile > low-risk profile
    assert body["predictions"][0]["churn_probability"] > body["predictions"][1]["churn_probability"]


def test_predict_batch_empty_list_returns_422(client: TestClient) -> None:
    response = client.post("/predict-batch", json={"customers": []})
    assert response.status_code == 422
