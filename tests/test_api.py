"""Tests for the FastAPI service.

The tests run against the committed artifact in ``artifacts/`` so that they
check the model that is actually deployed.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from realestate.api import app

VALID_PROPERTY = {
    "location": "Whitefield",
    "total_sqft": 1500,
    "bhk": 3,
    "bath": 3,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_the_model(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"]
    assert payload["r2"] > 0.8


def test_locations_are_listed(client):
    response = client.get("/api/locations")
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] > 100
    assert "Whitefield" in payload["locations"]


def test_predict_returns_a_sane_estimate(client):
    response = client.post("/api/predict", json=VALID_PROPERTY)
    assert response.status_code == 200
    payload = response.json()
    assert payload["estimated_price_lakh"] > 0
    low, high = payload["price_range_lakh"]
    assert low <= payload["estimated_price_lakh"] <= high
    assert payload["price_per_sqft"] > 0
    assert payload["model"]
    assert "₹" in payload["formatted_price"]


def test_predict_accepts_optional_inputs(client):
    response = client.post(
        "/api/predict",
        json=dict(VALID_PROPERTY, balcony=3, ready_to_move=False),
    )
    assert response.status_code == 200
    assert response.json()["balcony"] == 3
    assert response.json()["ready_to_move"] is False


@pytest.mark.parametrize(
    "payload",
    [
        dict(VALID_PROPERTY, total_sqft=10),
        dict(VALID_PROPERTY, total_sqft=99_999),
        dict(VALID_PROPERTY, bhk=0),
        dict(VALID_PROPERTY, bhk=25),
        dict(VALID_PROPERTY, bath=0),
        dict(VALID_PROPERTY, location=""),
    ],
)
def test_invalid_input_is_rejected_with_422(client, payload):
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_unknown_fields_are_rejected(client):
    response = client.post("/api/predict", json=dict(VALID_PROPERTY, nonsense=1))
    assert response.status_code == 422


def test_unknown_location_returns_404_with_suggestions(client):
    response = client.post(
        "/api/predict", json=dict(VALID_PROPERTY, location="Whitefeild")
    )
    assert response.status_code == 404
    payload = response.json()
    assert "Whitefield" in payload["detail"]
    assert "Whitefield" in response.headers.get("X-Suggested-Locations", "")


def test_location_matching_ignores_case_and_padding(client):
    response = client.post(
        "/api/predict", json=dict(VALID_PROPERTY, location="  whitefield  ")
    )
    assert response.status_code == 200
    assert response.json()["location"] == "Whitefield"


def test_compare_returns_localities_priced_for_the_same_configuration(client):
    response = client.post("/api/compare", json=VALID_PROPERTY)
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) > 1
    assert any(item["is_selected"] for item in items)
    assert all(item["estimated_price_lakh"] > 0 for item in items)


def test_compare_rejects_an_unknown_location(client):
    response = client.post(
        "/api/compare", json=dict(VALID_PROPERTY, location="Atlantis")
    )
    assert response.status_code == 404


def test_metrics_expose_the_benchmark(client):
    response = client.get("/api/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"]
    assert payload["metrics"]["r2"] > 0.8
    assert payload["benchmark"]
    assert payload["grouped_importances"]
    assert payload["location_stats"]


def test_routes_work_without_the_api_prefix(client):
    assert client.get("/health").status_code == 200
    assert client.get("/locations").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.post("/predict", json=VALID_PROPERTY).status_code == 200


def test_openapi_schema_is_generated(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert "/api/predict" in schema["paths"]
