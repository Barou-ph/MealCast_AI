
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health_and_overview():
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    overview = client.get("/api/overview")
    assert overview.status_code == 200
    assert overview.json()["kpis"]["train_rows"] == 456548

def test_forecast_endpoint():
    response = client.post("/api/forecast", json={
        "center_id": 55, "meal_id": 1885, "week": 146,
        "checkout_price": 158.11, "base_price": 159.11,
        "emailer_for_promotion": 0, "homepage_featured": 0
    })
    assert response.status_code == 200
    body = response.json()
    assert body["week"] == 146
    assert body["predicted_orders"] >= 0

def test_forecast_returns_recursive_path_and_decision_signal():
    response = client.post("/api/forecast", json={
        "center_id": 55, "meal_id": 1885, "week": 150,
        "checkout_price": 158.11, "base_price": 159.11,
        "emailer_for_promotion": 0, "homepage_featured": 0
    })
    assert response.status_code == 200
    body = response.json()
    assert len(body["forecast_path"]) == 4
    assert body["forecast_path"][0]["week"] == 146
    assert body["forecast_path"][-1]["week"] == 150
    assert [x["week"] for x in body["forecast_path"]] == [146, 147, 149, 150]
    assert isinstance(body["decision_signal"], str)


def test_submission_download():
    response = client.get("/api/submission/download")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert response.content.startswith(b"id,num_orders")
