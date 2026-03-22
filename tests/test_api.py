from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "models_loaded" in data

def test_predict_anomaly_endpoint():
    # If the models from `artifacts/` don't exist yet, it'll return 503 instead.
    # We accommodate both here as an integration test skeleton.
    payload = {
        "machine_id": 99,
        "temperature": 65.5,
        "vibration": 1.2,
        "pressure": 120.0,
        "rpm": 3000.0,
        "current": 15.0,
        "voltage": 220.0
    }
    
    response = client.post("/predict/anomaly", json=payload)
    assert response.status_code in [200, 503]
    
    if response.status_code == 200:
        data = response.json()
        assert "anomaly_score" in data
        assert "failure_probability" in data
        assert "severity_level" in data
        assert "alert_decision" in data

def test_predict_batch_endpoint():
    payload = {
        "readings": [
            {
                "machine_id": 99,
                "temperature": 65.5,
                "vibration": 1.2,
                "pressure": 120.0,
                "rpm": 3000.0,
                "current": 15.0,
                "voltage": 220.0
            },
            {
                "machine_id": 99,
                "temperature": 75.5,
                "vibration": 2.2,
                "pressure": 140.0,
                "rpm": 3500.0,
                "current": 18.0,
                "voltage": 230.0
            }
        ]
    }
    
    response = client.post("/predict/batch", json=payload)
    assert response.status_code in [200, 503]
    
    if response.status_code == 200:
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 2
