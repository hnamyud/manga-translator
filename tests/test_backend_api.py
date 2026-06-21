from fastapi.testclient import TestClient

from backend.main import app


def test_health_returns_ok():
    client = TestClient(app)

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_meta_returns_providers_and_styles():
    client = TestClient(app)

    response = client.get("/api/meta")

    assert response.status_code == 200
    data = response.json()
    assert data["providers"] == ["anthropic", "google", "openai"]
    assert "scanlation" in data["styles"]


def test_settings_round_trip(monkeypatch):
    saved = {}

    monkeypatch.setattr("backend.main.config.load", lambda: {
        "providers": {"anthropic": {"api_key": "", "default_model": "claude-test"}},
        "iopaint_port": 8081,
        "default_provider": "anthropic",
        "default_style": "scanlation",
    })
    monkeypatch.setattr("backend.main.config.save", lambda cfg: saved.update(cfg))

    client = TestClient(app)
    payload = {
        "providers": {"anthropic": {"api_key": "sk-test", "default_model": "claude-test"}},
        "iopaint_port": 8082,
        "default_provider": "anthropic",
        "default_style": "literal",
    }

    response = client.put("/api/settings", json=payload)

    assert response.status_code == 200
    assert response.json()["default_style"] == "literal"
    assert saved["iopaint_port"] == 8082
