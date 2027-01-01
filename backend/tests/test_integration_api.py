import base64
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from app.config import API_TOKEN
from app.main import app, db, emergency_stop
from app.schemas import ActionType, AgentAction

client = TestClient(app)
AUTH_HEADERS = {"X-Skydive-Token": API_TOKEN}


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert "active_window" in data


def test_auth_required_on_protected_routes():
    res = client.get("/api/settings")
    assert res.status_code == 401
    res_ok = client.get("/api/settings", headers=AUTH_HEADERS)
    assert res_ok.status_code == 200


def test_screenshot_capture_endpoint():
    res = client.get("/api/screen/capture", headers=AUTH_HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["width"] > 0 and data["height"] > 0
    raw = base64.b64decode(data["image_base64"])
    assert raw[:4] == b"\x89PNG"


def test_provider_connection_tests_mocked():
    with patch("app.main.providers.list_local_models", new=AsyncMock(return_value=["llama3.2", "llava"])):
        res = client.post("/api/providers/test", json={"provider": "local"}, headers=AUTH_HEADERS)
        assert res.status_code == 200
        assert res.json()["ok"] is True
        assert "llama3.2" in res.json()["models"]


def test_approval_flow_and_emergency_stop():
    emergency_stop.reset()
    # Create a task with a sensitive action that requires approval
    action = AgentAction(action_type=ActionType.CLICK, description="Click Delete button")
    task = db.create_task(goal="Delete item", plan={"steps": [action.model_dump()]})

    # Step 1: should pause awaiting approval
    step_res = client.post(f"/api/tasks/{task['id']}/step", headers=AUTH_HEADERS)
    assert step_res.status_code == 200
    assert step_res.json()["status"] == "awaiting_approval"

    # Trigger emergency stop: should clear pending approvals and block further execution
    stop_res = client.post("/api/emergency-stop", headers=AUTH_HEADERS)
    assert stop_res.status_code == 200
    assert stop_res.json()["emergency_stopped"] is True

    step_after_stop = client.post(f"/api/tasks/{task['id']}/step", headers=AUTH_HEADERS)
    assert step_after_stop.json()["status"] == "cancelled"

    # Reset emergency stop
    reset_res = client.post("/api/emergency-stop/reset", headers=AUTH_HEADERS)
    assert reset_res.status_code == 200
    assert reset_res.json()["emergency_stopped"] is False
