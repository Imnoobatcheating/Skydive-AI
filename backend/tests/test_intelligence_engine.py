import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings, VisualObservation
from app.security import SafetyEngine
from app.vision import VisionEngine


@pytest.mark.asyncio
async def test_agent_planning_with_mocked_provider(tmp_path):
    db = Database(tmp_path / "plan.db")
    pm = AIProviderManager(AppSettings())
    mock_plan = {
        "goal": "Open Notepad",
        "reasoning": "Launch Notepad and verify window.",
        "steps": [
            {"action_type": "open_app", "params": {"app": "notepad"}, "description": "Open Notepad", "expected_result": "Notepad window appears", "confidence": 0.95},
            {"action_type": "finish", "params": {"summary": "Notepad opened"}, "description": "Complete task", "confidence": 1.0},
        ],
    }
    with patch.object(pm, "chat", new=AsyncMock(return_value={"content": json.dumps(mock_plan)})):
        agent = AgentCore(db, pm, ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
        plan = await agent.create_plan("Open Notepad")
        assert len(plan.steps) == 2
        assert plan.steps[0].action_type == ActionType.OPEN_APP
        assert plan.steps[0].expected_result == "Notepad window appears"


def test_provider_capability_detection():
    assert AIProviderManager.detect_capabilities("llama3.2", "local")["supports_vision"] is False
    assert AIProviderManager.detect_capabilities("llava:latest", "local")["supports_vision"] is True
    assert AIProviderManager.detect_capabilities("gpt-4o-mini", "cloud")["supports_vision"] is True


def test_low_confidence_requests_user_approval(tmp_path):
    db = Database(tmp_path / "conf.db")
    agent = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
    action = AgentAction(action_type=ActionType.CLICK, params={"x": 100, "y": 100}, description="Uncertain click", confidence=0.35)
    task = db.create_task("Uncertain task", plan={"steps": [action.model_dump()]})
    res = agent.execute_next_step(task["id"], AppSettings(require_confirmation=False), verify_visual=False)
    assert res["status"] == "awaiting_approval"
    assert "Low confidence" in res["approval"]["reason"]


def test_retry_behavior_on_transient_failure(tmp_path):
    db = Database(tmp_path / "retry.db")
    reg = ActionRegistry(DesktopController(), VisionEngine())
    calls = {"n": 0}

    def flaky_exec(_action):
        calls["n"] += 1
        return {"ok": True} if calls["n"] == 2 else {"ok": False, "error": "transient"}

    reg.execute = flaky_exec  # type: ignore
    agent = AgentCore(db, AIProviderManager(AppSettings()), reg, SafetyEngine(), EmergencyStop())
    action = AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.01}, max_retries=1)
    task = db.create_task("Retry task", plan={"steps": [action.model_dump()]})
    res = agent.execute_next_step(task["id"], AppSettings(), verify_visual=False)
    assert res["status"] == "completed"
    assert calls["n"] == 2


def test_pause_resume_and_multistep_persistence(tmp_path):
    db = Database(tmp_path / "multi.db")
    agent = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
    steps = [
        AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.01}, description="Step 1").model_dump(),
        AgentAction(action_type=ActionType.FINISH, params={"summary": "All done"}, description="Step 2").model_dump(),
    ]
    task = db.create_task("Multi-step", plan={"steps": steps})
    agent.pause_task(task["id"])
    assert agent.execute_next_step(task["id"], AppSettings(), verify_visual=False)["status"] == "paused"
    agent.resume_task(task["id"])
    res = agent.run_task(task["id"], AppSettings(), verify_visual=False)
    assert res["status"] == "completed"
    saved = db.get_task(task["id"])
    assert saved is not None and len(saved["steps"]) == 2


def test_visual_observation_and_coordinate_mapping():
    vision = VisionEngine()
    vision.last_size = (1920, 1080)
    assert vision.map_coordinate(0.5, 0.5) == (960, 540)
    ctrl = MagicMock()
    ctrl.get_active_window.return_value = {"title": "Notepad", "hwnd": 1}
    ctrl.list_windows.return_value = [{"title": "Notepad", "hwnd": 1}]
    obs = vision.observe_desktop(ctrl, include_ocr=False)
    assert isinstance(obs, VisualObservation)
    assert obs.elements[0].source == "window_api"
    assert obs.elements[0].confidence == 0.95
