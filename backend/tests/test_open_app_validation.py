import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController, normalize_allowed_app
from app.database import Database
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings, RiskLevel
from app.security import SafetyEngine
from app.vision import VisionEngine


def test_open_app_aliases_normalize_to_canonical_keys():
    assert normalize_allowed_app("Notepad") == "notepad"
    assert normalize_allowed_app("notepad") == "notepad"
    assert normalize_allowed_app("notepad.exe") == "notepad"
    assert normalize_allowed_app("Calculator") == "calc"
    assert normalize_allowed_app("calc") == "calc"
    assert normalize_allowed_app("Paint") == "mspaint"
    assert normalize_allowed_app("mspaint") == "mspaint"


def test_open_app_rejects_empty_missing_unsupported_and_paths():
    reg = ActionRegistry(DesktopController(), VisionEngine())

    # Empty app
    ok, err = reg.validate_action(AgentAction(action_type=ActionType.OPEN_APP, params={"app": ""}))
    assert ok is False and "app" in err.lower()

    # Missing app
    ok, err = reg.validate_action(AgentAction(action_type=ActionType.OPEN_APP, params={}))
    assert ok is False and "app" in err.lower()

    # Unsupported executables
    for bad in ("cmd", "cmd.exe", "powershell", "powershell.exe", "regedit"):
        ok, err = reg.validate_action(AgentAction(action_type=ActionType.OPEN_APP, params={"app": bad}))
        assert ok is False and "unsupported" in err.lower()

    # Arbitrary paths
    for path_val in (r"C:\Windows\System32\notepad.exe", r"..\notepad.exe", "/usr/bin/notepad"):
        ok, err = reg.validate_action(AgentAction(action_type=ActionType.OPEN_APP, params={"app": path_val}))
        assert ok is False and "unsupported" in err.lower()


@pytest.mark.asyncio
async def test_malformed_ai_json_rejected_after_bounded_repair(tmp_path):
    db = Database(tmp_path / "malformed.db")
    pm = AIProviderManager(AppSettings())
    bad_plan = {
        "goal": "Open Notepad",
        "steps": [{"action_type": "open_app", "params": {}, "description": "Open Notepad"}],
    }
    mock_chat = AsyncMock(return_value={"content": json.dumps(bad_plan)})
    with patch.object(pm, "chat", new=mock_chat):
        agent = AgentCore(db, pm, ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
        with pytest.raises(ValueError, match="stage=validation"):
            await agent.create_plan("Open Notepad")
        # Initial call + 1 bounded repair attempt = 2 calls max
        assert mock_chat.await_count == 2


@pytest.mark.asyncio
async def test_bounded_plan_repair_recovers_malformed_open_app(tmp_path):
    db = Database(tmp_path / "repair.db")
    pm = AIProviderManager(AppSettings())
    bad_plan = {"goal": "Open Notepad", "steps": [{"action_type": "open_app", "params": {}}]}
    good_plan = {
        "goal": "Open Notepad",
        "steps": [{"action_type": "open_app", "params": {"app": "Notepad.exe"}, "description": "Open Notepad"}],
    }
    mock_chat = AsyncMock(side_effect=[{"content": json.dumps(bad_plan)}, {"content": json.dumps(good_plan)}])
    with patch.object(pm, "chat", new=mock_chat):
        agent = AgentCore(db, pm, ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
        plan = await agent.create_plan("Open Notepad")
        assert len(plan.steps) == 1
        assert plan.steps[0].params["app"] == "notepad"


def test_valid_open_app_reaches_controller_with_canonical_param():
    ctrl = MagicMock(spec=DesktopController)
    ctrl.open_app.return_value = {"ok": True, "app": "notepad", "exe": "notepad.exe", "pid": 1234}
    reg = ActionRegistry(ctrl, VisionEngine())
    action = AgentAction(action_type=ActionType.OPEN_APP, params={"app": "Notepad.exe"})
    res = reg.execute(action)
    assert res["ok"] is True
    ctrl.open_app.assert_called_once_with("notepad")


def test_safety_and_approval_unchanged_for_open_app_and_type_text():
    safety = SafetyEngine()
    req_open, risk_open, _ = safety.assess_action(
        AgentAction(action_type=ActionType.OPEN_APP, params={"app": "notepad"}, description="Open Notepad"),
        require_confirmation=True,
    )
    assert req_open is False and risk_open == RiskLevel.LOW

    req_type, risk_type, _ = safety.assess_action(
        AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "Hello"}, description="Type text"),
        require_confirmation=True,
    )
    assert req_type is True and risk_type == RiskLevel.MEDIUM
