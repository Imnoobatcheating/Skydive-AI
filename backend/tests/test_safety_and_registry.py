from app.action_registry import ActionRegistry
from app.controller import DesktopController
from app.schemas import ActionType, AgentAction, RiskLevel
from app.security import SafetyEngine
from app.vision import VisionEngine


def test_safety_blocks_dangerous_hotkey():
    safety = SafetyEngine()
    action = AgentAction(action_type=ActionType.HOTKEY, params={"keys": ["ctrl", "alt", "del"]})
    req, risk, _ = safety.assess_action(action)
    assert risk == RiskLevel.BLOCKED
    assert req is False


def test_safety_requires_approval_for_sensitive_action():
    safety = SafetyEngine()
    action = AgentAction(action_type=ActionType.CLICK, description="Click Delete account button")
    req, risk, _ = safety.assess_action(action, require_confirmation=True)
    assert risk == RiskLevel.HIGH
    assert req is True


def test_registry_allows_only_allowlisted_actions():
    reg = ActionRegistry(DesktopController(), VisionEngine())
    assert reg.is_allowed(ActionType.CLICK)
    assert reg.is_allowed(ActionType.FINISH)
    res = reg.execute(AgentAction(action_type=ActionType.FINISH, params={"summary": "Done"}))
    assert res["ok"] is True
    assert res["summary"] == "Done"
