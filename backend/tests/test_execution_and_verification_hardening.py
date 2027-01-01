import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.providers import AIProviderManager
from app.schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    ExecutionMode,
    GoalPredicate,
    TaskBoundaries,
    UIElement,
    VisualObservation,
)
from app.security import SafetyEngine
from app.vision import VisionEngine, count_matching_controls


def test_strict_click_element_ambiguity_and_explicit_occurrence_index():
    vision = VisionEngine()
    vision.last_observation = VisualObservation(
        observation_id="obs-1",
        elements=[
            UIElement(id="obs-1:uia:1", observation_id="obs-1", hwnd=10, process_name="chrome.exe", name="Delete", control_type="Button", source="uia", confidence=0.95, x=100, y=200, width=80, height=30),
            UIElement(id="obs-1:uia:2", observation_id="obs-1", hwnd=10, process_name="chrome.exe", name="Delete", control_type="Button", source="uia", confidence=0.95, x=200, y=200, width=80, height=30),
            UIElement(id="obs-1:uia:3", observation_id="obs-1", hwnd=10, process_name="chrome.exe", name="Delete", control_type="Button", source="uia", confidence=0.95, x=300, y=200, width=80, height=30),
        ],
    )
    ctrl = MagicMock(spec=DesktopController)
    ctrl.click.return_value = {"ok": True}
    reg = ActionRegistry(ctrl, vision)

    # Without occurrence_index -> strictly rejected as ambiguous
    r_amb = reg.execute(AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Delete", "control_type": "Button"}))
    assert r_amb["ok"] is False and r_amb.get("ambiguous") is True
    ctrl.click.assert_not_called()

    # Stale observation_id -> rejected
    r_stale = reg.execute(AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Delete", "control_type": "Button", "occurrence_index": 0, "observation_id": "obs-old"}))
    assert r_stale["ok"] is False and "stale" in r_stale["error"].lower()

    # Explicit occurrence_index=0 -> clicks first Delete button cleanly
    r_ok = reg.execute(AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Delete", "control_type": "Button", "occurrence_index": 0, "observation_id": "obs-1"}))
    assert r_ok["ok"] is True
    ctrl.click.assert_called_once_with(140, 215, "left", 1)


def test_planner_rejects_arbitrary_coordinate_clicks_without_uia_reason(tmp_path):
    db = Database(tmp_path / "coord.db")
    ag = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
    raw = {
        "goal": "Click button",
        "steps": [{"action_type": "click", "params": {"x": 100, "y": 100}, "description": "Guess click"}],
    }
    plan, errors = ag._parse_and_validate_plan(raw, "Click button")
    assert plan is None
    assert any("uia_unavailable_reason" in e for e in errors)


def test_count_delta_and_url_verification(tmp_path):
    db = Database(tmp_path / "delta.db")
    ag = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())

    def _obs(obs_id: str, delete_count: int, url: str = "the-internet.herokuapp.com/add_remove_elements/", img_hash: str = "h"):
        els = [
            UIElement(id=f"{obs_id}:uia:{i}", observation_id=obs_id, name="Delete", control_type="Button", source="uia", confidence=0.95, x=100 + i * 90, y=200, width=80, height=30)
            for i in range(delete_count)
        ]
        return VisualObservation(observation_id=obs_id, image_hash=img_hash, browser_url=url, elements=els)

    # OPEN_URL exact UIA URL check
    url_act = AgentAction(action_type=ActionType.OPEN_URL, params={"url": "https://the-internet.herokuapp.com/add_remove_elements/"})
    v_url_ok = ag.verify_step(url_act, None, _obs("o1", 0), {"ok": True})
    assert v_url_ok.verified is True and v_url_ok.verification_method == "uia_url_check"
    v_url_bad = ag.verify_step(url_act, None, _obs("o2", 0, url="google.com"), {"ok": True})
    assert v_url_bad.verified is False

    # Add Element delta +1
    add_act = AgentAction(
        action_type=ActionType.CLICK_ELEMENT,
        params={"target": "Add Element", "control_type": "Button"},
        expected_control_delta={"control_type": "Button", "name": "Delete", "delta": 1},
    )
    v_add_ok = ag.verify_step(add_act, _obs("o1", 0, img_hash="a"), _obs("o2", 1, img_hash="b"), {"ok": True})
    assert v_add_ok.verified is True and v_add_ok.verification_method == "uia_control_count_delta"

    # Even if image_hash changed, count staying 0 -> 0 MUST FAIL verification!
    v_add_fail = ag.verify_step(add_act, _obs("o1", 0, img_hash="a"), _obs("o3", 0, img_hash="different"), {"ok": True})
    assert v_add_fail.verified is False

    # Delete delta -1
    del_act = AgentAction(
        action_type=ActionType.CLICK_ELEMENT,
        params={"target": "Delete", "control_type": "Button", "occurrence_index": 0},
        expected_control_delta={"control_type": "Button", "name": "Delete", "delta": -1},
    )
    v_del_ok = ag.verify_step(del_act, _obs("o4", 3), _obs("o5", 2), {"ok": True})
    assert v_del_ok.verified is True and v_del_ok.verification_method == "uia_control_count_delta"
    v_del_fail = ag.verify_step(del_act, _obs("o4", 3), _obs("o6", 3), {"ok": True})
    assert v_del_fail.verified is False


@pytest.mark.asyncio
async def test_goal_predicate_blocks_false_completed_and_prevents_blind_timeout_replay(tmp_path):
    db = Database(tmp_path / "goal.db")
    settings = AppSettings(execution_mode=ExecutionMode.TURBO)
    ctrl = MagicMock(spec=DesktopController)
    ctrl.wait.return_value = {"ok": True, "seconds": 0.001}
    vision = VisionEngine()
    reg = ActionRegistry(ctrl, vision)
    ag = AgentCore(db, AIProviderManager(settings), reg, SafetyEngine(), EmergencyStop())

    # 1. Task finishes steps, but final UIA observation has only 1 Delete button instead of 2 -> MUST FAIL!
    t1 = db.create_task("Goal mismatch", plan={"steps": [AgentAction(action_type=ActionType.WAIT, params={"seconds": 0.001}).model_dump()]})
    pred = GoalPredicate(expected_url_contains="the-internet.herokuapp.com/add_remove_elements", expected_control_counts={"Button:Delete": 2})
    obs_wrong = VisualObservation(
        observation_id="obs-f",
        browser_url="the-internet.herokuapp.com/add_remove_elements/",
        elements=[UIElement(id="obs-f:uia:1", name="Delete", control_type="Button", source="uia", x=10, y=10, width=50, height=20)],
    )
    with patch.object(ag, "observe", return_value=obs_wrong):
        res = await ag.run_goal_task(t1["id"], settings, pred, verify_visual=False)
        assert res["status"] == "failed"
        assert res["goal_verification"]["verified"] is False

    # 2. Timeout on non-idempotent Add Element: re-observes and does NOT blindly replay click!
    add_step = AgentAction(
        action_type=ActionType.CLICK_ELEMENT,
        params={"target": "Add Element", "control_type": "Button"},
        expected_control_delta={"control_type": "Button", "name": "Delete", "delta": 1},
    )
    t2 = db.create_task("Timeout test", plan={"steps": [add_step.model_dump()]})
    obs_zero = VisualObservation(
        observation_id="obs-t",
        elements=[UIElement(id="obs-t:uia:1", name="Add Element", control_type="Button", source="uia", x=10, y=10, width=100, height=30)],
    )
    exec_mock = MagicMock(return_value={"ok": False, "error": "Action timed out waiting for UI"})
    with patch.object(ag, "observe", return_value=obs_zero), \
         patch.object(ag, "route_perception", new=AsyncMock(return_value=obs_zero)), \
         patch.object(reg, "execute", side_effect=exec_mock):
        res2 = await ag.run_task_hybrid(t2["id"], settings, boundaries=TaskBoundaries(max_recovery_attempts_per_step=2, max_replan_attempts=0), verify_visual=True)
        assert res2["status"] == "failed"
        assert res2["recovery"]["strategy"] == "non_idempotent_guard"
        assert exec_mock.call_count == 1  # NEVER blindly replayed!
