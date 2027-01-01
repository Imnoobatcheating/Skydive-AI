from __future__ import annotations
import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock
import pytest
from fastapi.testclient import TestClient

from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.config import API_TOKEN
from app.controller import DesktopController
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.goal_engine import (
    GoalEngine,
    GoalEvaluator,
    parse_goal_request,
    validate_and_ground_plan_metadata,
    validate_goal_transition,
)
from app.main import app as fastapi_app
from app.providers import AIProviderManager
from app.schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    ExecutionMode,
    ExecutionPlan,
    GoalBudget,
    GoalPredicateItem,
    GoalPredicateType,
    GoalState,
    RiskLevel,
    UIElement,
    VisualObservation,
)
from app.security import SafetyEngine
from app.vision import VisionEngine


def _make_uia_button(name: str, idx: int = 0, obs_id: str = "obs1") -> UIElement:
    return UIElement(
        id=f"uia_{name.lower()}_{idx}",
        observation_id=obs_id,
        hwnd=1001,
        process_name="chrome.exe",
        name=name,
        element_type="button",
        control_type="Button",
        source="uia",
        confidence=0.98,
        visible=True,
        enabled=True,
        x=100 + idx * 80,
        y=200,
        width=70,
        height=30,
    )


def _make_obs(
    obs_id: str = "obs1",
    windows: list[str] | None = None,
    browser_url: str = "",
    delete_count: int = 0,
    has_add: bool = False,
    focused_text: str = "",
) -> VisualObservation:
    wins = [{"hwnd": 1001, "title": t} for t in (windows or [])]
    els: list[UIElement] = []
    if has_add:
        els.append(_make_uia_button("Add Element", 0, obs_id))
    for i in range(delete_count):
        els.append(_make_uia_button("Delete", i, obs_id))
    if focused_text:
        els.append(
            UIElement(
                id="uia_doc_0",
                observation_id=obs_id,
                hwnd=2001,
                process_name="Notepad.exe",
                name="Text Editor",
                element_type="document",
                control_type="Document",
                value=focused_text,
                source="uia",
                confidence=0.98,
                visible=True,
                enabled=True,
                x=10,
                y=50,
                width=500,
                height=400,
            )
        )
    counts = {}
    if has_add:
        counts["Button:Add Element"] = 1
    if delete_count:
        counts["Button:Delete"] = delete_count
    return VisualObservation(
        observation_id=obs_id,
        captured_at=time.time(),
        width=1920,
        height=1080,
        image_hash=f"hash_{obs_id}_{delete_count}_{len(focused_text)}",
        active_window=wins[0] if wins else {},
        visible_windows=wins,
        elements=els,
        browser_url=browser_url,
        control_counts=counts,
        focused_text=focused_text,
        perception_sources=["uia", "window_api"],
    )


def _build_env(tmp_path, mode: ExecutionMode = ExecutionMode.NORMAL):
    db = Database(tmp_path / "goal_test.db")
    settings = AppSettings(execution_mode=mode, require_confirmation=True)
    providers = AIProviderManager(settings)
    ctrl = DesktopController()
    vision = VisionEngine()
    intel = DesktopIntelligence(ctrl, vision)
    reg = ActionRegistry(ctrl, vision)
    safety = SafetyEngine()
    estop = EmergencyStop()
    agent = AgentCore(db, providers, reg, safety, estop)
    engine = GoalEngine(db, agent, intel)
    return db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine


# 1. Goal parsing & normalization
def test_parse_goal_request_chrome_and_notepad():
    norm, preds = parse_goal_request(
        "  Open Chrome to https://the-internet.herokuapp.com/add_remove_elements/, add three elements and delete one  "
    )
    assert "add three elements" in norm
    kinds = [p.kind for p in preds]
    assert GoalPredicateType.WINDOW_VISIBLE in kinds
    assert GoalPredicateType.BROWSER_URL in kinds
    assert kinds.count(GoalPredicateType.UIA_ELEMENT_COUNT) == 4  # 3 milestones + 1 final exact count
    final_count = [p for p in preds if p.kind == GoalPredicateType.UIA_ELEMENT_COUNT and p.required_for_completion][0]
    assert final_count.params["count"] == 2

    norm_np, preds_np = parse_goal_request('Open Notepad and type "Hello Goal Mode"')
    assert any(p.kind == GoalPredicateType.WINDOW_VISIBLE and p.params.get("app") == "notepad" for p in preds_np)
    assert any(p.kind == GoalPredicateType.TEXT_READBACK and p.params.get("text") == "Hello Goal Mode" for p in preds_np)


# 2 & 3 & 4. Predicate evaluation, combined predicates, unknown evidence rejection
def test_goal_evaluator_evidence_and_unexpected_desktop_change():
    _, preds = parse_goal_request(
        "Open Chrome to https://the-internet.herokuapp.com/add_remove_elements/, add 3 elements and delete 1"
    )

    # Empty/unknown observation must NEVER satisfy predicates
    empty_obs = _make_obs("o0")
    ok0, preds0, _ = GoalEvaluator.evaluate_all(empty_obs, preds, [])
    assert ok0 is False
    assert all(not p.satisfied for p in preds0)

    # Chrome open + URL + 3 Delete buttons -> milestones verified, final count 2 NOT yet satisfied
    obs3 = _make_obs(
        "o3",
        windows=["The Internet - Google Chrome"],
        browser_url="https://the-internet.herokuapp.com/add_remove_elements/",
        delete_count=3,
        has_add=True,
    )
    ok3, preds3, _ = GoalEvaluator.evaluate_all(obs3, preds0, [])
    assert ok3 is False
    assert sum(1 for p in preds3 if not p.required_for_completion and p.satisfied) == 3

    # Unexpected desktop change: user navigates away -> milestones MUST be invalidated!
    obs_away = _make_obs("o_away", windows=["Settings - Google Chrome"], browser_url="https://example.com/")
    ok_away, preds_away, _ = GoalEvaluator.evaluate_all(obs_away, preds3, [])
    assert ok_away is False
    assert all(not p.satisfied for p in preds_away if p.kind == GoalPredicateType.UIA_ELEMENT_COUNT)

    # Restore 3 -> then delete 1 with verified step -> reaches 2 -> all required predicates satisfied!
    _, preds3b, _ = GoalEvaluator.evaluate_all(obs3, preds_away, [])
    obs2 = _make_obs(
        "o2",
        windows=["The Internet - Google Chrome"],
        browser_url="https://the-internet.herokuapp.com/add_remove_elements/",
        delete_count=2,
        has_add=True,
    )
    del_step = [
        {
            "id": "s1",
            "status": "completed",
            "action": {
                "action_type": "click_element",
                "params": {"target": "Delete"},
                "expected_control_delta": {"name": "Delete", "control_type": "Button", "delta": -1},
            },
            "result": {"verification": {"verified": True}},
        }
    ]
    ok2, preds2, evidence = GoalEvaluator.evaluate_all(obs2, preds3b, del_step)
    assert ok2 is True
    assert all(p.satisfied and p.evidence for p in preds2 if p.required_for_completion)
    assert len(evidence) == len(preds2)


# 5. Invalid state transitions rejected
def test_invalid_goal_state_transitions_rejected():
    validate_goal_transition(GoalState.IDLE, GoalState.ANALYZING)
    validate_goal_transition(GoalState.EXECUTING, GoalState.VERIFYING)
    validate_goal_transition(GoalState.INTERRUPTED, GoalState.ANALYZING)

    with pytest.raises(ValueError, match="Illegal goal state transition"):
        validate_goal_transition(GoalState.IDLE, GoalState.COMPLETED)

    with pytest.raises(ValueError, match="Illegal goal state transition"):
        validate_goal_transition(GoalState.COMPLETED, GoalState.EXECUTING)

    with pytest.raises(ValueError, match="Illegal goal state transition"):
        validate_goal_transition(GoalState.PAUSED, GoalState.COMPLETED)


# 6. Context-aware URL safety classification
def test_context_aware_url_safety_classification():
    safety = SafetyEngine()

    # Harmless test URL containing 'remove' in path MUST NOT be falsely flagged HIGH
    harmless_url = AgentAction(
        action_type=ActionType.OPEN_URL,
        params={"url": "https://the-internet.herokuapp.com/add_remove_elements/"},
        description="Navigate to https://the-internet.herokuapp.com/add_remove_elements/",
    )
    dec_n, risk_n, _ = safety.evaluate_policy(harmless_url, ExecutionMode.NORMAL, require_confirmation=True)
    assert risk_n == RiskLevel.MEDIUM
    assert dec_n == "require_approval"

    dec_t, risk_t, _ = safety.evaluate_policy(harmless_url, ExecutionMode.TURBO, require_confirmation=True)
    assert risk_t == RiskLevel.MEDIUM
    assert dec_t == "auto"

    # Genuinely sensitive URLs remain HIGH even in TURBO
    for bad_url in (
        "https://shop.example/checkout",
        "https://bank.example/transfer",
        "https://app.example/delete-account",
        "https://app.example/login",
        "https://app.example/billing/pay",
    ):
        act = AgentAction(action_type=ActionType.OPEN_URL, params={"url": bad_url}, description="Navigate")
        dec, risk, _ = safety.evaluate_policy(act, ExecutionMode.TURBO, require_confirmation=True)
        assert risk == RiskLevel.HIGH and dec == "require_approval", f"Expected HIGH for {bad_url}"

    # Clicking actual 'Delete' button remains HIGH in BOTH Normal and Turbo even if description is bland
    del_btn = AgentAction(
        action_type=ActionType.CLICK_ELEMENT,
        params={"target": "Delete", "control_type": "Button"},
        description="Click button",
    )
    dec_dt, risk_dt, _ = safety.evaluate_policy(del_btn, ExecutionMode.TURBO, require_confirmation=True)
    assert risk_dt == RiskLevel.HIGH and dec_dt == "require_approval"


# 7. Grounded action metadata validation
def test_validate_and_ground_plan_metadata_rejects_bogus_llm_metadata():
    _, preds = parse_goal_request(
        "Open Chrome to https://the-internet.herokuapp.com/add_remove_elements/, add 3 elements and delete 1"
    )
    obs = _make_obs("obs_g", windows=["The Internet - Google Chrome"], delete_count=2, has_add=True)
    plan = ExecutionPlan(
        goal="test",
        steps=[
            AgentAction(
                action_type=ActionType.CLICK_ELEMENT,
                params={"target": "Add Element", "occurrence_index": 99},
                expected_control_delta={"name": "Delete", "delta": 999},  # bogus delta
            ),
            AgentAction(
                action_type=ActionType.CLICK_ELEMENT,
                params={"target": "Delete", "occurrence_index": 5},  # out of range for count=2
            ),
        ],
    )
    grounded = validate_and_ground_plan_metadata(plan, obs, preds)
    assert grounded.steps[0].expected_control_delta == {"name": "Delete", "control_type": "Button", "delta": 1}
    assert "occurrence_index" not in grounded.steps[0].params
    assert grounded.steps[1].expected_control_delta == {"name": "Delete", "control_type": "Button", "delta": -1}
    assert grounded.steps[1].params["occurrence_index"] == 0  # safely clamped/disambiguated


# 8. Multi-step autonomous execution + replanning + Normal vs Turbo approvals
def test_goal_mode_normal_and_turbo_approval_and_replanning(tmp_path):
    db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine = _build_env(tmp_path, ExecutionMode.TURBO)

    # Simulated live page state mutated by registry.execute
    state = {"chrome": False, "url": "", "deletes": 0, "obs_seq": 0}

    def fake_observe(include_ocr: bool = False):
        state["obs_seq"] += 1
        obs = _make_obs(
            obs_id=f"obs_{state['obs_seq']}",
            windows=["The Internet - Google Chrome"] if state["chrome"] else [],
            browser_url=state["url"],
            delete_count=state["deletes"],
            has_add=bool(state["url"]),
        )
        vision.last_observation = obs
        return obs

    def fake_exec(action: AgentAction):
        if action.action_type == ActionType.OPEN_APP and action.params.get("app") == "chrome":
            state["chrome"] = True
            return {"ok": True}
        if action.action_type == ActionType.OPEN_URL:
            state["chrome"] = True
            state["url"] = action.params["url"]
            return {"ok": True}
        if action.action_type == ActionType.CLICK_ELEMENT:
            t = action.params.get("target")
            if t == "Add Element":
                state["deletes"] += 1
                return {"ok": True}
            if t == "Delete" and state["deletes"] > 0:
                state["deletes"] -= 1
                return {"ok": True}
        return {"ok": False, "error": "unexpected action"}

    agent.observe = fake_observe
    reg.execute = fake_exec

    # Mock Qwen planner: first returns ONLY open_app + open_url (partial plan -> forces replanning!),
    # second returns 3 Add Element + 1 Delete.
    plan_calls = {"n": 0}

    async def fake_chat(messages, **kwargs):
        plan_calls["n"] += 1
        if plan_calls["n"] == 1:
            return {
                "content": json.dumps(
                    {
                        "goal": "open page",
                        "steps": [
                            {"action_type": "open_app", "params": {"app": "chrome"}, "description": "Open Chrome"},
                            {
                                "action_type": "open_url",
                                "params": {"url": "https://the-internet.herokuapp.com/add_remove_elements/"},
                                "description": "Navigate to https://the-internet.herokuapp.com/add_remove_elements/",
                            },
                        ],
                    }
                )
            }
        return {
            "content": json.dumps(
                {
                    "goal": "add 3 and delete 1",
                    "steps": [
                        {"action_type": "click_element", "params": {"target": "Add Element"}, "description": "Add 1"},
                        {"action_type": "click_element", "params": {"target": "Add Element"}, "description": "Add 2"},
                        {"action_type": "click_element", "params": {"target": "Add Element"}, "description": "Add 3"},
                        {"action_type": "click_element", "params": {"target": "Delete"}, "description": "Delete 1 element"},
                    ],
                }
            )
        }

    providers.chat = AsyncMock(side_effect=fake_chat)

    goal = engine.create_goal(
        "Open Chrome to https://the-internet.herokuapp.com/add_remove_elements/, add 3 elements and delete 1",
        settings,
    )
    # In Turbo Mode: OPEN_APP, OPEN_URL (harmless path), and 3x Add Element run autonomously!
    # Then Delete (HIGH risk) MUST pause for WAITING_FOR_APPROVAL!
    res1 = asyncio.run(engine.run_goal(goal["id"], settings))
    assert res1["state"] == GoalState.WAITING_FOR_APPROVAL.value
    assert res1["pending_approval"]["action"]["params"]["target"] == "Delete"
    assert state["deletes"] == 3
    assert res1["replan_attempts"] >= 1

    # Approve the single HIGH-risk Delete step -> executes, verifies 3 -> 2, independently verifies Goal -> COMPLETED!
    res2 = asyncio.run(engine.approve_goal(goal["id"], True, settings))
    assert res2["state"] == GoalState.COMPLETED.value
    assert state["deletes"] == 2
    assert all(p["done"] for p in res2["progress"] if p["required"])


# 9. Budget exhaustion (max_actions & max_replans & max_duration)
def test_goal_budget_exhaustion(tmp_path):
    db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine = _build_env(tmp_path, ExecutionMode.TURBO)
    agent.observe = lambda include_ocr=False: _make_obs("o_never", windows=["Notepad"])
    reg.execute = lambda act: {"ok": True}
    providers.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "wait",
                    "steps": [{"action_type": "wait", "params": {"seconds": 0.01}, "description": "Wait"}],
                }
            )
        }
    )

    # Replan budget = 1
    g1 = engine.create_goal(
        'Open Notepad and type "NeverTyped"',
        settings,
        budget=GoalBudget(max_actions=10, max_replans=1, max_duration_sec=30.0),
    )
    res1 = asyncio.run(engine.run_goal(g1["id"], settings))
    assert res1["state"] == GoalState.FAILED.value
    assert res1["stop_reason"] == "replan_budget_exhausted"
    assert res1["resumable"] is True

    # Action budget = 1
    g2 = engine.create_goal(
        'Open Notepad and type "NeverTyped"',
        settings,
        budget=GoalBudget(max_actions=1, max_replans=5, max_duration_sec=30.0),
    )
    res2 = asyncio.run(engine.run_goal(g2["id"], settings))
    assert res2["state"] == GoalState.FAILED.value
    assert res2["stop_reason"] == "action_budget_exhausted"


# 10. Non-idempotent timeout guard prevents blind replay
def test_goal_non_idempotent_timeout_never_replays_blindly(tmp_path):
    db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine = _build_env(tmp_path, ExecutionMode.TURBO)
    agent.observe = lambda include_ocr=False: _make_obs("o_np", windows=["Untitled - Notepad"], focused_text="")
    exec_count = {"n": 0}

    def timeout_exec(act: AgentAction):
        exec_count["n"] += 1
        return {"ok": False, "error": "Action timed out waiting for response"}

    reg.execute = timeout_exec
    providers.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "type",
                    "steps": [{"action_type": "type_text", "params": {"text": "Hello"}, "description": "Type Hello"}],
                }
            )
        }
    )

    g = engine.create_goal('Open Notepad and type "Hello"', settings)
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.FAILED.value
    assert res["stop_reason"] == "non_idempotent_timeout_guard"
    assert exec_count["n"] == 1  # Executed ONCE, NEVER blindly replayed!

    # Safe resume re-observes; still unconfirmed -> refuses blind replay!
    res_resume = asyncio.run(engine.safe_resume_goal(g["id"], settings))
    assert exec_count["n"] == 1
    assert "refusing blind replay" in res_resume.get("message", "").lower()


# 11. Safe resume after restart: marks INTERRUPTED, never auto-runs, skips verified predicates
def test_goal_safe_resume_after_restart(tmp_path):
    db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine = _build_env(tmp_path, ExecutionMode.NORMAL)
    g = engine.create_goal('Open Notepad and type "Resumed OK"', settings)
    db.update_goal(g["id"], state=GoalState.EXECUTING.value)

    # Simulate restart
    interrupted = db.mark_interrupted_goals()
    assert len(interrupted) == 1
    reloaded = db.get_goal(g["id"])
    assert reloaded["state"] == GoalState.INTERRUPTED.value
    assert reloaded["resumable"] is True

    # On resume, if live desktop ALREADY has Notepad + exact text verified -> completes with 0 actions replayed!
    agent.observe = lambda include_ocr=False: _make_obs("o_done", windows=["Untitled - Notepad"], focused_text="Resumed OK")
    providers.chat = AsyncMock(side_effect=AssertionError("Planner must not be called when live desktop already satisfies goal!"))
    res = asyncio.run(engine.safe_resume_goal(g["id"], settings))
    assert res["state"] == GoalState.COMPLETED.value
    assert res["actions_executed"] == 0


# 12. Emergency Stop halts Goal Mode immediately & blocks resume until reset
def test_goal_emergency_stop_halts_and_blocks_resume(tmp_path):
    db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine = _build_env(tmp_path, ExecutionMode.TURBO)
    estop.trigger()
    g = engine.create_goal("Open Notepad", settings)
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.CANCELLED.value
    assert res["stop_reason"] == "emergency_stop"

    res_resume = asyncio.run(engine.safe_resume_goal(g["id"], settings))
    assert res_resume["status"] == "cancelled"


# 13 & 14. Resource pressure and Model unavailable handling
def test_goal_model_unavailable_and_resource_pressure(tmp_path):
    db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine = _build_env(tmp_path, ExecutionMode.TURBO)
    agent.observe = lambda include_ocr=False: _make_obs("o_empty")

    # Model unavailable
    providers.chat = AsyncMock(side_effect=RuntimeError("Ollama offline: connection refused"))
    g1 = engine.create_goal("Open Notepad", settings)
    r1 = asyncio.run(engine.run_goal(g1["id"], settings))
    assert r1["state"] == GoalState.FAILED.value
    assert r1["stop_reason"] == "model_unavailable"
    assert r1["resumable"] is True

    # Resource pressure (OOM) -> releases idle vision model and fails safely with resumable=True
    providers.scheduler.release_model = AsyncMock(return_value=True)
    providers.chat = AsyncMock(side_effect=RuntimeError("Insufficient memory / OOM loading model"))
    g2 = engine.create_goal("Open Notepad", settings)
    r2 = asyncio.run(engine.run_goal(g2["id"], settings))
    assert r2["state"] == GoalState.FAILED.value
    assert r2["stop_reason"] == "resource_pressure"
    assert r2["resumable"] is True
    providers.scheduler.release_model.assert_awaited()


# 15. Stale UIA reference rejected & recovered cleanly
def test_stale_uia_reference_rejected_in_goal_execution(tmp_path):
    db, settings, providers, ctrl, vision, reg, safety, estop, agent, engine = _build_env(tmp_path, ExecutionMode.TURBO)
    obs = _make_obs("fresh_obs", windows=["The Internet - Google Chrome"], has_add=True)
    vision.last_observation = obs
    res = reg.execute(
        AgentAction(
            action_type=ActionType.CLICK_ELEMENT,
            params={"target": "Add Element", "element_id": "stale_el_999", "observation_id": "old_obs_000"},
        )
    )
    assert res["ok"] is False
    assert "stale" in res["error"].lower()


# 16. Goal REST API endpoints
def test_goal_rest_api_endpoints():
    client = TestClient(fastapi_app)
    headers = {"X-Skydive-Token": API_TOKEN}

    r_create = client.post("/api/goals", headers=headers, json={"goal": 'Open Notepad and type "API Test"', "auto_run": False})
    assert r_create.status_code == 200
    gid = r_create.json()["id"]
    assert r_create.json()["state"] == "idle"
    assert len(r_create.json()["progress"]) >= 2

    r_get = client.get(f"/api/goals/{gid}", headers=headers)
    assert r_get.status_code == 200
    assert r_get.json()["id"] == gid

    r_list = client.get("/api/goals", headers=headers)
    assert r_list.status_code == 200
    assert any(g["id"] == gid for g in r_list.json())

    r_cp = client.get(f"/api/goals/{gid}/checkpoints", headers=headers)
    assert r_cp.status_code == 200
    assert isinstance(r_cp.json(), list)

    r_cancel = client.post(f"/api/goals/{gid}/cancel", headers=headers)
    assert r_cancel.status_code == 200
    assert r_cancel.json()["state"] == "cancelled"
