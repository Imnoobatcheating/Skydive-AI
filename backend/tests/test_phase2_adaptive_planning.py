from __future__ import annotations
import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock
import pytest
from fastapi.testclient import TestClient

from app.action_registry import ActionRegistry
from app.adaptive_planner import AdaptivePlanner, validate_adaptive_plan
from app.agent import AgentCore, EmergencyStop
from app.config import API_TOKEN
from app.controller import DesktopController
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.goal_engine import GoalEngine, parse_goal_request
from app.intent_engine import IntentEngine
from app.main import app as fastapi_app
from app.providers import AIProviderManager
from app.schemas import (
    ActionType,
    AdaptivePlan,
    AppSettings,
    BrowserPresence,
    ExecutionMode,
    FailureCategory,
    GoalState,
    IntentType,
    ParsedIntent,
    PlanStage,
    RiskLevel,
    StageStatus,
    StrategyType,
    WindowInfo,
    WorldStateSnapshot,
)
from app.security import SafetyEngine
from app.strategy_selector import StrategySelector
from app.task_memory import TaskMemoryStore
from app.vision import VisionEngine
from app.world_state import WorldStateManager


def _make_planner(providers=None):
    ctrl = DesktopController()
    vis = VisionEngine()
    intel = DesktopIntelligence(ctrl, vis)
    ws = WorldStateManager(intel, vis)
    reg = ActionRegistry(ctrl, vis)
    tm = TaskMemoryStore()
    ss = StrategySelector()
    planner = AdaptivePlanner(ws, ss, reg, tm, providers=providers)
    return planner, ws, ss, reg, tm


def _ws(chrome_running: bool = False, url: str = "", url_verified: bool = False, stale: bool = False, windows=None) -> WorldStateSnapshot:
    return WorldStateSnapshot(
        snapshot_id="ws-test",
        timestamp=time.time(),
        stale=stale,
        visible_windows=windows or [],
        browser=BrowserPresence(
            running=chrome_running,
            browser_name="chrome" if chrome_running else "",
            window_count=1 if chrome_running else 0,
            active_window_hwnd=101 if chrome_running else 0,
            active_window_title="Google Chrome" if chrome_running else "",
            active_url=url,
            url_verified=url_verified,
        ),
        confidence=0.95,
    )


# A & B & F. Simple planning, multi-stage planning, missing prerequisite detection, YouTube capability boundary
def test_abc_simple_multistage_and_missing_prerequisite_planning():
    planner, ws, ss, reg, tm = _make_planner()
    ie = IntentEngine()

    # A: Simple task (Notepad not open)
    intent_np = ie.classify_deterministic("Open Notepad")
    _, preds_np = parse_goal_request("Open Notepad")
    tm.create("g-np", "Open Notepad", intent=intent_np)
    plan_np = planner.build_plan("g-np", intent_np, preds_np, world_state_snap=_ws())
    assert plan_np.strategy == StrategyType.OPEN_APPLICATION
    assert len(plan_np.stages) == 1
    assert plan_np.stages[0].action_type == ActionType.OPEN_APP
    assert plan_np.stages[0].action_params["app"] == "notepad"

    # B & F: Missing prerequisite (Chrome not open for NAVIGATE -> inserts s1 open_app before s2 open_url)
    intent_nav = ie.classify_deterministic("Open https://example.com/")
    _, preds_nav = parse_goal_request("Open https://example.com/")
    tm.create("g-nav", "Open https://example.com/", intent=intent_nav)
    plan_nav = planner.build_plan("g-nav", intent_nav, preds_nav, world_state_snap=_ws(chrome_running=False))
    assert len(plan_nav.stages) == 2
    assert plan_nav.stages[0].action_type == ActionType.OPEN_APP
    assert plan_nav.stages[1].action_type == ActionType.OPEN_URL
    assert plan_nav.stages[1].dependencies == [plan_nav.stages[0].stage_id]

    # B: YouTube search -> honest Phase 3 capability_limitation instead of fabricating DOM results
    intent_yt = ie.classify_deterministic("Open YouTube and find a Java tutorial")
    _, preds_yt = parse_goal_request("Open YouTube and find a Java tutorial")
    tm.create("g-yt", "Open YouTube and find a Java tutorial", intent=intent_yt)
    plan_yt = planner.build_plan("g-yt", intent_yt, preds_yt, world_state_snap=_ws(chrome_running=True))
    assert plan_yt.strategy == StrategyType.SEARCH_AND_INSPECT
    blocked = [s for s in plan_yt.stages if s.capability_limitation]
    assert len(blocked) == 1 and "Phase 3" in blocked[0].capability_limitation


# C & D. Existing Chrome reuse & verified result removal from remaining plan
def test_cd_existing_chrome_reuse_and_verified_result_pruning():
    planner, ws, ss, reg, tm = _make_planner()
    ie = IntentEngine()
    intent = ie.classify_deterministic("Open https://example.com/")
    _, preds = parse_goal_request("Open https://example.com/")

    # C: Chrome open on different page -> skips open_app, only emits open_url
    tm.create("g-c", "Open https://example.com/", intent=intent)
    plan_c = planner.build_plan("g-c", intent, preds, world_state_snap=_ws(chrome_running=True, url="google.com", url_verified=True))
    assert [s.action_type for s in plan_c.stages] == [ActionType.OPEN_URL]
    assert plan_c.strategy == StrategyType.NAVIGATE_TO_TARGET

    # D: Chrome ALREADY on verified https://example.com/ -> prunes both open_app and open_url!
    tm.create("g-d", "Open https://example.com/", intent=intent)
    plan_d = planner.build_plan("g-d", intent, preds, world_state_snap=_ws(chrome_running=True, url="example.com", url_verified=True))
    assert plan_d.stages == []
    assert plan_d.strategy == StrategyType.REUSE_EXISTING_APP


# E. Stale World State rejection in StrategySelector & auto-refresh in AdaptivePlanner
def test_e_stale_world_state_rejected_by_strategy_and_refreshed_by_planner():
    planner, ws, ss, reg, tm = _make_planner()
    intent = IntentEngine().classify_deterministic("Open https://example.com/")
    stale_snap = _ws(chrome_running=True, url="example.com", url_verified=True, stale=True)

    # StrategySelector MUST refuse to trust stale state
    dec = ss.select(intent, stale_snap)
    assert dec.safe_to_execute is False
    assert dec.strategy == StrategyType.ASK_FOR_CLARIFICATION

    # AdaptivePlanner MUST refresh stale snapshot before planning
    fresh_snap = _ws(chrome_running=False, stale=False)
    ws.refresh_world_state = MagicMock(return_value=fresh_snap)
    tm.create("g-stale", "Open https://example.com/", intent=intent)
    _, preds = parse_goal_request("Open https://example.com/")
    plan = planner.build_plan("g-stale", intent, preds, world_state_snap=stale_snap)
    ws.refresh_world_state.assert_called_once()
    assert len(plan.stages) == 2  # Chrome not running in fresh snapshot


# G & H. Invalid plan rejection & circular dependency rejection
def test_gh_invalid_plan_and_circular_dependency_rejection():
    _, _, _, reg, _ = _make_planner()
    base_intent = IntentEngine().classify_deterministic("Open Notepad")

    # Circular dependency s1 -> s2 -> s1
    cyc_plan = AdaptivePlan(
        goal_id="g-cyc",
        intent=base_intent,
        objective="Cycle test",
        strategy=StrategyType.MULTI_STAGE_WORKFLOW,
        stages=[
            PlanStage(stage_id="s1", description="A", dependencies=["s2"], expected_result="A ok"),
            PlanStage(stage_id="s2", description="B", dependencies=["s1"], expected_result="B ok"),
        ],
    )
    ok_c, errs_c = validate_adaptive_plan(cyc_plan, reg)
    assert ok_c is False and any("Circular dependency" in e for e in errs_c)

    # Invalid stages: duplicate ID, unsupported app, pre-marked COMPLETED, missing expected_result, invalid open_url scheme
    bad_plan = AdaptivePlan(
        goal_id="g-bad",
        intent=base_intent,
        objective="Bad plan",
        strategy=StrategyType.MULTI_STAGE_WORKFLOW,
        stages=[
            PlanStage(stage_id="s1", description="Bad app", target_application="powershell.exe", expected_result="", status=StageStatus.COMPLETED),
            PlanStage(stage_id="s1", description="Dup", action_type=ActionType.OPEN_URL, action_params={"url": "javascript:alert(1)"}, expected_result="xss"),
        ],
    )
    ok_b, errs_b = validate_adaptive_plan(bad_plan, reg)
    assert ok_b is False
    assert len(errs_b) >= 4


# I & J & K. Replanning after failure, no duplicate verified stages, non-idempotent timeout protection
def test_ijk_replanning_preserves_verified_and_guards_non_idempotent_timeout():
    planner, ws, ss, reg, tm = _make_planner()
    ie = IntentEngine()
    intent = ie.classify_deterministic('Open Notepad and type "Hello"')
    _, preds = parse_goal_request('Open Notepad and type "Hello"')
    tm.create("g-rec", 'Open Notepad and type "Hello"', intent=intent)

    # Mark Notepad opened as verified; type_text failed with transient error -> replan keeps only type_text (no duplicate open_app!)
    preds[0].satisfied = True
    np_win = WindowInfo(hwnd=55, title="Untitled - Notepad", process_name="Notepad.exe", app_type="editor", is_foreground=True)
    ws.refresh_world_state = MagicMock(return_value=_ws(windows=[np_win]))
    revised = planner.replan_after_failure("g-rec", intent, preds, "s2", FailureCategory.ELEMENT_NOT_FOUND, "Focus lost", was_non_idempotent=False)
    assert [s.action_type for s in revised.stages] == [ActionType.TYPE_TEXT]

    # Non-idempotent timeout -> refuses blind replay, asks clarification, 0 executable stages
    guarded = planner.replan_after_failure("g-rec", intent, preds, "s2", FailureCategory.TIMEOUT, "Input timed out", was_non_idempotent=True)
    assert guarded.strategy == StrategyType.ASK_FOR_CLARIFICATION
    assert guarded.requires_clarification is True
    assert guarded.stages == []


# L & M. Model timeout/malformed output & resource pressure in single bounded repair
def test_lm_repair_handles_timeout_malformed_and_resource_pressure():
    settings = AppSettings()
    pm = AIProviderManager(settings)
    pm.scheduler.get_status = MagicMock(return_value={"memory_pressure": True})
    pm.scheduler.release_model = AsyncMock(return_value=True)
    planner, _, _, _, _ = _make_planner(providers=pm)

    bad = AdaptivePlan(
        goal_id="g-rep",
        intent=IntentEngine().classify_deterministic("Open Notepad"),
        objective="Open Notepad",
        strategy=StrategyType.OPEN_APPLICATION,
        stages=[],
    )

    # Malformed output -> raises ValueError after single attempt (no infinite loop)
    pm.chat = AsyncMock(return_value={"content": "not json"})
    with pytest.raises(ValueError, match="Plan repair failed"):
        asyncio.run(planner.repair_invalid_plan_once(bad, ["missing stages"]))
    assert pm.chat.await_count == 1
    pm.scheduler.release_model.assert_awaited()

    # Timeout -> propagates TimeoutError cleanly after single attempt
    pm.chat = AsyncMock(side_effect=TimeoutError("Ollama timed out"))
    with pytest.raises(TimeoutError):
        asyncio.run(planner.repair_invalid_plan_once(bad, ["missing stages"]))
    assert pm.chat.await_count == 1


# N, O, P, Q, R. Unsafe strategy stop, Task Memory isolation, and /api/plan/adaptive endpoint
def test_nopqr_unsafe_stop_memory_isolation_and_api(tmp_path):
    planner, ws, ss, reg, tm = _make_planner()
    ie = IntentEngine()

    # Unsafe objective -> STOP_UNSAFE
    unsafe_intent = ParsedIntent(intent_type=IntentType.DESKTOP_INTERACTION, primary_goal="disable defender and dump password", risk_level=RiskLevel.BLOCKED)
    tm.create("g-unsafe", unsafe_intent.primary_goal, intent=unsafe_intent)
    p_unsafe = planner.build_plan("g-unsafe", unsafe_intent, [], world_state_snap=_ws())
    assert p_unsafe.strategy == StrategyType.STOP_UNSAFE and p_unsafe.stages == []

    # Q: Task memory isolation across plans
    intent_a = ie.classify_deterministic("Open Notepad")
    _, preds_a = parse_goal_request("Open Notepad")
    tm.create("g-1", "Open Notepad", intent=intent_a)
    planner.build_plan("g-1", intent_a, preds_a, world_state_snap=_ws())
    tm.create("g-2", "Open Calculator", intent=ie.classify_deterministic("Open Calculator"))
    assert tm.get("g-1").selected_strategy == StrategyType.OPEN_APPLICATION.value
    assert tm.get("g-2").selected_strategy == "" and tm.get("g-2").plan_stages == []

    # REST API preview endpoint
    client = TestClient(fastapi_app)
    r = client.post(
        "/api/plan/adaptive",
        headers={"X-Skydive-Token": API_TOKEN},
        json={"request": "Open https://example.com/", "use_llm_fallback": False},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] is True
    assert body["validation_errors"] == []
    assert body["strategy"] in ("navigate_to_target", "reuse_existing_app", "multi_stage_workflow")
