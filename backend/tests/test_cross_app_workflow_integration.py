import time
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.action_registry import ActionRegistry
from app.adaptive_planner import AdaptivePlanner
from app.agent import AgentCore, EmergencyStop
from app.autonomy_orchestrator import AutonomyOrchestrator
from app.autonomy_policy import AutonomyPolicy
from app.browser_adapter import BrowserAdapter
from app.browser_perception import HybridBrowserPerception
from app.controller import DesktopController
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.goal_engine import GoalEngine
from app.intent_engine import IntentEngine
from app.interaction_contracts import (
    AppContextState,
    InteractionBackendType,
    UnifiedObservation,
    UnifiedUIElement,
    VerificationStatus,
)
from app.interaction_engine import InteractionEngine
from app.providers import AIProviderManager
from app.schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    BrowserObservation,
    ExecutionMode,
    GoalState,
    WindowInfo,
    WorldStateSnapshot,
)
from app.security import SafetyEngine
from app.semantic_ranker import SemanticRanker
from app.strategy_selector import StrategySelector
from app.task_memory import TaskMemoryStore
from app.vision import VisionEngine
from app.world_state import WorldStateManager


def _make_orchestrator(tmp_path, *, cdp_connected: bool = True):
    db = Database(tmp_path / "phase4c.db")
    settings = AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False)
    pm = AIProviderManager(settings)
    ctrl = MagicMock(spec=DesktopController)
    ctrl.click.return_value = {"ok": True, "x": 150, "y": 120}
    ctrl.type_text.return_value = {"ok": True, "length": 10}
    ctrl.open_url.return_value = {"ok": True, "app": "chrome", "url": "https://www.youtube.com/watch?v=fabric121", "pid": 101}
    ctrl.get_active_window.return_value = {"hwnd": 1001, "title": "Google Chrome"}

    vis = MagicMock(spec=VisionEngine)
    vis.last_size = (1920, 1080)
    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl
    ws = WorldStateManager(di, vis)
    ws.refresh_world_state = MagicMock(return_value=WorldStateSnapshot(snapshot_id="ws-1", timestamp=time.time(), confidence=0.95))
    ws.get_current_world_state = MagicMock(return_value=WorldStateSnapshot(snapshot_id="ws-1", timestamp=time.time(), confidence=0.95))

    reg = ActionRegistry(ctrl, vis)
    safety = SafetyEngine()
    estop = EmergencyStop()
    agent = AgentCore(db, pm, reg, safety, estop)
    ie = IntentEngine(pm)
    ss = StrategySelector()
    tm = TaskMemoryStore()
    ap = AdaptivePlanner(ws, ss, reg, tm, pm)
    ge = GoalEngine(
        db=db,
        agent=agent,
        desktop_intel=di,
        world_state=ws,
        intent_engine=ie,
        task_memory=tm,
        strategy_selector=ss,
        adaptive_planner=ap,
    )

    adapter = MagicMock(spec=BrowserAdapter)
    adapter.is_connected = cdp_connected
    adapter.navigate_tab = AsyncMock(return_value={"ok": True, "url": "https://www.youtube.com/watch?v=fabric121"})
    bp = HybridBrowserPerception(adapter, ctrl, vis, pm)
    ieng = InteractionEngine(adapter, bp, SemanticRanker(), safety, reg, estop)
    policy = AutonomyPolicy(safety)

    orch = AutonomyOrchestrator(
        db=db,
        goal_engine=ge,
        agent=agent,
        world_state=ws,
        intent_engine=ie,
        adaptive_planner=ap,
        strategy_selector=ss,
        browser_perception=bp,
        interaction_engine=ieng,
        autonomy_policy=policy,
        task_memory=tm,
        emergency_stop=estop,
    )
    return orch, tm, ctrl, adapter, bp, ieng, estop


def _uobs(
    *,
    obs_id: str,
    app_id: str = "chrome",
    process_name: str = "chrome.exe",
    hwnd: int = 1001,
    pid: int = 5001,
    title: str = "YouTube - Google Chrome",
    page_url: str = "",
    elements: list[UnifiedUIElement] | None = None,
) -> UnifiedObservation:
    win = WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=pid,
        process_name=process_name,
        app_type="browser" if app_id == "chrome" else "editor",
        is_foreground=True,
        responsive=True,
    )
    return UnifiedObservation(
        observation_id=obs_id,
        app_id=app_id,
        window=win,
        page_url=page_url,
        url_verified=bool(page_url),
        elements=elements or [],
        visible_windows=[win],
        timestamp=time.time(),
        max_age_sec=5.0,
        stale=False,
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )


@pytest.mark.asyncio
async def test_switch_app_with_reobservation_invalidates_stale_and_detects_mismatch(tmp_path):
    orch, tm, _, _, _, _, _ = _make_orchestrator(tmp_path)
    tm.create("g-switch", "Find video on YouTube and write notes in Notepad")
    tm.register_app_context(
        "g-switch",
        AppContextState(task_id="g-switch", app_id="chrome", app_type="browser", process_name="chrome.exe", hwnd=1001, pid=5001, observed_at=time.time()),
    )
    tm.register_app_context(
        "g-switch",
        AppContextState(task_id="g-switch", app_id="notepad", app_type="editor", process_name="notepad.exe", hwnd=2002, pid=6002, observed_at=time.time()),
        set_active=False,
    )

    # 1. Valid switch to Notepad marks Chrome stale, re-observes Notepad, and updates context
    np_obs = _uobs(obs_id="uobs-np", app_id="notepad", process_name="notepad.exe", hwnd=2002, pid=6002, title="Notes - Notepad")
    orch.unified_perception.observe = AsyncMock(return_value=np_obs)
    res_ok = await orch.switch_app_with_reobservation(
        "g-switch", "notepad", AppSettings(), expected_hwnd=2002, expected_process="notepad.exe", pending_next_action="type_notes"
    )
    assert res_ok["ok"] is True
    assert res_ok["status"] == "switched"
    assert tm.get_app_context("g-switch", "chrome", check_freshness=False).stale is True
    np_ctx = tm.get_app_context("g-switch", "notepad", check_freshness=False)
    assert np_ctx is not None and np_ctx.observation_id == "uobs-np" and np_ctx.pending_next_action == "type_notes"

    # 2. Identity mismatch (observed wrong process) invalidates stored context and fails cleanly
    wrong_obs = _uobs(obs_id="uobs-wrong", app_id="other", process_name="other.exe", hwnd=9999, pid=9999, title="Other")
    orch.unified_perception.observe = AsyncMock(return_value=wrong_obs)
    res_mm = await orch.switch_app_with_reobservation("g-switch", "chrome", AppSettings(), expected_hwnd=1001, expected_process="chrome.exe")
    assert res_mm["ok"] is False
    assert res_mm["status"] == "identity_mismatch"
    assert tm.get_app_context("g-switch", "chrome", check_freshness=False).hwnd == 0


@pytest.mark.asyncio
async def test_verified_youtube_selection_integrated_into_orchestrator_success_fail_and_ambiguous(tmp_path):
    orch, tm, _, _, bp, ieng, _ = _make_orchestrator(tmp_path, cdp_connected=True)
    search_obs = BrowserObservation(
        observation_id="bobs-s1",
        browser="chrome",
        page_title="fabric 1.21.11 - YouTube",
        page_url="https://www.youtube.com/results?search_query=fabric+1.21.11",
        url_verified=True,
        observed_at=time.time(),
        is_fresh=True,
        source="cdp",
        confidence=0.95,
    )
    bp.last_observation = search_obs
    bp.observe = AsyncMock(return_value=search_obs)
    ieng.search_and_extract_results = AsyncMock(
        return_value={
            "ok": True,
            "query": "fabric 1.21.11",
            "platform": "youtube",
            "source": "cdp",
            "page_url": search_obs.page_url,
            "page_title": search_obs.page_title,
            "results": [
                {
                    "position": 1,
                    "title": "Install Fabric 1.21.11 Tutorial",
                    "description": "Complete guide",
                    "url": "https://www.youtube.com/watch?v=fabric121",
                    "source_channel": "ModGuide",
                    "result_type": "video",
                    "evidence_source": "cdp",
                    "confidence": 0.95,
                    "relevance_score": 0.92,
                    "ranking_explanation": "strong match",
                }
            ],
            "results_count": 1,
            "auto_played": False,
            "warnings": [],
        }
    )

    # 1. Verified navigation success -> GoalState.COMPLETED + chrome context verified
    ieng.select_and_open_result = AsyncMock(
        return_value={
            "ok": True,
            "status": "completed",
            "verification_status": VerificationStatus.VERIFIED_SUCCESS.value,
            "selected_result": {"title": "Install Fabric 1.21.11 Tutorial", "url": "https://www.youtube.com/watch?v=fabric121"},
            "post_url": "https://www.youtube.com/watch?v=fabric121",
        }
    )
    res_ok = await orch.start_autonomous_goal(
        "Watch tutorial about fabric 1.21.11 on YouTube",
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
    )
    assert res_ok["state"] == GoalState.COMPLETED.value
    ieng.select_and_open_result.assert_awaited_once()
    ctx = tm.get_app_context(res_ok["goal_id"], "chrome", check_freshness=False)
    assert ctx is not None and ctx.last_verified_state

    # 2. Failed post-open verification -> GoalState.FAILED (NEVER reports COMPLETED!)
    ieng.select_and_open_result = AsyncMock(
        return_value={
            "ok": False,
            "status": "failed",
            "verification_status": VerificationStatus.VERIFIED_FAILURE.value,
            "error": "Browser remained on search results page.",
        }
    )
    res_fail = await orch.start_autonomous_goal(
        "Watch tutorial about fabric 1.21.11 on YouTube",
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
    )
    assert res_fail["state"] == GoalState.FAILED.value

    # 3. Ambiguous results -> GoalState.PAUSED asking user to clarify (NEVER guesses!)
    ieng.select_and_open_result = AsyncMock(
        return_value={
            "ok": False,
            "status": "ambiguous",
            "requires_clarification": True,
            "verification_status": VerificationStatus.UNCERTAIN.value,
            "error": "Multiple similarly relevant videos found.",
        }
    )
    res_amb = await orch.start_autonomous_goal(
        "Watch tutorial about fabric 1.21.11 on YouTube",
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
    )
    assert res_amb["state"] == GoalState.PAUSED.value
    assert res_amb["stop_reason"] == "ambiguous_results"

    # 4. Approval required -> GoalState.WAITING_FOR_APPROVAL + BoundApprovalRequest attached
    ieng.select_and_open_result = AsyncMock(
        return_value={
            "ok": False,
            "status": "awaiting_approval",
            "requires_approval": True,
            "verification_status": VerificationStatus.BLOCKED.value,
            "selected_result": {"title": "Install Fabric 1.21.11 Tutorial", "url": "https://www.youtube.com/watch?v=fabric121"},
        }
    )
    res_ap = await orch.start_autonomous_goal(
        "Watch tutorial about fabric 1.21.11 on YouTube",
        AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=True),
    )
    assert res_ap["state"] == GoalState.WAITING_FOR_APPROVAL.value
    assert res_ap["goal_id"] in orch._bound_approvals


@pytest.mark.asyncio
async def test_duplicate_prevention_bounded_recovery_and_emergency_stop_in_cross_app_action(tmp_path):
    orch, tm, ctrl, _, _, _, estop = _make_orchestrator(tmp_path)
    tm.create("g-act", "Cross-app action test")
    tm.record_verified_url("g-act", "https://www.youtube.com/watch?v=already")

    # 1. Duplicate-action prevention skips already-verified URL without invoking router
    dup_res = await orch.execute_cross_app_action(
        "g-act",
        AgentAction(action_type=ActionType.OPEN_URL, params={"url": "https://www.youtube.com/watch?v=already"}),
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        check_live_hwnd=False,
    )
    assert dup_res["ok"] is True
    assert dup_res["duplicate_prevented"] is True

    # 2. Bounded recovery after unchanged click succeeds on retry and records verified state
    btn = UnifiedUIElement(
        element_id="b1",
        observation_id="uobs-0",
        role="Button",
        name="Save",
        bounds=(100, 100, 80, 30),
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )
    obs0 = _uobs(obs_id="uobs-0", app_id="notepad", process_name="notepad.exe", hwnd=2002, pid=6002, title="Notes", elements=[btn])
    obs1 = _uobs(obs_id="uobs-1", app_id="notepad", process_name="notepad.exe", hwnd=2002, pid=6002, title="Notes", elements=[btn.model_copy(update={"observation_id": "uobs-1"})])
    obs2 = _uobs(obs_id="uobs-2", app_id="notepad", process_name="notepad.exe", hwnd=2002, pid=6002, title="Notes", elements=[btn.model_copy(update={"observation_id": "uobs-2"})])
    obs3 = _uobs(obs_id="uobs-3", app_id="notepad", process_name="notepad.exe", hwnd=2002, pid=6002, title="Notes - Saved", elements=[])
    orch.unified_perception.observe = AsyncMock(side_effect=[obs0, obs1, obs2, obs3])

    rec_res = await orch.execute_cross_app_action(
        "g-act",
        AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Save"}, description="Click Save"),
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        target_app="notepad",
        expected_hwnd=2002,
        max_recovery_attempts=1,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert rec_res["ok"] is True
    assert rec_res["recovery_attempts"] == 1
    assert rec_res["verification_status"] == VerificationStatus.VERIFIED_SUCCESS.value
    assert ctrl.click.call_count == 2

    # 3. Emergency Stop denies immediately
    estop.trigger()
    es_res = await orch.execute_cross_app_action(
        "g-act",
        AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Save"}, description="Click Save"),
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        check_live_hwnd=False,
    )
    assert es_res["ok"] is False and es_res["status"] == "denied"
