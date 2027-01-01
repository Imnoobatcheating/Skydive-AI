from __future__ import annotations
import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient

from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.config import API_TOKEN
from app.controller import DesktopController
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.goal_engine import GoalEngine
from app.intent_engine import IntentEngine
from app.main import app as fastapi_app
from app.providers import AIProviderManager
from app.schemas import (
    AppSettings,
    BrowserPresence,
    DesktopSnapshot,
    ExecutionMode,
    GoalState,
    IntentType,
    RiskLevel,
    WindowInfo,
    WorldStateSnapshot,
)
from app.security import SafetyEngine
from app.task_memory import TaskMemoryStore
from app.vision import VisionEngine
from app.world_state import WorldStateManager


def _win(hwnd: int, title: str, proc: str, app_type: str = "desktop_app", fg: bool = False, responsive: bool = True) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=1000 + hwnd,
        process_name=proc,
        app_type=app_type,
        x=0,
        y=0,
        width=1280,
        height=720,
        visible=True,
        minimized=False,
        is_foreground=fg,
        responsive=responsive,
    )


# Test A — Chrome already open: reuse Chrome, never treat window existence as loaded page
def test_a_chrome_already_open_reused_for_youtube_search():
    providers = MagicMock(spec=AIProviderManager)
    providers.chat = AsyncMock()
    ie = IntentEngine(providers)

    intent = asyncio.run(ie.analyze_intent("Tìm video hướng dẫn Java trên YouTube", use_llm_fallback=True))
    assert intent.intent_type in (IntentType.FIND_CONTENT, IntentType.SEARCH_WEB)
    assert intent.target_application == "chrome"
    assert "java" in intent.target_content.lower()
    assert "platform:youtube" in intent.constraints
    assert intent.requires_clarification is False
    # Confident deterministic classification must NOT invoke the LLM
    providers.chat.assert_not_awaited()

    # Chrome open on New Tab (unverified/different URL) -> reuse Chrome, still needs navigation
    ws_open = WorldStateSnapshot(
        snapshot_id="ws-1",
        timestamp=time.time(),
        browser=BrowserPresence(
            running=True,
            browser_name="chrome",
            window_count=1,
            active_window_hwnd=501,
            active_window_title="New Tab - Google Chrome",
            active_url="",
            url_verified=False,
        ),
    )
    reuse = WorldStateManager.evaluate_app_reuse(intent, ws_open)
    assert reuse.decision == "reuse_navigate_or_interact"
    assert reuse.reuse_existing is True
    assert reuse.existing_hwnd == 501
    assert reuse.needs_navigation is True
    assert reuse.already_on_target is False

    # Chrome already open on verified YouTube page matching content -> no duplicate navigation
    ws_on_yt = WorldStateSnapshot(
        snapshot_id="ws-2",
        timestamp=time.time(),
        browser=BrowserPresence(
            running=True,
            browser_name="chrome",
            window_count=1,
            active_window_hwnd=501,
            active_window_title="video hướng dẫn Java - YouTube - Google Chrome",
            active_url="https://www.youtube.com/results?search_query=video+huong+dan+java",
            url_verified=True,
        ),
    )
    reuse_on = WorldStateManager.evaluate_app_reuse(intent, ws_on_yt)
    assert reuse_on.decision == "reuse_already_on_target"
    assert reuse_on.already_on_target is True
    assert reuse_on.needs_navigation is False


# Test B — Chrome not open: NAVIGATE intent triggers launch_app
def test_b_chrome_not_open_navigate_intent_requests_launch():
    ie = IntentEngine()
    intent = ie.classify_deterministic("Open https://example.com/")
    assert intent.intent_type == IntentType.NAVIGATE
    assert intent.target_application == "chrome"
    assert intent.target_content == "https://example.com/"
    assert intent.requires_clarification is False

    ws_no_chrome = WorldStateSnapshot(
        snapshot_id="ws-empty",
        timestamp=time.time(),
        browser=BrowserPresence(running=False),
    )
    reuse = WorldStateManager.evaluate_app_reuse(intent, ws_no_chrome)
    assert reuse.decision == "launch_app"
    assert reuse.target_app == "chrome"
    assert reuse.reuse_existing is False
    assert reuse.needs_navigation is True


# Test C — Desktop changes: active window drift marks snapshot stale and forces refresh
def test_c_desktop_change_marks_snapshot_stale_and_refreshes():
    ctrl = DesktopController()
    vision = VisionEngine()
    intel = DesktopIntelligence(ctrl, vision)
    wsm = WorldStateManager(intel, vision)

    w_np = _win(10, "Untitled - Notepad", "Notepad.exe", "editor", fg=True)
    w_ch = _win(20, "Google Chrome", "chrome.exe", "browser", fg=True)

    snaps = [
        DesktopSnapshot(observation_id="d1", timestamp=time.time(), active_window=w_np, foreground_app="Notepad.exe", visible_windows=[w_np], perception_sources=["window_api"], confidence=0.9),
        DesktopSnapshot(observation_id="d2", timestamp=time.time(), active_window=w_ch, foreground_app="chrome.exe", visible_windows=[w_ch, w_np], perception_sources=["uia", "window_api"], confidence=0.95),
    ]
    idx = {"i": 0}
    fg_hwnd = {"hwnd": 10}

    intel.observe = lambda include_uia=True, force=False: snaps[min(idx["i"], len(snaps) - 1)]
    wsm._current_foreground_hwnd = lambda: fg_hwnd["hwnd"]

    ws1 = wsm.refresh_world_state(include_uia=False)
    assert ws1.active_window.hwnd == 10
    assert ws1.stale is False

    # Simulate user switching foreground window from Notepad (10) to Chrome (20)
    idx["i"] = 1
    fg_hwnd["hwnd"] = 20
    assert wsm.is_snapshot_fresh(ws1, check_live_hwnd=True) is False
    assert ws1.stale is True

    # get_current_world_state must automatically refresh instead of returning stale ws1
    ws2 = wsm.get_current_world_state(include_uia=False)
    assert ws2.snapshot_id != ws1.snapshot_id
    assert ws2.active_window.hwnd == 20
    assert ws2.browser.running is True
    assert any(c.change_type == "active_window_changed" for c in ws2.changes)


# Test D — Two independent tasks: strict Task Memory isolation & secret/base64 stripping
def test_d_task_memory_isolation_and_secret_stripping():
    store = TaskMemoryStore()
    ie = IntentEngine()

    store.create("task-1", "Open https://example.com/", intent=ie.classify_deterministic("Open https://example.com/"))
    store.record_verified_url("task-1", "https://www.example.com/")
    store.record_step(
        "task-1",
        0,
        "open_url",
        "completed",
        "Verified URL",
        details={"url": "https://www.example.com/", "password": "secret", "api_key": "k123", "image_base64": "AAAA"},
    )

    store.create("task-2", "Open https://other.org/", intent=ie.classify_deterministic("Open https://other.org/"))

    assert store.has_verified_url("task-1", "http://example.com") is True
    # Task 2 MUST NOT see Task 1's verified URL or steps
    assert store.has_verified_url("task-2", "https://example.com/") is False
    rec2 = store.get("task-2")
    assert rec2 is not None and rec2.completed_steps == [] and rec2.verified_urls == []

    # Sensitive keys and screenshot base64 must be stripped from Task 1 details
    rec1 = store.get("task-1")
    d1 = rec1.completed_steps[0]["details"]
    assert "password" not in d1 and "api_key" not in d1 and "image_base64" not in d1


# Test E — Ambiguous intent: requires_clarification, never fabricates actions
def test_e_ambiguous_intent_requests_clarification_without_fabricating(tmp_path):
    ie = IntentEngine()
    for vague in ("", "do it", "mở nó ra", "tìm cái đó", "click that"):
        parsed = ie.classify_deterministic(vague)
        assert parsed.intent_type == IntentType.UNKNOWN
        assert parsed.requires_clarification is True
        assert parsed.clarification_question

    # Also verify read vs destructive file operation distinction
    read_i = ie.classify_deterministic("Đọc nội dung trang hiện tại")
    assert read_i.intent_type == IntentType.READ_CONTENT and read_i.risk_level == RiskLevel.LOW
    del_i = ie.classify_deterministic("Delete file report.docx")
    assert del_i.intent_type == IntentType.FILE_OPERATION and del_i.risk_level == RiskLevel.HIGH

    # GoalEngine must pause with clarification_required instead of fabricating actions
    db = Database(tmp_path / "clarify.db")
    settings = AppSettings(execution_mode=ExecutionMode.TURBO)
    providers = AIProviderManager(settings)
    providers.chat = AsyncMock(side_effect=AssertionError("Planner must not run for ambiguous request!"))
    ctrl = DesktopController()
    vision = VisionEngine()
    intel = DesktopIntelligence(ctrl, vision)
    agent = AgentCore(db, providers, ActionRegistry(ctrl, vision), SafetyEngine(), EmergencyStop())
    engine = GoalEngine(db, agent, intel)

    g = engine.create_goal("mở nó ra", settings)
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.PAUSED.value
    assert res["stop_reason"] == "clarification_required"
    assert res["actions_executed"] == 0


# Test F — Phase 1 REST endpoints work with auth
def test_f_phase1_world_state_and_intent_api_endpoints():
    client = TestClient(fastapi_app)
    headers = {"X-Skydive-Token": API_TOKEN}

    r_ws = client.get("/api/world-state?include_uia=false", headers=headers)
    assert r_ws.status_code == 200
    body_ws = r_ws.json()
    assert "snapshot_id" in body_ws and "browser" in body_ws and "stale" in body_ws

    r_int = client.post(
        "/api/intent/analyze",
        headers=headers,
        json={"request": "Mở YouTube và tìm video Minecraft", "use_llm_fallback": False},
    )
    assert r_int.status_code == 200
    data = r_int.json()
    assert data["intent"]["intent_type"] in ("find_content", "search_web")
    assert data["intent"]["target_application"] == "chrome"
    assert "minecraft" in data["intent"]["target_content"].lower()
    assert data["reuse_decision"]["decision"] in ("launch_app", "reuse_navigate_or_interact", "reuse_already_on_target")
