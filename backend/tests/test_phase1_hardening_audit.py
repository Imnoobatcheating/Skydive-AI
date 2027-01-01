from __future__ import annotations
import asyncio
import concurrent.futures
import json
import time
from unittest.mock import AsyncMock, MagicMock

from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.goal_engine import GoalEngine
from app.intent_engine import IntentEngine
from app.providers import AIProviderManager
from app.schemas import (
    ActionType,
    AppReuseDecision,
    AppSettings,
    DesktopSnapshot,
    ExecutionMode,
    GoalState,
    IntentType,
    ParsedIntent,
    UIElement,
    VisualObservation,
    WindowInfo,
)
from app.security import SafetyEngine
from app.task_memory import TaskMemoryStore
from app.vision import VisionEngine
from app.world_state import WorldStateManager


def _win(hwnd: int, title: str, proc: str = "chrome.exe", app_type: str = "browser", fg: bool = False, minimized: bool = False) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=2000 + hwnd,
        process_name=proc,
        app_type=app_type,
        x=0,
        y=0,
        width=1280,
        height=720,
        visible=True,
        minimized=minimized,
        is_foreground=fg,
        responsive=True,
    )


# --- Audit 1: Task Memory Isolation ---
def test_audit1_concurrent_task_memory_isolation_and_cleanup():
    store = TaskMemoryStore()

    def _worker(i: int):
        tid = f"task-{i}"
        shared_intent = ParsedIntent(intent_type=IntentType.NAVIGATE, primary_goal=f"Open site {i}", constraints=[f"c:{i}"])
        store.create(tid, f"Goal {i}", intent=shared_intent)
        # Mutate caller object after create() -> must NOT affect stored record
        shared_intent.constraints.append("MUTATED_EXTERNALLY")
        store.record_verified_url(tid, f"https://site-{i}.example.com/")
        store.record_step(tid, 0, "open_url", "completed", f"Opened {i}", details={"url": f"https://site-{i}.example.com/"})
        rec = store.get(tid)
        assert rec is not None
        assert rec.intent.constraints == [f"c:{i}"]
        assert store.has_verified_url(tid, f"https://site-{i}.example.com/") is True
        # Cross-task isolation check
        assert store.has_verified_url(tid, f"https://site-{(i + 1) % 12}.example.com/") is False
        return tid

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        tids = list(pool.map(_worker, range(12)))

    # Cleanup removes only target task
    store.clear(tids[0])
    assert store.get(tids[0]) is None
    assert store.get(tids[1]) is not None


def test_audit1_recursive_secret_and_base64_filtering():
    store = TaskMemoryStore()
    store.create("t-sec", "Secret filtering test")
    store.record_step(
        "t-sec",
        0,
        "open_url",
        "completed",
        "Navigated",
        details={
            "url": "https://example.com/",
            "access_token": "tok_abc",
            "nested": {
                "client_secret": "shh",
                "authorization": "Bearer xyz",
                "safe_field": "kept",
                "items": [
                    {"cookie": "sid=1", "screenshot_base64": "AAAA", "label": "ok"},
                    {"user_password": "pw", "api_key": "k1", "count": 2},
                ],
            },
        },
    )
    rec = store.get("t-sec")
    d = rec.completed_steps[0]["details"]
    assert d["url"] == "https://example.com/"
    assert "access_token" not in d
    assert d["nested"]["safe_field"] == "kept"
    assert "client_secret" not in d["nested"] and "authorization" not in d["nested"]
    assert d["nested"]["items"] == [{"label": "ok"}, {"count": 2}]


# --- Audit 2: Chrome App Reuse (all 6 scenarios + stale URL rejection) ---
def test_audit2_chrome_reuse_all_window_tab_background_and_stale_scenarios():
    ctrl = DesktopController()
    vision = VisionEngine()
    intel = DesktopIntelligence(ctrl, vision)
    wsm = WorldStateManager(intel, vision)
    nav_intent = IntentEngine().classify_deterministic("Open https://example.com/")

    # 1. Single Chrome window, unreadable URL -> reuse, NOT already_on_target
    w1 = _win(101, "New Tab - Google Chrome", fg=True)
    intel.observe = lambda include_uia=True, force=False: DesktopSnapshot(
        observation_id="d1", timestamp=time.time(), active_window=w1, foreground_app="chrome.exe", visible_windows=[w1]
    )
    ws1 = wsm.refresh_world_state(include_uia=False)
    r1 = WorldStateManager.evaluate_app_reuse(nav_intent, ws1)
    assert ws1.browser.window_count == 1 and ws1.browser.url_verified is False
    assert r1.decision == "reuse_navigate_or_interact" and r1.reuse_existing is True and r1.already_on_target is False

    # 2. Multiple Chrome windows (first minimized, second visible) -> picks visible window, window_count=2
    w_min = _win(102, "Old - Google Chrome", fg=False, minimized=True)
    w_vis = _win(103, "Work - Google Chrome", fg=False, minimized=False)
    w_np = _win(104, "Notepad", proc="Notepad.exe", app_type="editor", fg=True)
    intel.observe = lambda include_uia=True, force=False: DesktopSnapshot(
        observation_id="d2", timestamp=time.time(), active_window=w_np, foreground_app="Notepad.exe", visible_windows=[w_np, w_min, w_vis]
    )
    # Even if vision has an old URL cached, background Chrome MUST NOT have url_verified=True!
    vision._last_browser_url = "https://example.com/"
    vision.last_observation = VisualObservation(
        observation_id="old", captured_at=time.time(), active_window={"hwnd": 103}, browser_url="https://example.com/"
    )
    ws_bg = wsm.refresh_world_state(include_uia=False)
    assert ws_bg.browser.running is True and ws_bg.browser.window_count == 2
    assert ws_bg.browser.active_window_hwnd == 103
    assert ws_bg.browser.url_verified is False  # Chrome is in background!
    r_bg = WorldStateManager.evaluate_app_reuse(nav_intent, ws_bg)
    assert r_bg.decision == "reuse_navigate_or_interact" and r_bg.already_on_target is False

    # 3. Stale UIA observation (> max_age_sec) on foreground Chrome -> NEVER treated as verified URL
    w_fg = _win(105, "Example Domain - Google Chrome", fg=True)
    intel.observe = lambda include_uia=True, force=False: DesktopSnapshot(
        observation_id="d3", timestamp=time.time(), active_window=w_fg, foreground_app="chrome.exe", visible_windows=[w_fg]
    )
    vision.last_observation = VisualObservation(
        observation_id="stale", captured_at=time.time() - 30.0, active_window={"hwnd": 105}, browser_url="https://example.com/"
    )
    ws_stale = wsm.refresh_world_state(include_uia=False)
    assert ws_stale.browser.url_verified is False

    # 4. Fresh foreground Chrome with multiple tabs & verified target URL -> reuse_already_on_target
    vision.last_observation = VisualObservation(
        observation_id="fresh",
        captured_at=time.time(),
        active_window={"hwnd": 105},
        browser_url="example.com",
        elements=[
            UIElement(id="t1", name="Gmail", control_type="TabItem", source="uia"),
            UIElement(id="t2", name="Example Domain", control_type="TabItem", source="uia"),
        ],
    )
    ws_ok = wsm.refresh_world_state(include_uia=False)
    assert ws_ok.browser.url_verified is True
    assert ws_ok.browser.visible_tab_titles == ["Gmail", "Example Domain"]
    r_ok = WorldStateManager.evaluate_app_reuse(nav_intent, ws_ok)
    assert r_ok.decision == "reuse_already_on_target" and r_ok.needs_navigation is False and r_ok.already_on_target is True


# --- Audit 3: Intent Engine LLM Fallback (all 7 modes) ---
def test_audit3_intent_llm_fallback_all_modes():
    ambiguous_mid = "check my quarterly status"  # deterministic confidence = 0.4 -> triggers LLM fallback

    # 1. Valid structured response
    pm = MagicMock(spec=AIProviderManager)
    pm.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "intent_type": "read_content",
                    "primary_goal": "Review quarterly status",
                    "target_application": "chrome",
                    "target_content": "quarterly status",
                    "requested_operation": "read_status",
                    "constraints": [],
                    "risk_level": "low",
                    "confidence": 0.85,
                    "requires_clarification": False,
                    "reasoning_summary": "User wants to review status.",
                }
            )
        }
    )
    res_ok = asyncio.run(IntentEngine(pm).analyze_intent(ambiguous_mid, use_llm_fallback=True))
    assert res_ok.used_llm is True and res_ok.intent_type == IntentType.READ_CONTENT and res_ok.requires_clarification is False

    # 2. Malformed JSON, 3. Empty response, 4. Unknown intent, 5. Invalid confidence (NaN / >1 / str)
    bad_payloads = [
        "{not valid json",
        "",
        json.dumps({"intent_type": "unknown", "confidence": 0.9, "requires_clarification": False}),
        json.dumps({"intent_type": "navigate", "confidence": "nan", "requires_clarification": False}),
        json.dumps({"intent_type": "navigate", "confidence": 95.0, "requires_clarification": False}),
        json.dumps({"intent_type": "navigate", "confidence": -0.3, "requires_clarification": False}),
        json.dumps({"intent_type": "navigate", "confidence": "high", "requires_clarification": False}),
    ]
    for payload in bad_payloads:
        pm.chat = AsyncMock(return_value={"content": payload})
        out = asyncio.run(IntentEngine(pm).analyze_intent(ambiguous_mid, use_llm_fallback=True))
        assert out.requires_clarification is True, f"Expected clarification for payload={payload!r}"

    # 6. Timeout & 7. Model unavailable -> degrade safely, never raise or execute actions
    for exc in (TimeoutError("Ollama timed out"), LookupError("model not installed"), ConnectionError("offline")):
        pm.chat = AsyncMock(side_effect=exc)
        out = asyncio.run(IntentEngine(pm).analyze_intent(ambiguous_mid, use_llm_fallback=True))
        assert out.intent_type == IntentType.UNKNOWN and out.requires_clarification is True


# --- Audit 4: Integration (GoalEngine receives intent, Emergency Stop authoritative) ---
def test_audit4_goal_engine_intent_and_emergency_stop_integration(tmp_path):
    db = Database(tmp_path / "audit4.db")
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL)
    pm = AIProviderManager(settings)
    ctrl = DesktopController()
    vis = VisionEngine()
    intel = DesktopIntelligence(ctrl, vis)
    estop = EmergencyStop()
    agent = AgentCore(db, pm, ActionRegistry(ctrl, vis), SafetyEngine(), estop)
    engine = GoalEngine(db, agent, intel)

    # Intent context stored in isolated TaskMemory on goal creation
    g = engine.create_goal("Open https://example.com/", settings)
    mem = engine.task_memory.get(g["id"])
    assert mem is not None and mem.intent is not None
    assert mem.intent.intent_type == IntentType.NAVIGATE

    # Emergency Stop overrides everything immediately
    estop.trigger()
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.CANCELLED.value and res["stop_reason"] == "emergency_stop"
