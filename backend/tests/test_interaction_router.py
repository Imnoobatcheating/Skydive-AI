import time
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.action_registry import ActionRegistry
from app.agent import EmergencyStop
from app.browser_adapter import BrowserAdapter
from app.controller import DesktopController
from app.desktop_intelligence import DesktopIntelligence
from app.interaction_contracts import (
    InteractionBackendType,
    InteractionRequest,
    UnifiedObservation,
    UnifiedUIElement,
)
from app.interaction_router import AdaptiveInteractionRouter
from app.schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    BrowserObservation,
    ExecutionMode,
    FailureCategory,
    RiskLevel,
    WindowInfo,
)
from app.security import SafetyEngine
from app.unified_perception import UnifiedPerceptionService
from app.vision import VisionEngine


def _make_harness(*, cdp_connected: bool = False):
    ctrl = MagicMock(spec=DesktopController)
    ctrl.click.return_value = {"ok": True, "x": 150, "y": 120}
    ctrl.type_text.return_value = {"ok": True, "length": 5}
    ctrl.hotkey.return_value = {"ok": True, "keys": ["ctrl", "s"]}
    ctrl.get_active_window.return_value = {"hwnd": 1001, "title": "Active Window"}

    vis = MagicMock(spec=VisionEngine)
    vis.last_size = (1920, 1080)

    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl

    perception = UnifiedPerceptionService(di, vis, max_age_sec=5.0)
    registry = ActionRegistry(ctrl, vis)
    safety = SafetyEngine()
    estop = EmergencyStop()

    browser = MagicMock(spec=BrowserAdapter)
    browser.is_connected = cdp_connected
    browser.validate_element_reference.return_value = (True, "")
    browser.click_node = AsyncMock(return_value={"ok": True, "center": [300, 200]})
    browser.focus_and_type = AsyncMock(return_value={"ok": True, "length": 5, "submitted": False})
    browser.navigate_tab = AsyncMock(return_value={"ok": True, "url": "https://example.com"})
    browser.scroll_page = AsyncMock(return_value={"ok": True})

    router = AdaptiveInteractionRouter(
        perception=perception,
        registry=registry,
        safety=safety,
        emergency_stop=estop,
        browser_adapter=browser,
    )
    registry.interaction_router = router
    return router, perception, registry, ctrl, browser, estop


def _fresh_obs(
    *,
    hwnd: int = 1001,
    app_type: str = "desktop_app",
    process_name: str = "notepad.exe",
    elements: list[UnifiedUIElement] | None = None,
    with_browser_obs: bool = False,
    stale: bool = False,
) -> UnifiedObservation:
    win = WindowInfo(
        hwnd=hwnd,
        title="Test Window",
        pid=4242,
        process_name=process_name,
        app_type=app_type,
        width=1200,
        height=800,
        is_foreground=True,
    )
    b_obs = BrowserObservation(observation_id="bobs-1", source="cdp", page_url="https://example.com") if with_browser_obs else None
    return UnifiedObservation(
        observation_id="uobs-1",
        app_id="chrome" if app_type == "browser" else "notepad",
        window=win,
        elements=elements or [],
        timestamp=time.time() - (20.0 if stale else 0.0),
        max_age_sec=5.0,
        stale=stale,
        confidence=0.95,
        source_backend=InteractionBackendType.BROWSER_DOM if with_browser_obs else InteractionBackendType.WINDOWS_UIA,
        browser_observation=b_obs,
    )


@pytest.mark.asyncio
async def test_browser_dom_selected_when_cdp_connected():
    router, _, _, ctrl, browser, _ = _make_harness(cdp_connected=True)
    obs = _fresh_obs(
        app_type="browser",
        process_name="chrome.exe",
        with_browser_obs=True,
        elements=[
            UnifiedUIElement(
                element_id="dom-btn-1",
                observation_id="uobs-1",
                role="button",
                name="Search",
                bounds=(250, 180, 100, 40),
                confidence=0.95,
                source_backend=InteractionBackendType.BROWSER_DOM,
                backend_ref={"backend_node_id": 77},
            ),
            UnifiedUIElement(
                element_id="uia-btn-1",
                observation_id="uobs-1",
                role="Button",
                name="Search",
                bounds=(250, 180, 100, 40),
                confidence=0.92,
                source_backend=InteractionBackendType.WINDOWS_UIA,
            ),
        ],
    )
    req = InteractionRequest(
        action=AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Search"}, description="Click Search"),
        settings=AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False),
        observation=obs,
    )
    res = await router.route_and_execute(req, check_live_hwnd=False)
    assert res.ok is True
    assert res.backend_used == InteractionBackendType.BROWSER_DOM
    assert res.fallback_chain == [InteractionBackendType.BROWSER_DOM]
    browser.click_node.assert_awaited_once_with(77)
    ctrl.click.assert_not_called()


@pytest.mark.asyncio
async def test_uia_selected_for_accessible_desktop_app_and_when_cdp_unavailable():
    # CDP disconnected -> falls back to UIA automatically
    router, _, _, ctrl, browser, _ = _make_harness(cdp_connected=False)
    obs = _fresh_obs(
        app_type="browser",
        process_name="chrome.exe",
        with_browser_obs=False,
        elements=[
            UnifiedUIElement(
                element_id="uia-1",
                observation_id="uobs-1",
                role="Button",
                name="Refresh",
                bounds=(100, 100, 100, 40),
                confidence=0.94,
                source_backend=InteractionBackendType.WINDOWS_UIA,
            )
        ],
    )
    req = InteractionRequest(
        action=AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Refresh"}, description="Click Refresh"),
        observation=obs,
    )
    res = await router.route_and_execute(req, check_live_hwnd=False)
    assert res.ok is True
    assert res.backend_used == InteractionBackendType.WINDOWS_UIA
    ctrl.click.assert_called_once_with(150, 120, "left", 1)
    browser.click_node.assert_not_awaited()


@pytest.mark.asyncio
async def test_vision_fallback_gated_by_allow_vision_fallback():
    router, _, _, ctrl, _, _ = _make_harness(cdp_connected=False)
    obs = _fresh_obs(
        elements=[
            UnifiedUIElement(
                element_id="vis-1",
                observation_id="uobs-1",
                role="Button",
                name="Play",
                bounds=(400, 300, 80, 40),
                confidence=0.75,
                source_backend=InteractionBackendType.COMPUTER_VISION,
            )
        ]
    )
    act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Play"}, description="Click Play")

    # Disabled by default -> fails cleanly without clicking
    res_off = await router.route_and_execute(InteractionRequest(action=act, observation=obs, allow_vision_fallback=False), check_live_hwnd=False)
    assert res_off.ok is False
    assert res_off.status == "failed"
    ctrl.click.assert_not_called()

    # Explicitly enabled -> routes to COMPUTER_VISION
    res_on = await router.route_and_execute(InteractionRequest(action=act, observation=obs, allow_vision_fallback=True), check_live_hwnd=False)
    assert res_on.ok is True
    assert res_on.backend_used == InteractionBackendType.COMPUTER_VISION
    ctrl.click.assert_called_once_with(440, 320, "left", 1)


@pytest.mark.asyncio
async def test_keyboard_mouse_selection_and_untrusted_raw_coords_blocked():
    router, _, _, ctrl, _, _ = _make_harness()
    obs = _fresh_obs()

    # Valid keyboard shortcut in TURBO mode (or require_confirmation=False)
    hotkey_req = InteractionRequest(
        action=AgentAction(action_type=ActionType.HOTKEY, params={"keys": ["ctrl", "s"]}, description="Save file"),
        settings=AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False),
        observation=obs,
    )
    res_hk = await router.route_and_execute(hotkey_req, check_live_hwnd=False)
    assert res_hk.ok is True
    assert res_hk.backend_used == InteractionBackendType.KEYBOARD_MOUSE
    ctrl.hotkey.assert_called_once_with(["ctrl", "s"])

    # Raw coordinate click WITHOUT documented uia_unavailable_reason is rejected
    raw_click_req = InteractionRequest(
        action=AgentAction(action_type=ActionType.CLICK, params={"x": 500, "y": 500}, description="Click raw"),
        observation=obs,
    )
    res_raw = await router.route_and_execute(raw_click_req, check_live_hwnd=False)
    assert res_raw.ok is False
    ctrl.click.assert_not_called()


@pytest.mark.asyncio
async def test_stale_observation_and_hwnd_mismatch_rejected():
    router, _, _, ctrl, _, _ = _make_harness()
    el = UnifiedUIElement(
        element_id="uia-1",
        observation_id="uobs-1",
        role="Button",
        name="OK",
        bounds=(10, 10, 50, 20),
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )
    act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "OK"}, description="Click OK")

    # Stale observation rejected
    stale_obs = _fresh_obs(elements=[el], stale=True)
    res_stale = await router.route_and_execute(InteractionRequest(action=act, observation=stale_obs), check_live_hwnd=False)
    assert res_stale.ok is False
    assert res_stale.failure_category == FailureCategory.STALE_ELEMENT
    ctrl.click.assert_not_called()

    # HWND mismatch rejected
    fresh_obs = _fresh_obs(hwnd=1001, elements=[el], stale=False)
    res_hwnd = await router.route_and_execute(
        InteractionRequest(action=act, observation=fresh_obs, expected_hwnd=9999),
        check_live_hwnd=False,
    )
    assert res_hwnd.ok is False
    assert res_hwnd.failure_category == FailureCategory.WINDOW_CHANGED
    ctrl.click.assert_not_called()


@pytest.mark.asyncio
async def test_sensitive_element_rejected():
    router, _, _, ctrl, _, _ = _make_harness()
    obs = _fresh_obs(
        elements=[
            UnifiedUIElement(
                element_id="pwd-1",
                observation_id="uobs-1",
                role="Edit",
                name="[REDACTED_SENSITIVE_FIELD]",
                bounds=(100, 100, 200, 30),
                is_sensitive=True,
                confidence=0.95,
                source_backend=InteractionBackendType.WINDOWS_UIA,
                accessibility_info={"is_password": True},
            )
        ]
    )
    # Typing while sensitive field is visible is blocked
    type_req = InteractionRequest(
        action=AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "hello"}, description="Type text"),
        settings=AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        observation=obs,
    )
    res = await router.route_and_execute(type_req, check_live_hwnd=False)
    assert res.ok is False
    assert res.status == "denied"
    ctrl.type_text.assert_not_called()


@pytest.mark.asyncio
async def test_bounded_fallback_switches_from_failed_cdp_to_uia_and_stops_on_limit():
    router, _, _, ctrl, browser, _ = _make_harness(cdp_connected=True)
    browser.click_node = AsyncMock(side_effect=RuntimeError("CDP node detached"))

    obs = _fresh_obs(
        app_type="browser",
        process_name="chrome.exe",
        with_browser_obs=True,
        elements=[
            UnifiedUIElement(
                element_id="dom-1",
                observation_id="uobs-1",
                role="button",
                name="Next",
                bounds=(200, 200, 80, 30),
                confidence=0.95,
                source_backend=InteractionBackendType.BROWSER_DOM,
                backend_ref={"backend_node_id": 55},
            ),
            UnifiedUIElement(
                element_id="uia-1",
                observation_id="uobs-1",
                role="Button",
                name="Next",
                bounds=(200, 200, 80, 30),
                confidence=0.90,
                source_backend=InteractionBackendType.WINDOWS_UIA,
            ),
        ],
    )
    act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Next"}, description="Click Next")

    # With max_fallbacks=1 -> tries BROWSER_DOM, fails, falls back cleanly to WINDOWS_UIA
    res = await router.route_and_execute(InteractionRequest(action=act, observation=obs, max_fallbacks=1), check_live_hwnd=False)
    assert res.ok is True
    assert res.backend_used == InteractionBackendType.WINDOWS_UIA
    assert res.fallback_chain == [InteractionBackendType.BROWSER_DOM, InteractionBackendType.WINDOWS_UIA]
    assert browser.click_node.await_count == 1
    assert ctrl.click.call_count == 1

    # With max_fallbacks=0 -> bounded, does NOT fall back
    ctrl.click.reset_mock()
    res_no_fb = await router.route_and_execute(InteractionRequest(action=act, observation=obs, max_fallbacks=0), check_live_hwnd=False)
    assert res_no_fb.ok is False
    assert res_no_fb.fallback_chain == [InteractionBackendType.BROWSER_DOM]
    ctrl.click.assert_not_called()


@pytest.mark.asyncio
async def test_all_backends_unavailable_returns_structured_failure():
    router, _, _, ctrl, _, _ = _make_harness(cdp_connected=False)
    obs = _fresh_obs(elements=[])
    act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "MissingButton"}, description="Click missing")
    res = await router.route_and_execute(InteractionRequest(action=act, observation=obs), check_live_hwnd=False)
    assert res.ok is False
    assert res.status == "failed"
    assert res.failure_category == FailureCategory.ELEMENT_NOT_FOUND
    assert "no safe interaction backend" in res.error.lower()
    ctrl.click.assert_not_called()


@pytest.mark.asyncio
async def test_safety_engine_emergency_stop_and_approval_gates_never_bypassed():
    router, _, registry, ctrl, _, estop = _make_harness()
    obs = _fresh_obs(
        elements=[
            UnifiedUIElement(
                element_id="uia-del",
                observation_id="uobs-1",
                role="Button",
                name="Delete Account",
                bounds=(50, 50, 120, 30),
                confidence=0.95,
                source_backend=InteractionBackendType.WINDOWS_UIA,
            )
        ]
    )

    # 1. SafetyEngine BLOCKED hotkey denied immediately
    blocked_req = InteractionRequest(
        action=AgentAction(action_type=ActionType.HOTKEY, params={"keys": ["ctrl", "alt", "del"]}, description="System hotkey"),
        settings=AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        observation=obs,
    )
    res_blk = await router.route_and_execute(blocked_req, check_live_hwnd=False)
    assert res_blk.ok is False and res_blk.status == "denied" and res_blk.risk_level == RiskLevel.BLOCKED
    ctrl.hotkey.assert_not_called()

    # 2. High-risk Delete click requires approval EVEN in TURBO mode
    del_req = InteractionRequest(
        action=AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Delete Account"}, description="Delete Account"),
        settings=AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        observation=obs,
    )
    res_del = await router.route_and_execute(del_req, check_live_hwnd=False)
    assert res_del.ok is False and res_del.status == "awaiting_approval" and res_del.requires_approval is True
    ctrl.click.assert_not_called()

    # 3. Medium-risk TYPE_TEXT requires approval when require_confirmation=True in NORMAL mode
    type_req = InteractionRequest(
        action=AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "hello"}, description="Type note"),
        settings=AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=True),
        observation=_fresh_obs(),
    )
    res_type = await router.route_and_execute(type_req, check_live_hwnd=False)
    assert res_type.ok is False and res_type.status == "awaiting_approval" and res_type.requires_approval is True
    ctrl.type_text.assert_not_called()

    # 4. Emergency Stop denies immediately
    estop.trigger()
    res_es = await router.route_and_execute(
        InteractionRequest(
            action=AgentAction(action_type=ActionType.PRESS_KEY, params={"key": "enter"}, description="Press Enter"),
            settings=AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
            observation=_fresh_obs(),
        ),
        check_live_hwnd=False,
    )
    assert res_es.ok is False and res_es.status == "denied" and "emergency stop" in res_es.error.lower()

    # 5. ActionRegistry.execute_routed integration delegates cleanly
    estop.reset()
    routed = await registry.execute_routed(
        AgentAction(action_type=ActionType.HOTKEY, params={"keys": ["ctrl", "s"]}, description="Save"),
        settings=AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False),
        observation=_fresh_obs(),
        check_live_hwnd=False,
    )
    assert routed["ok"] is True
    assert routed["backend_used"] == "keyboard_mouse"
