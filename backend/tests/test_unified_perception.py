import time
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.browser_observation import build_observation_from_cdp, is_sensitive_field
from app.controller import DesktopController
from app.desktop_intelligence import DesktopIntelligence
from app.interaction_contracts import (
    InteractionBackendType,
    is_sensitive_ui_element,
    unified_element_from_browser,
    unified_element_from_ui,
)
from app.schemas import (
    AppSettings,
    BrowserElement,
    BrowserObservation,
    DesktopSnapshot,
    UIElement,
    VisualObservation,
    WindowInfo,
)
from app.unified_perception import UnifiedPerceptionService
from app.vision import VisionEngine


def _chrome_window(hwnd: int = 1001, pid: int = 4400) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title="YouTube - Google Chrome",
        pid=pid,
        process_name="chrome.exe",
        app_type="browser",
        x=0,
        y=0,
        width=1920,
        height=1080,
        visible=True,
        is_foreground=True,
        responsive=True,
    )


def _notepad_window(hwnd: int = 2002, pid: int = 5500) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title="Untitled - Notepad",
        pid=pid,
        process_name="notepad.exe",
        app_type="editor",
        x=100,
        y=100,
        width=900,
        height=700,
        visible=True,
        is_foreground=True,
        responsive=True,
    )


@pytest.mark.asyncio
async def test_unified_observation_composes_browser_cdp_and_window_identity():
    win = _chrome_window()
    desk_snap = DesktopSnapshot(
        observation_id="desk-1",
        timestamp=time.time(),
        active_window=win,
        foreground_app="chrome.exe",
        visible_windows=[win],
        confidence=0.95,
    )
    b_obs = BrowserObservation(
        observation_id="bobs-1",
        browser="chrome",
        page_title="YouTube",
        page_url="https://www.youtube.com/",
        url_verified=True,
        observed_at=time.time(),
        is_fresh=True,
        source="cdp",
        confidence=0.96,
        elements=[
            BrowserElement(
                element_id="dom-1",
                backend_node_id=101,
                tag="input",
                role="searchbox",
                accessible_name="Search",
                placeholder="Search",
                bounds={"x": 200, "y": 40, "width": 500, "height": 36},
                source="cdp_dom",
                confidence=0.95,
            ),
            BrowserElement(
                element_id="dom-2",
                backend_node_id=102,
                tag="input",
                role="textbox",
                accessible_name="Account Password",
                input_type="password",
                bounds={"x": 200, "y": 90, "width": 300, "height": 32},
                source="cdp_dom",
                confidence=0.95,
            ),
        ],
    )

    ctrl = MagicMock(spec=DesktopController)
    ctrl.get_active_window.return_value = {"hwnd": win.hwnd, "title": win.title}
    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl
    di.observe.return_value = desk_snap

    bp = MagicMock()
    bp.adapter = MagicMock(is_connected=True)
    bp.observe = AsyncMock(return_value=b_obs)

    svc = UnifiedPerceptionService(di, MagicMock(spec=VisionEngine), bp)
    obs = await svc.observe(AppSettings(), force_refresh=True)

    assert obs.source_backend == InteractionBackendType.BROWSER_DOM
    assert obs.hwnd == 1001
    assert obs.pid == 4400
    assert obs.process_name == "chrome.exe"
    assert obs.page_url == "https://www.youtube.com/"
    assert obs.url_verified is True
    assert obs.browser_observation is b_obs
    assert obs.desktop_snapshot is desk_snap
    assert obs.sensitive_elements_redacted == 1
    assert len(obs.elements) == 2

    search_el, pwd_el = obs.elements[0], obs.elements[1]
    assert search_el.is_sensitive is False
    assert search_el.name == "Search"
    assert search_el.bounds == (200, 40, 500, 36)
    assert pwd_el.is_sensitive is True
    assert pwd_el.name == "[REDACTED_SENSITIVE_FIELD]"


@pytest.mark.asyncio
async def test_unified_observation_composes_windows_uia_and_redacts_sensitive_fields():
    win = _notepad_window()
    desk_snap = DesktopSnapshot(
        observation_id="desk-2",
        timestamp=time.time(),
        active_window=win,
        foreground_app="notepad.exe",
        visible_windows=[win],
        confidence=0.94,
    )
    vis_obs = VisualObservation(
        observation_id="vis-1",
        captured_at=time.time(),
        elements=[
            UIElement(
                id="uia-1",
                observation_id="vis-1",
                hwnd=win.hwnd,
                process_name="notepad.exe",
                name="File",
                control_type="MenuItem",
                source="uia",
                confidence=0.96,
                x=110,
                y=120,
                width=40,
                height=24,
            ),
            UIElement(
                id="uia-2",
                observation_id="vis-1",
                hwnd=win.hwnd,
                process_name="notepad.exe",
                name="Nhập mật khẩu",
                control_type="Edit",
                value="super-secret-123",
                source="uia",
                confidence=0.95,
                x=150,
                y=200,
                width=220,
                height=28,
            ),
        ],
    )

    ctrl = MagicMock(spec=DesktopController)
    ctrl.get_active_window.return_value = {"hwnd": win.hwnd, "title": win.title}
    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl
    di.observe.return_value = desk_snap

    vis = MagicMock(spec=VisionEngine)
    vis.observe_desktop.return_value = vis_obs

    svc = UnifiedPerceptionService(di, vis, browser_perception=None)
    obs = await svc.observe(AppSettings(), force_refresh=True)

    assert obs.source_backend == InteractionBackendType.WINDOWS_UIA
    assert obs.app_id == "notepad"
    assert obs.hwnd == 2002
    assert obs.pid == 5500
    assert obs.sensitive_elements_redacted == 1
    assert obs.elements[0].name == "File"
    assert obs.elements[0].is_sensitive is False
    assert obs.elements[1].is_sensitive is True
    assert obs.elements[1].name == "[REDACTED_SENSITIVE_FIELD]"
    assert obs.elements[1].accessibility_info["value"] == ""


@pytest.mark.asyncio
async def test_freshness_ttl_mark_stale_hwnd_validity_and_foreground_drift():
    win = _notepad_window(hwnd=3003, pid=6600)
    desk_snap = DesktopSnapshot(
        observation_id="desk-3",
        timestamp=time.time(),
        active_window=win,
        foreground_app="notepad.exe",
        visible_windows=[win],
    )
    ctrl = MagicMock(spec=DesktopController)
    ctrl.get_active_window.return_value = {"hwnd": 3003, "title": win.title}
    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl
    di.observe.return_value = desk_snap

    vis = MagicMock(spec=VisionEngine)
    vis.observe_desktop.return_value = VisualObservation(observation_id="vis-2", captured_at=time.time(), elements=[])

    svc = UnifiedPerceptionService(di, vis, max_age_sec=2.0)

    with patch("app.unified_perception.is_valid_window_handle", return_value=True):
        obs = await svc.observe(AppSettings(), force_refresh=True)
        assert svc.is_fresh(obs) is True

        # 1. Foreground HWND drift -> stale
        ctrl.get_active_window.return_value = {"hwnd": 9999, "title": "Other Window"}
        assert svc.is_fresh(obs) is False
        assert obs.stale is True

        # 2. Closed/invalid HWND -> stale
        ctrl.get_active_window.return_value = {"hwnd": 3003, "title": win.title}
        obs2 = await svc.observe(AppSettings(), force_refresh=True)
        with patch("app.unified_perception.is_valid_window_handle", return_value=False):
            assert svc.is_fresh(obs2) is False
            assert obs2.stale is True

        # 3. TTL expiration -> stale
        obs3 = await svc.observe(AppSettings(), force_refresh=True)
        obs3.timestamp = time.time() - 10.0
        assert svc.is_fresh(obs3) is False
        assert obs3.stale is True

        # 4. Explicit mark_stale() invalidates both UnifiedPerceptionService and DesktopIntelligence
        obs4 = await svc.observe(AppSettings(), force_refresh=True)
        svc.mark_stale()
        assert obs4.stale is True
        di.invalidate_cache.assert_called_once()


@pytest.mark.asyncio
async def test_validate_element_reference_rejects_stale_and_sensitive_elements():
    win = _notepad_window(hwnd=4004, pid=7700)
    desk_snap = DesktopSnapshot(observation_id="desk-4", timestamp=time.time(), active_window=win, visible_windows=[win])
    ctrl = MagicMock(spec=DesktopController)
    ctrl.get_active_window.return_value = {"hwnd": 4004, "title": win.title}
    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl
    di.observe.return_value = desk_snap

    vis = MagicMock(spec=VisionEngine)
    vis.observe_desktop.return_value = VisualObservation(
        observation_id="vis-4",
        captured_at=time.time(),
        elements=[
            UIElement(id="ok-btn", name="Save", control_type="Button", source="uia", hwnd=4004),
            UIElement(id="pwd-box", name="PIN Code", control_type="Edit", value="9999", source="uia", hwnd=4004),
        ],
    )

    svc = UnifiedPerceptionService(di, vis)
    with patch("app.unified_perception.is_valid_window_handle", return_value=True):
        obs = await svc.observe(AppSettings(), force_refresh=True)
        ok_el, pwd_el = obs.elements[0], obs.elements[1]

        # Valid element passes
        ok, err = svc.validate_element_reference(ok_el, obs)
        assert ok is True and err == ""

        # Sensitive element blocked
        ok_s, err_s = svc.validate_element_reference(pwd_el, obs)
        assert ok_s is False and "sensitive" in err_s.lower()

        # Mismatched observation_id rejected as stale
        stale_el = ok_el.model_copy(update={"observation_id": "uobs-old"})
        ok_m, err_m = svc.validate_element_reference(stale_el, obs)
        assert ok_m is False and "stale" in err_m.lower()

        # Stale observation rejected
        svc.mark_stale()
        ok_st, err_st = svc.validate_element_reference(ok_el, obs)
        assert ok_st is False and "stale" in err_st.lower()


@pytest.mark.asyncio
async def test_vision_fallback_only_runs_when_explicitly_allowed_and_uia_empty():
    win = WindowInfo(hwnd=5005, title="Canvas App", pid=8800, process_name="canvas.exe", app_type="desktop_app", is_foreground=True)
    desk_snap = DesktopSnapshot(observation_id="desk-5", timestamp=time.time(), active_window=win, visible_windows=[win])
    ctrl = MagicMock(spec=DesktopController)
    ctrl.get_active_window.return_value = {"hwnd": 5005, "title": win.title}
    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl
    di.observe.return_value = desk_snap

    empty_vis = VisualObservation(observation_id="vis-empty", captured_at=time.time(), elements=[])
    enriched_vis = VisualObservation(
        observation_id="vis-enriched",
        captured_at=time.time(),
        elements=[UIElement(id="v-1", name="Play", control_type="Button", source="vision_model", confidence=0.72, x=400, y=300, width=80, height=40)],
    )
    vis = MagicMock(spec=VisionEngine)
    vis.observe_desktop.return_value = empty_vis
    vis.capture_screenshot.return_value = {"image_base64": "AAAA", "width": 1920, "height": 1080}
    vis.analyze_with_vision_model = AsyncMock(return_value=enriched_vis)

    bp = MagicMock()
    bp.adapter = MagicMock(is_connected=False)
    bp.providers = MagicMock()

    svc = UnifiedPerceptionService(di, vis, bp)

    # Without allow_vision_fallback -> vision model is NOT called
    obs_no_vis = await svc.observe(AppSettings(), allow_vision_fallback=False, force_refresh=True)
    assert obs_no_vis.source_backend == InteractionBackendType.WINDOWS_UIA
    vis.analyze_with_vision_model.assert_not_awaited()

    # With allow_vision_fallback -> vision model runs and populates COMPUTER_VISION observation
    obs_vis = await svc.observe(AppSettings(), allow_vision_fallback=True, force_refresh=True)
    assert obs_vis.source_backend == InteractionBackendType.COMPUTER_VISION
    assert len(obs_vis.elements) == 1
    assert obs_vis.elements[0].name == "Play"
    vis.analyze_with_vision_model.assert_awaited_once()


def test_sensitive_field_helper_and_existing_browser_observation_regression():
    # New unified helper covers English, Vietnamese, and DOM password types
    assert is_sensitive_ui_element(name="Password", role="Edit") is True
    assert is_sensitive_ui_element(name="Mật khẩu", role="Edit") is True
    assert is_sensitive_ui_element(name="OTP verification", role="Edit") is True
    assert is_sensitive_ui_element(name="Search", role="searchbox") is False

    # Existing browser_observation behavior unchanged (regression check)
    assert is_sensitive_field({"type": "password"}, "Login") is True
    assert is_sensitive_field({"type": "text"}, "Search") is False
    cdp_obs = build_observation_from_cdp(
        {"url": "https://example.com/login", "title": "Login", "tab_id": "t1"},
        dom_root={
            "nodeName": "#document",
            "children": [
                {"localName": "input", "attributes": ["type", "password", "name", "pwd"], "backendNodeId": 1},
                {"localName": "button", "attributes": ["aria-label", "Sign In"], "backendNodeId": 2},
            ],
        },
    )
    assert cdp_obs.source == "cdp"
    assert all(el.input_type != "password" for el in cdp_obs.elements)

    # Converters preserve non-sensitive fields cleanly
    el = unified_element_from_ui(UIElement(id="e1", name="OK", control_type="Button", source="uia"), "uobs-1")
    assert el.source_backend == InteractionBackendType.WINDOWS_UIA and el.is_sensitive is False
    bel = unified_element_from_browser(BrowserElement(element_id="b1", role="link", accessible_name="Docs", source="cdp_dom"), "uobs-1")
    assert bel.source_backend == InteractionBackendType.BROWSER_DOM and bel.is_sensitive is False


def test_native_uia_is_password_true_false_unavailable_and_heuristic_fallback():
    vis = VisionEngine()

    class _FakeCtrl:
        def __init__(self, *, is_pwd=None, raise_on_attr=False, prop_val=None, value="secret-val"):
            self._is_pwd = is_pwd
            self._raise_on_attr = raise_on_attr
            self._prop_val = prop_val
            self._value = value

        @property
        def IsPassword(self):
            if self._raise_on_attr:
                raise RuntimeError("UIA property unavailable")
            return self._is_pwd

        def GetPropertyValue(self, prop_id: int):
            if prop_id == 30019:
                return self._prop_val
            return None

        def GetValuePattern(self):
            return MagicMock(Value=self._value)

    # 1. Native IsPassword=True -> detected even with benign label, text read blocked, redacted in UnifiedUIElement
    ctrl_true = _FakeCtrl(is_pwd=True, value="my-super-secret")
    assert vis._read_uia_is_password(ctrl_true) is True
    assert vis._read_control_text(ctrl_true) == ""

    el_native_true = unified_element_from_ui(
        UIElement(id="u1", name="InputBox", control_type="Edit", value="leaked-if-unredacted", source="uia", is_password=True),
        "uobs-pwd-1",
    )
    assert el_native_true.is_sensitive is True
    assert el_native_true.name == "[REDACTED_SENSITIVE_FIELD]"
    assert el_native_true.accessibility_info["value"] == ""
    assert el_native_true.accessibility_info["is_password"] is True

    # Also verify GetPropertyValue(30019) fallback when .IsPassword attribute raises
    ctrl_prop_true = _FakeCtrl(raise_on_attr=True, prop_val=True, value="another-secret")
    assert vis._read_uia_is_password(ctrl_prop_true) is True
    assert vis._read_control_text(ctrl_prop_true) == ""

    # 2. Native IsPassword=False on benign control -> allowed, value preserved
    ctrl_false = _FakeCtrl(is_pwd=False, value="alice")
    assert vis._read_uia_is_password(ctrl_false) is False
    assert vis._read_control_text(ctrl_false) == "alice"

    el_native_false = unified_element_from_ui(
        UIElement(id="u2", name="Username", control_type="Edit", value="alice", source="uia", is_password=False),
        "uobs-pwd-2",
    )
    assert el_native_false.is_sensitive is False
    assert el_native_false.name == "Username"
    assert el_native_false.accessibility_info["value"] == "alice"
    assert el_native_false.accessibility_info["is_password"] is False

    # 3. Unavailable IsPassword property -> safely returns None; benign field remains non-sensitive
    ctrl_unavail = _FakeCtrl(raise_on_attr=True, prop_val=None, value="hello")
    assert vis._read_uia_is_password(ctrl_unavail) is None
    assert vis._read_control_text(ctrl_unavail) == "hello"

    el_unavail_benign = unified_element_from_ui(
        UIElement(id="u3", name="Notes", control_type="Edit", value="hello", source="uia", is_password=None),
        "uobs-pwd-3",
    )
    assert el_unavail_benign.is_sensitive is False
    assert el_unavail_benign.accessibility_info["is_password"] is None

    # 4. Heuristic fallback catches sensitive fields even when native IsPassword is False or unavailable (None)
    for is_pwd_val in (False, None):
        el_heur = unified_element_from_ui(
            UIElement(id="u4", name="Mật khẩu", control_type="Edit", value="hidden-pass", source="uia", is_password=is_pwd_val),
            "uobs-pwd-4",
        )
        assert el_heur.is_sensitive is True
        assert el_heur.name == "[REDACTED_SENSITIVE_FIELD]"
        assert el_heur.accessibility_info["value"] == ""
