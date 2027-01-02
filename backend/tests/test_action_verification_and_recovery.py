import time
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.action_registry import ActionRegistry
from app.action_verifier import ActionVerificationEngine, verify_process_window_match
from app.agent import AgentCore, EmergencyStop
from app.controller import DesktopController
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.interaction_contracts import (
    InteractionBackendType,
    InteractionRequest,
    InteractionResult,
    UnifiedObservation,
    UnifiedUIElement,
    VerificationStatus,
)
from app.interaction_router import AdaptiveInteractionRouter
from app.providers import AIProviderManager
from app.schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    ExecutionMode,
    FailureCategory,
    RiskLevel,
    VisualObservation,
    WindowInfo,
)
from app.security import SafetyEngine
from app.unified_perception import UnifiedPerceptionService
from app.vision import VisionEngine


def _make_obs(
    *,
    obs_id: str = "uobs-1",
    hwnd: int = 1001,
    pid: int = 4000,
    process_name: str = "notepad.exe",
    title: str = "Untitled - Notepad",
    page_url: str = "",
    elements: list[UnifiedUIElement] | None = None,
    visible_windows: list[WindowInfo] | None = None,
    stale: bool = False,
    sensitive_redacted: int = 0,
) -> UnifiedObservation:
    win = WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=pid,
        process_name=process_name,
        app_type="browser" if "chrome" in process_name.lower() else "desktop_app",
        width=1200,
        height=800,
        is_foreground=True,
        responsive=True,
    )
    return UnifiedObservation(
        observation_id=obs_id,
        app_id=process_name.lower().removesuffix(".exe"),
        window=win,
        page_url=page_url,
        url_verified=bool(page_url),
        elements=elements or [],
        visible_windows=visible_windows if visible_windows is not None else [win],
        timestamp=time.time() - (30.0 if stale else 0.0),
        max_age_sec=5.0,
        stale=stale,
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
        sensitive_elements_redacted=sensitive_redacted,
    )


def _make_harness():
    ctrl = MagicMock(spec=DesktopController)
    ctrl.click.return_value = {"ok": True, "x": 150, "y": 120}
    ctrl.type_text.return_value = {"ok": True, "length": 12}
    ctrl.hotkey.return_value = {"ok": True, "keys": ["ctrl", "s"]}
    ctrl.get_active_window.return_value = {"hwnd": 1001, "title": "Active"}

    vis = MagicMock(spec=VisionEngine)
    vis.last_size = (1920, 1080)

    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl

    perception = UnifiedPerceptionService(di, vis, max_age_sec=5.0)
    registry = ActionRegistry(ctrl, vis)
    safety = SafetyEngine()
    estop = EmergencyStop()
    router = AdaptiveInteractionRouter(
        perception=perception,
        registry=registry,
        safety=safety,
        emergency_stop=estop,
    )
    verifier = ActionVerificationEngine(perception)
    return router, verifier, perception, ctrl, safety, estop


def test_verified_success_failure_uncertain_stale_hwnd_and_unchanged_click():
    _, verifier, _, _, _, _ = _make_harness()
    btn = UnifiedUIElement(
        element_id="btn-1",
        observation_id="uobs-before",
        role="Button",
        name="Submit",
        bounds=(100, 100, 100, 40),
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )
    before = _make_obs(obs_id="uobs-before", hwnd=1001, elements=[btn])
    after_changed = _make_obs(
        obs_id="uobs-after",
        hwnd=1001,
        title="Submitted - Dialog",
        elements=[btn.model_copy(update={"observation_id": "uobs-after", "name": "Done"})],
    )
    after_same = _make_obs(
        obs_id="uobs-same",
        hwnd=1001,
        elements=[btn.model_copy(update={"observation_id": "uobs-same"})],
    )
    act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Submit"}, description="Click Submit")
    ok_dispatch = InteractionResult(ok=True, backend_used=InteractionBackendType.WINDOWS_UIA, status="completed")

    # 1. Verified success (state changed)
    v_ok = verifier.verify(act, ok_dispatch, before, after_changed, expected_hwnd=1001, check_live_hwnd=False)
    assert v_ok.status == VerificationStatus.VERIFIED_SUCCESS

    # 2. Successful click dispatch but unchanged state -> VERIFIED_FAILURE (never assume click ok == task ok)
    v_unchanged = verifier.verify(act, ok_dispatch, before, after_same, expected_hwnd=1001, check_live_hwnd=False)
    assert v_unchanged.status == VerificationStatus.VERIFIED_FAILURE
    assert v_unchanged.failure_category == FailureCategory.VERIFICATION_FAILED

    # 3. Uncertain when no post-observation is available
    v_uncertain = verifier.verify(act, ok_dispatch, before, None, expected_hwnd=1001, check_live_hwnd=False)
    assert v_uncertain.status == VerificationStatus.UNCERTAIN

    # 4. Stale post-observation rejected
    stale_after = _make_obs(obs_id="uobs-stale", hwnd=1001, stale=True)
    v_stale = verifier.verify(act, ok_dispatch, before, stale_after, expected_hwnd=1001, check_live_hwnd=False)
    assert v_stale.status == VerificationStatus.VERIFIED_FAILURE
    assert v_stale.failure_category == FailureCategory.STALE_ELEMENT

    # 5. HWND/window identity mismatch rejected
    wrong_hwnd = _make_obs(obs_id="uobs-wrong", hwnd=9999, title="Other App")
    v_hwnd = verifier.verify(act, ok_dispatch, before, wrong_hwnd, expected_hwnd=1001, check_live_hwnd=False)
    assert v_hwnd.status == VerificationStatus.VERIFIED_FAILURE
    assert v_hwnd.failure_category == FailureCategory.WINDOW_CHANGED

    # 6. Blocked dispatch -> BLOCKED
    blocked_dispatch = InteractionResult(ok=False, status="denied", error="Blocked by SafetyEngine")
    v_blk = verifier.verify(act, blocked_dispatch, before, after_changed, check_live_hwnd=False)
    assert v_blk.status == VerificationStatus.BLOCKED


def test_electron_process_name_single_instance_and_pid_mismatch(tmp_path):
    # 7. Electron / single-instance window whose title does NOT contain the app name
    ag_win = WindowInfo(
        hwnd=132250,
        title="General Greeting - apwosnds",
        pid=15012,
        process_name="Antigravity.exe",
        app_type="desktop_app",
        is_foreground=True,
        responsive=True,
    )
    unrelated_win = WindowInfo(
        hwnd=394360,
        title="Antigravity documentation - Google Chrome",
        pid=8800,
        process_name="chrome.exe",
        app_type="browser",
        responsive=True,
    )

    # Single-instance: launched PID 14440 forwarded focus to existing PID 15012 (same Antigravity.exe)
    matched, info, _ = verify_process_window_match(
        [unrelated_win, ag_win],
        expected_exe=r"C:\Users\hungn\AppData\Local\Programs\antigravity\Antigravity.exe",
        launched_pid=14440,
        title_hints=["antigravity"],
    )
    assert matched is True
    assert info["pid"] == 15012
    assert info["process_name"] == "Antigravity.exe"

    # 8. Unrelated process whose title mentions "Antigravity" must NOT false-positive
    matched_false, _, _ = verify_process_window_match(
        [unrelated_win],
        expected_exe=r"C:\Users\hungn\AppData\Local\Programs\antigravity\Antigravity.exe",
        launched_pid=14440,
        title_hints=["antigravity"],
    )
    assert matched_false is False

    # 9. PID/process mismatch explicitly rejected
    mismatch_win = WindowInfo(hwnd=555, title="Wrong", pid=14440, process_name="other.exe", responsive=True)
    matched_mm, info_mm, reason_mm = verify_process_window_match(
        [mismatch_win],
        expected_exe="Antigravity.exe",
        launched_pid=14440,
        title_hints=["antigravity"],
    )
    assert matched_mm is False
    assert info_mm.get("mismatch") is True
    assert "mismatch" in reason_mm.lower()

    # 10. AgentCore.verify_step() verifies Electron app by process_name without needing app name in title
    db = Database(tmp_path / "verify_electron.db")
    agent = AgentCore(db, AIProviderManager(AppSettings()), ActionRegistry(DesktopController(), VisionEngine()), SafetyEngine(), EmergencyStop())
    after_vis = VisualObservation(
        observation_id="vis-ag",
        captured_at=time.time(),
        visible_windows=[{"hwnd": 132250, "title": "General Greeting - apwosnds", "pid": 15012, "process_name": "Antigravity.exe"}],
    )
    step_ver = agent.verify_step(
        AgentAction(action_type=ActionType.OPEN_APP, params={"app": "antigravity"}, description="Open Antigravity"),
        before_obs=None,
        after_obs=after_vis,
        result={"ok": True, "app": "antigravity", "exe": r"C:\Apps\Antigravity.exe", "pid": 14440},
    )
    assert step_ver.verified is True
    assert step_ver.verification_method == "process_window_check"


@pytest.mark.asyncio
async def test_bounded_recovery_succeeds_after_recoverable_failure_and_respects_attempt_limit():
    router, verifier, perception, ctrl, _, _ = _make_harness()
    btn = UnifiedUIElement(
        element_id="btn-go",
        observation_id="uobs-0",
        role="Button",
        name="Continue",
        bounds=(100, 100, 100, 40),
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )
    before = _make_obs(obs_id="uobs-0", hwnd=1001, elements=[btn])
    # First post-check: unchanged -> triggers recovery; fresh obs for retry -> retry post-check: changed!
    unchanged = _make_obs(obs_id="uobs-1", hwnd=1001, elements=[btn.model_copy(update={"observation_id": "uobs-1"})])
    retry_base = _make_obs(obs_id="uobs-2", hwnd=1001, elements=[btn.model_copy(update={"observation_id": "uobs-2"})])
    changed = _make_obs(obs_id="uobs-3", hwnd=1001, title="Next Page", elements=[])

    perception.observe = AsyncMock(side_effect=[unchanged, retry_base, changed])
    act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Continue"}, description="Click Continue")
    req = InteractionRequest(action=act, observation=before, expected_hwnd=1001)

    res = await router.route_execute_and_verify(
        req, verifier=verifier, max_recovery_attempts=2, verify_timeout_sec=0.0, check_live_hwnd=False
    )
    assert res.ok is True
    assert res.recovery_attempts == 1
    assert res.verification is not None and res.verification.status == VerificationStatus.VERIFIED_SUCCESS
    assert ctrl.click.call_count == 2  # initial + 1 bounded recovery

    # Recovery attempt limit: always unchanged -> stops after max_recovery_attempts=2
    ctrl.click.reset_mock()
    perception.observe = AsyncMock(
        side_effect=[
            _make_obs(obs_id=f"uobs-loop-{i}", hwnd=1001, elements=[btn.model_copy(update={"observation_id": f"uobs-loop-{i}"})])
            for i in range(10)
        ]
    )
    res_lim = await router.route_execute_and_verify(
        req, verifier=verifier, max_recovery_attempts=2, verify_timeout_sec=0.0, check_live_hwnd=False
    )
    assert res_lim.ok is False
    assert res_lim.status == "failed"
    assert res_lim.recovery_attempts == 2
    assert ctrl.click.call_count == 3  # 1 initial + 2 bounded retries


@pytest.mark.asyncio
async def test_non_idempotent_action_not_blindly_replayed_on_uncertain_verification():
    router, verifier, perception, ctrl, _, _ = _make_harness()
    before = _make_obs(obs_id="uobs-t0", hwnd=1001, elements=[])
    after_uncertain = _make_obs(obs_id="uobs-t1", hwnd=1001, elements=[])
    recheck_uncertain = _make_obs(obs_id="uobs-t2", hwnd=1001, elements=[])
    perception.observe = AsyncMock(side_effect=[after_uncertain, recheck_uncertain])

    act = AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "Hello world"}, description="Type note")
    req = InteractionRequest(
        action=act,
        settings=AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False),
        observation=before,
        expected_hwnd=1001,
    )
    res = await router.route_execute_and_verify(
        req, verifier=verifier, max_recovery_attempts=3, verify_timeout_sec=0.0, check_live_hwnd=False
    )
    assert res.ok is False
    assert res.non_idempotent_guarded is True
    assert ctrl.type_text.call_count == 1  # NEVER replayed!


@pytest.mark.asyncio
async def test_emergency_stop_and_safety_rejection_during_recovery():
    router, verifier, perception, ctrl, safety, estop = _make_harness()
    btn = UnifiedUIElement(
        element_id="btn-1",
        observation_id="uobs-0",
        role="Button",
        name="Refresh",
        bounds=(10, 10, 80, 30),
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )
    before = _make_obs(obs_id="uobs-0", hwnd=1001, elements=[btn])
    unchanged = _make_obs(obs_id="uobs-1", hwnd=1001, elements=[btn.model_copy(update={"observation_id": "uobs-1"})])

    # 1. Emergency Stop triggered right after initial dispatch -> aborts recovery immediately
    async def _obs_and_stop(*args, **kwargs):
        estop.trigger()
        return unchanged

    perception.observe = AsyncMock(side_effect=_obs_and_stop)
    act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Refresh"}, description="Click Refresh")
    res_es = await router.route_execute_and_verify(
        InteractionRequest(action=act, observation=before, expected_hwnd=1001),
        verifier=verifier,
        max_recovery_attempts=2,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert res_es.ok is False
    assert res_es.status == "denied"
    assert "emergency stop" in res_es.error.lower()
    assert ctrl.click.call_count == 1  # No recovery click after EmergencyStop!

    # 2. SafetyEngine rejects recovery attempt -> aborts immediately without retry
    estop.reset()
    ctrl.click.reset_mock()
    perception.observe = AsyncMock(return_value=unchanged)
    orig_eval = safety.evaluate_policy
    calls = {"n": 0}

    def _deny_on_recovery(action, **kwargs):
        calls["n"] += 1
        if calls["n"] >= 2:
            return "deny", RiskLevel.BLOCKED, "Recovery denied by SafetyEngine"
        return orig_eval(action, **kwargs)

    safety.evaluate_policy = _deny_on_recovery
    res_sec = await router.route_execute_and_verify(
        InteractionRequest(action=act, observation=before, expected_hwnd=1001),
        verifier=verifier,
        max_recovery_attempts=2,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert res_sec.ok is False
    assert res_sec.status == "denied"
    assert "denied" in res_sec.error.lower()
    assert ctrl.click.call_count == 1


def test_sensitive_data_redacted_in_verification_output():
    _, verifier, _, _, _, _ = _make_harness()
    secret = "MyTopSecretPassword!99"
    pwd_el = UnifiedUIElement(
        element_id="pwd-1",
        observation_id="uobs-pwd",
        role="Edit",
        name="[REDACTED_SENSITIVE_FIELD]",
        bounds=(10, 10, 200, 30),
        is_sensitive=True,
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
        accessibility_info={"is_password": True, "value": ""},
    )
    before = _make_obs(obs_id="uobs-b", hwnd=1001, elements=[pwd_el.model_copy(update={"observation_id": "uobs-b"})], sensitive_redacted=1)
    after = _make_obs(obs_id="uobs-pwd", hwnd=1001, title="Signed In", elements=[pwd_el], sensitive_redacted=1)

    act = AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": secret}, description="Enter password")
    ok_dispatch = InteractionResult(ok=True, backend_used=InteractionBackendType.KEYBOARD_MOUSE, status="completed")

    ver = verifier.verify(act, ok_dispatch, before, after, expected_hwnd=1001, check_live_hwnd=False)
    assert ver.sensitive_redacted is True
    serialized = ver.model_dump_json()
    assert secret not in serialized
    assert "[REDACTED]" in ver.expected_state
