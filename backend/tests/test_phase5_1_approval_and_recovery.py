import time
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.action_registry import ActionRegistry
from app.action_verifier import ActionVerificationEngine
from app.agent import EmergencyStop
from app.autonomy_policy import AutonomyPolicy
from app.controller import DesktopController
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
from app.schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    ExecutionMode,
    FailureCategory,
    RiskLevel,
    WindowInfo,
)
from app.security import SafetyEngine
from app.unified_perception import UnifiedPerceptionService
from app.vision import VisionEngine


def _obs(
    *,
    obs_id: str = "uobs-1",
    hwnd: int = 1001,
    title: str = "Test Window",
    page_url: str = "",
    elements: list[UnifiedUIElement] | None = None,
    stale: bool = False,
) -> UnifiedObservation:
    win = WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=4200,
        process_name="notepad.exe",
        app_type="desktop_app",
        is_foreground=True,
        responsive=True,
    )
    return UnifiedObservation(
        observation_id=obs_id,
        app_id="notepad",
        window=win,
        page_url=page_url,
        url_verified=bool(page_url),
        elements=elements or [],
        visible_windows=[win],
        timestamp=time.time() - (20.0 if stale else 0.0),
        max_age_sec=5.0,
        stale=stale,
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )


def _harness():
    ctrl = MagicMock(spec=DesktopController)
    ctrl.click.return_value = {"ok": True, "x": 140, "y": 120}
    ctrl.type_text.return_value = {"ok": True, "length": 8}
    ctrl.get_active_window.return_value = {"hwnd": 1001, "title": "Test Window"}

    vis = MagicMock(spec=VisionEngine)
    vis.last_size = (1920, 1080)
    di = MagicMock(spec=DesktopIntelligence)
    di.controller = ctrl

    perception = UnifiedPerceptionService(di, vis, max_age_sec=5.0)
    registry = ActionRegistry(ctrl, vis)
    safety = SafetyEngine()
    policy = AutonomyPolicy(safety)
    estop = EmergencyStop()
    router = AdaptiveInteractionRouter(perception, registry, safety, estop)
    verifier = ActionVerificationEngine(perception)
    return router, verifier, perception, ctrl, safety, policy, estop


@pytest.mark.asyncio
async def test_phase5_1_workflow_a_bound_approval_lifecycle_reject_mismatch_expired_duplicate_and_verify():
    router, verifier, perception, ctrl, _, policy, _ = _harness()
    settings_normal = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=True)
    settings_approved = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False)

    act = AgentAction(
        action_type=ActionType.TYPE_TEXT,
        params={"text": "Hello 51"},
        description="Type harmless note",
        expected_result="Note text entered",
    )

    # 1-4. Classified & SafetyEngine requires approval -> WAITING_FOR_APPROVAL, zero dispatch before approval
    dec = policy.classify_and_evaluate(act, settings_normal)
    assert dec.requires_approval is True and dec.policy_decision == "require_approval"
    bound = policy.build_bound_approval(
        task_id="t-51",
        goal_id="g-51",
        stage_id="s1",
        action=act,
        decision=dec,
        target_app="notepad",
        target_resource="note_doc",
    )
    pre_obs = _obs(obs_id="uobs-pre", hwnd=1001)
    held = await router.route_and_execute(
        InteractionRequest(task_id="t-51", action=act, settings=settings_normal, observation=pre_obs),
        check_live_hwnd=False,
    )
    assert held.ok is False and held.status == "awaiting_approval" and held.requires_approval is True
    ctrl.type_text.assert_not_called()

    # 5 & 8. Mismatched task, action, target, expired, or stale/consumed approval cannot authorize
    assert policy.validate_bound_approval(bound, task_id="other-task", approval_id=bound.approval_id)[0] is False
    assert policy.validate_bound_approval(bound, task_id="t-51", approval_id="apr-wrong")[0] is False
    assert policy.validate_bound_approval(bound, task_id="t-51", approval_id=bound.approval_id, action_type="click_element")[0] is False
    assert policy.validate_bound_approval(bound, task_id="t-51", approval_id=bound.approval_id, target_resource="other_doc")[0] is False
    expired = bound.model_copy(update={"created_at": time.time() - 700.0})
    assert policy.validate_bound_approval(expired, task_id="t-51", approval_id=bound.approval_id)[0] is False
    assert policy.validate_bound_approval(None, task_id="t-51", approval_id=bound.approval_id)[0] is False

    # 6. Exact approval permits exact action and verifies final state
    assert policy.validate_bound_approval(
        bound, task_id="t-51", approval_id=bound.approval_id, action_type=ActionType.TYPE_TEXT.value, target_resource="note_doc"
    )[0] is True
    after_verified = _obs(
        obs_id="uobs-after",
        hwnd=1001,
        elements=[
            UnifiedUIElement(
                element_id="edit-1",
                observation_id="uobs-after",
                role="Edit",
                name="Editor",
                bounds=(10, 10, 400, 200),
                confidence=0.95,
                source_backend=InteractionBackendType.WINDOWS_UIA,
                accessibility_info={"value": "Hello 51"},
            )
        ],
    )
    perception.observe = AsyncMock(return_value=after_verified)
    approved_res = await router.route_execute_and_verify(
        InteractionRequest(task_id="t-51", action=act, settings=settings_approved, observation=pre_obs, expected_hwnd=1001),
        verifier=verifier,
        max_recovery_attempts=1,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert approved_res.ok is True
    assert approved_res.verification is not None and approved_res.verification.status == VerificationStatus.VERIFIED_SUCCESS
    ctrl.type_text.assert_called_once_with("Hello 51")


@pytest.mark.asyncio
async def test_phase5_1_workflow_b_bounded_recovery_stale_non_idempotent_limits_and_safety():
    router, verifier, perception, ctrl, safety, _, estop = _harness()
    btn = UnifiedUIElement(
        element_id="b1",
        observation_id="uobs-0",
        role="Button",
        name="Apply",
        bounds=(100, 100, 80, 40),
        confidence=0.95,
        source_backend=InteractionBackendType.WINDOWS_UIA,
    )
    before = _obs(obs_id="uobs-0", hwnd=1001, elements=[btn])
    unchanged = _obs(obs_id="uobs-1", hwnd=1001, elements=[btn.model_copy(update={"observation_id": "uobs-1"})])
    stale_rec = _obs(obs_id="uobs-stale", hwnd=1001, elements=[btn.model_copy(update={"observation_id": "uobs-stale"})], stale=True)
    click_act = AgentAction(action_type=ActionType.CLICK_ELEMENT, params={"target": "Apply"}, description="Click Apply")

    # 1-3. Dispatch ok != verified success; stale observation during recovery aborts safely
    perception.observe = AsyncMock(side_effect=[unchanged, stale_rec])
    res_stale = await router.route_execute_and_verify(
        InteractionRequest(action=click_act, observation=before, expected_hwnd=1001),
        verifier=verifier,
        max_recovery_attempts=2,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert res_stale.ok is False
    assert res_stale.failure_category == FailureCategory.STALE_ELEMENT
    assert ctrl.click.call_count == 1  # No unsafe retry on stale obs!

    # 4. Uncertain non-idempotent TYPE_TEXT is NOT blindly replayed
    ctrl.type_text.reset_mock()
    perception.observe = AsyncMock(side_effect=[_obs(obs_id="uobs-n1"), _obs(obs_id="uobs-n2")])
    res_non_idem = await router.route_execute_and_verify(
        InteractionRequest(
            action=AgentAction(action_type=ActionType.TYPE_TEXT, params={"text": "Hello 51"}, description="Type note"),
            settings=AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False),
            observation=_obs(obs_id="uobs-n0"),
            expected_hwnd=1001,
        ),
        verifier=verifier,
        max_recovery_attempts=3,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert res_non_idem.ok is False
    assert res_non_idem.non_idempotent_guarded is True
    assert res_non_idem.verification is not None and res_non_idem.verification.status == VerificationStatus.UNCERTAIN
    assert ctrl.type_text.call_count == 1

    # 5 & 7. Idempotent click recovers within limit, and stops strictly at max_recovery_attempts
    ctrl.click.reset_mock()
    changed = _obs(obs_id="uobs-ok", hwnd=1001, title="Applied", elements=[])
    perception.observe = AsyncMock(
        side_effect=[unchanged, _obs(obs_id="uobs-r1", hwnd=1001, elements=[btn.model_copy(update={"observation_id": "uobs-r1"})]), changed]
    )
    res_rec = await router.route_execute_and_verify(
        InteractionRequest(action=click_act, observation=before, expected_hwnd=1001),
        verifier=verifier,
        max_recovery_attempts=1,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert res_rec.ok is True and res_rec.recovery_attempts == 1
    assert res_rec.verification is not None and res_rec.verification.status == VerificationStatus.VERIFIED_SUCCESS
    assert ctrl.click.call_count == 2

    # 6. HWND mismatch during recovery aborts safely
    ctrl.click.reset_mock()
    wrong_hwnd = _obs(obs_id="uobs-wrong", hwnd=9999, elements=[btn.model_copy(update={"observation_id": "uobs-wrong"})])
    perception.observe = AsyncMock(side_effect=[unchanged, wrong_hwnd])
    res_hwnd = await router.route_execute_and_verify(
        InteractionRequest(action=click_act, observation=before, expected_hwnd=1001),
        verifier=verifier,
        max_recovery_attempts=2,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert res_hwnd.ok is False and res_hwnd.failure_category == FailureCategory.WINDOW_CHANGED
    assert ctrl.click.call_count == 1

    # 6b. Emergency Stop during recovery aborts immediately
    ctrl.click.reset_mock()

    async def _trigger_estop(*args, **kwargs):
        estop.trigger()
        return unchanged

    perception.observe = AsyncMock(side_effect=_trigger_estop)
    res_es = await router.route_execute_and_verify(
        InteractionRequest(action=click_act, observation=before, expected_hwnd=1001),
        verifier=verifier,
        max_recovery_attempts=2,
        verify_timeout_sec=0.0,
        check_live_hwnd=False,
    )
    assert res_es.ok is False and res_es.status == "denied"
    assert ctrl.click.call_count == 1
    estop.reset()
