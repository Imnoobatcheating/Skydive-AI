from __future__ import annotations

from typing import Any, Optional

from .action_registry import ActionRegistry
from .agent import EmergencyStop
from .browser_adapter import BrowserAdapter
from .interaction_backends import (
    BrowserDOMAdapter,
    ComputerVisionAdapter,
    InteractionBackend,
    KeyboardMouseAdapter,
    WindowsUIAAdapter,
)
from .interaction_contracts import (
    BackendCapabilities,
    InteractionBackendType,
    InteractionRequest,
    InteractionResult,
    UnifiedObservation,
)
from .schemas import ActionType, AgentAction, FailureCategory, RiskLevel
from .security import SafetyEngine
from .unified_perception import UnifiedPerceptionService

NON_IDEMPOTENT_INTERACTIONS = frozenset({ActionType.TYPE_TEXT, ActionType.HOTKEY, ActionType.PRESS_KEY, ActionType.DRAG_DROP})


class AdaptiveInteractionRouter:
    """Deterministic, safety-gated router selecting the best interaction backend with bounded controlled fallback.

    Invariant: Every dispatch and every fallback strictly enforces EmergencyStop, ActionRegistry validation,
    SafetyEngine policy/approval gates, observation freshness, HWND identity, and sensitive-field protection.
    """

    def __init__(
        self,
        perception: UnifiedPerceptionService,
        registry: ActionRegistry,
        safety: SafetyEngine,
        emergency_stop: EmergencyStop,
        *,
        browser_adapter: Optional[BrowserAdapter] = None,
        backends: Optional[list[InteractionBackend]] = None,
    ) -> None:
        self.perception = perception
        self.registry = registry
        self.safety = safety
        self.emergency_stop = emergency_stop
        self.backends: list[InteractionBackend] = (
            list(backends)
            if backends is not None
            else [
                BrowserDOMAdapter(browser_adapter),
                WindowsUIAAdapter(registry.controller, registry.vision),
                ComputerVisionAdapter(registry.controller, registry.vision),
                KeyboardMouseAdapter(registry.controller),
            ]
        )

    def _score_capability(self, cap: BackendCapabilities, req: InteractionRequest, obs: UnifiedObservation) -> float:
        """Deterministic weighted score combining backend reliability, grounding confidence, and context fit."""
        fit_bonus = 0.0
        at = req.action.action_type
        if cap.backend == InteractionBackendType.BROWSER_DOM and obs.app_type == "browser":
            fit_bonus = 1.0
        elif cap.backend == InteractionBackendType.WINDOWS_UIA and at == ActionType.CLICK_ELEMENT:
            fit_bonus = 0.9
        elif cap.backend == InteractionBackendType.KEYBOARD_MOUSE and at in (
            ActionType.TYPE_TEXT,
            ActionType.PRESS_KEY,
            ActionType.HOTKEY,
            ActionType.FOCUS_WINDOW,
        ):
            fit_bonus = 0.95
        elif cap.backend == InteractionBackendType.COMPUTER_VISION:
            fit_bonus = 0.35
        return round(0.50 * cap.reliability + 0.35 * cap.confidence + 0.15 * fit_bonus, 4)

    def _check_safety(self, action: AgentAction, req: InteractionRequest) -> Optional[InteractionResult]:
        if self.emergency_stop.is_stopped:
            return InteractionResult(
                ok=False,
                status="denied",
                risk_level=RiskLevel.BLOCKED,
                error="Emergency stop is active.",
            )
        decision, risk, reason = self.safety.evaluate_policy(
            action,
            execution_mode=req.settings.execution_mode,
            require_confirmation=req.settings.require_confirmation,
        )
        if decision == "deny" or risk == RiskLevel.BLOCKED:
            return InteractionResult(
                ok=False,
                status="denied",
                risk_level=risk,
                error=reason,
            )
        if decision == "require_approval":
            return InteractionResult(
                ok=False,
                status="awaiting_approval",
                risk_level=risk,
                requires_approval=True,
                error=reason,
            )
        return None

    async def route_and_execute(
        self,
        req: InteractionRequest,
        *,
        check_live_hwnd: bool = True,
    ) -> InteractionResult:
        """Select the highest-scoring valid backend and execute with bounded, safety-gated fallback."""
        # 1. Emergency Stop & ActionRegistry validation (never bypassed)
        if self.emergency_stop.is_stopped:
            return InteractionResult(
                ok=False,
                status="denied",
                failure_category=FailureCategory.POLICY_DENIED,
                risk_level=RiskLevel.BLOCKED,
                error="Emergency stop is active.",
            )

        valid_act, val_err = self.registry.validate_action(req.action)
        if not valid_act:
            return InteractionResult(
                ok=False,
                status="failed",
                failure_category=FailureCategory.POLICY_DENIED,
                error=val_err,
            )

        # 2. Primary SafetyEngine & approval gate
        safety_block = self._check_safety(req.action, req)
        if safety_block is not None:
            return safety_block

        # 3. Observation freshness & window/HWND identity verification (fail closed on stale or mismatched window)
        obs: Optional[UnifiedObservation] = req.observation
        if obs is None:
            obs = await self.perception.observe(
                req.settings,
                allow_vision_fallback=req.allow_vision_fallback,
            )

        if not self.perception.is_fresh(obs, check_live_hwnd=check_live_hwnd):
            return InteractionResult(
                ok=False,
                status="failed",
                failure_category=FailureCategory.STALE_ELEMENT,
                error=f"Stale observation '{obs.observation_id}'; fresh observation is required before executing.",
            )

        if req.expected_hwnd and obs.hwnd != req.expected_hwnd:
            return InteractionResult(
                ok=False,
                status="failed",
                failure_category=FailureCategory.WINDOW_CHANGED,
                error=f"Window/HWND identity mismatch: expected hwnd={req.expected_hwnd}, observed hwnd={obs.hwnd}.",
            )

        # 4. Probe all backends and rank deterministically
        probed: list[tuple[float, InteractionBackend, BackendCapabilities]] = []
        probe_reasons: list[str] = []
        saw_ambiguous = ""
        saw_sensitive = ""

        for backend in self.backends:
            cap = await backend.probe(req, obs)
            if cap.sensitive_blocked:
                saw_sensitive = cap.reason
            if cap.ambiguous:
                saw_ambiguous = cap.reason
            if cap.available and cap.suitable:
                score = self._score_capability(cap, req, obs)
                probed.append((score, backend, cap))
            else:
                probe_reasons.append(f"{backend.backend_type.value}: {cap.reason}")

        if saw_sensitive:
            return InteractionResult(
                ok=False,
                status="denied",
                risk_level=RiskLevel.HIGH,
                error=saw_sensitive,
            )
        if not probed and saw_ambiguous:
            return InteractionResult(
                ok=False,
                status="ambiguous",
                error=saw_ambiguous,
            )
        if not probed:
            return InteractionResult(
                ok=False,
                status="failed",
                failure_category=FailureCategory.ELEMENT_NOT_FOUND,
                error="No safe interaction backend is available for this action (" + "; ".join(probe_reasons) + ").",
            )

        probed.sort(key=lambda item: item[0], reverse=True)

        # 5. Execute primary backend + bounded controlled fallback (never retry the same backend)
        max_attempts = 1 + max(0, int(req.max_fallbacks))
        fallback_chain: list[InteractionBackendType] = []
        last_result: Optional[InteractionResult] = None

        for idx, (_, backend, cap) in enumerate(probed[:max_attempts]):
            # Re-validate safety, EmergencyStop, freshness, HWND, and element reference before EVERY attempt/fallback
            if idx > 0:
                fb_action = req.action.model_copy(
                    update={
                        "description": f"{req.action.description or req.action.action_type.value} [fallback:{backend.backend_type.value}]"
                    }
                )
                fb_block = self._check_safety(fb_action, req)
                if fb_block is not None:
                    fb_block.fallback_chain = list(fallback_chain)
                    return fb_block

                if not self.perception.is_fresh(obs, check_live_hwnd=check_live_hwnd):
                    return InteractionResult(
                        ok=False,
                        fallback_chain=list(fallback_chain),
                        status="failed",
                        failure_category=FailureCategory.STALE_ELEMENT,
                        error=f"Observation '{obs.observation_id}' became stale before fallback to {backend.backend_type.value}.",
                    )
                if req.expected_hwnd and obs.hwnd != req.expected_hwnd:
                    return InteractionResult(
                        ok=False,
                        fallback_chain=list(fallback_chain),
                        status="failed",
                        failure_category=FailureCategory.WINDOW_CHANGED,
                        error=f"HWND mismatch before fallback: expected {req.expected_hwnd}, observed {obs.hwnd}.",
                    )

            if cap.matched_element is not None:
                ok_ref, ref_err = self.perception.validate_element_reference(
                    cap.matched_element,
                    obs,
                    check_live_hwnd=check_live_hwnd,
                )
                if not ok_ref:
                    return InteractionResult(
                        ok=False,
                        backend_used=backend.backend_type,
                        fallback_chain=list(fallback_chain),
                        status="denied" if "sensitive" in ref_err.lower() else "failed",
                        error=ref_err,
                    )

            fallback_chain.append(backend.backend_type)
            result = await backend.execute(req, obs, cap)
            result.fallback_chain = list(fallback_chain)
            if result.ok:
                return result

            last_result = result
            # Never replay non-idempotent actions or timed-out dispatched clicks across fallback backends
            if result.non_idempotent_guarded or req.action.action_type in NON_IDEMPOTENT_INTERACTIONS:
                return result

        assert last_result is not None
        return last_result

    async def route_execute_and_verify(
        self,
        req: InteractionRequest,
        *,
        verifier: Optional[Any] = None,
        max_recovery_attempts: int = 1,
        verify_timeout_sec: float = 0.5,
        check_live_hwnd: bool = True,
    ) -> InteractionResult:
        """Execute via route_and_execute(), verify post-action state, and perform bounded safety-gated recovery."""
        from .action_verifier import ActionVerificationEngine
        from .interaction_contracts import VerificationStatus

        ver_engine = verifier if verifier is not None else ActionVerificationEngine(self.perception)
        before_obs = req.observation
        if before_obs is None:
            before_obs = await self.perception.observe(req.settings, allow_vision_fallback=req.allow_vision_fallback)
        req_with_obs = req.model_copy(update={"observation": before_obs})

        result = await self.route_and_execute(req_with_obs, check_live_hwnd=check_live_hwnd)
        if result.status in ("denied", "awaiting_approval", "ambiguous"):
            result.verification = ver_engine.verify(
                req.action, result, before_obs, None, expected_hwnd=req.expected_hwnd, check_live_hwnd=check_live_hwnd
            )
            return result

        ver, after_obs = await ver_engine.verify_with_poll(
            req.action,
            result,
            before_obs,
            req.settings,
            expected_hwnd=req.expected_hwnd,
            timeout_sec=verify_timeout_sec,
            check_live_hwnd=check_live_hwnd,
        )
        result.verification = ver
        if ver.status == VerificationStatus.VERIFIED_SUCCESS:
            return result

        # Dispatch succeeded, but semantic verification failed or remained uncertain -> never falsely report ok=True
        result.ok = False
        result.status = "failed"
        result.error = ver.reason or result.error or "Post-action verification failed."
        result.failure_category = ver.failure_category or result.failure_category

        # Bounded recovery loop
        limit = max(0, int(max_recovery_attempts))
        is_non_idempotent = req.action.action_type in NON_IDEMPOTENT_INTERACTIONS or result.non_idempotent_guarded

        if is_non_idempotent:
            # Never blindly replay non-idempotent actions; re-observe once to inspect state before deciding
            if self.emergency_stop.is_stopped:
                return InteractionResult(
                    ok=False,
                    backend_used=result.backend_used,
                    fallback_chain=list(result.fallback_chain),
                    status="denied",
                    risk_level=RiskLevel.BLOCKED,
                    non_idempotent_guarded=True,
                    verification=ver,
                    error="Emergency stop is active during recovery.",
                )
            fresh_check = await self.perception.observe(req.settings, force_refresh=True)
            re_ver = ver_engine.verify(
                req.action,
                InteractionResult(ok=True, backend_used=result.backend_used, status="completed", data=result.data),
                before_obs,
                fresh_check,
                expected_hwnd=req.expected_hwnd,
                check_live_hwnd=check_live_hwnd,
            )
            result.verification = re_ver
            if re_ver.status == VerificationStatus.VERIFIED_SUCCESS:
                result.ok = True
                result.status = "completed"
                result.error = ""
                return result
            result.non_idempotent_guarded = True
            result.error = f"Non-idempotent action '{req.action.action_type.value}' not replayed automatically ({re_ver.reason})."
            return result

        for attempt in range(1, limit + 1):
            if self.emergency_stop.is_stopped:
                return InteractionResult(
                    ok=False,
                    backend_used=result.backend_used,
                    fallback_chain=list(result.fallback_chain),
                    status="denied",
                    risk_level=RiskLevel.BLOCKED,
                    verification=ver,
                    recovery_attempts=attempt - 1,
                    error="Emergency stop is active during recovery.",
                )

            # Re-run SafetyEngine & approval gate before every recovery action
            rec_action = req.action.model_copy(
                update={"description": f"{req.action.description or req.action.action_type.value} [recovery:{attempt}]"}
            )
            safety_block = self._check_safety(rec_action, req)
            if safety_block is not None:
                safety_block.fallback_chain = list(result.fallback_chain)
                safety_block.verification = ver
                safety_block.recovery_attempts = attempt - 1
                return safety_block

            # Re-observe fresh application state and revalidate HWND identity before retrying
            fresh_obs = await self.perception.observe(
                req.settings,
                allow_vision_fallback=req.allow_vision_fallback,
                force_refresh=True,
            )
            if not self.perception.is_fresh(fresh_obs, check_live_hwnd=check_live_hwnd):
                result.recovery_attempts = attempt
                result.failure_category = FailureCategory.STALE_ELEMENT
                result.error = "Recovery aborted: fresh observation could not be established."
                return result
            if req.expected_hwnd and fresh_obs.hwnd != req.expected_hwnd:
                result.recovery_attempts = attempt
                result.failure_category = FailureCategory.WINDOW_CHANGED
                result.error = f"Recovery aborted: HWND mismatch (expected {req.expected_hwnd}, observed {fresh_obs.hwnd})."
                return result

            retry_req = req.model_copy(update={"action": rec_action, "observation": fresh_obs})
            retry_res = await self.route_and_execute(retry_req, check_live_hwnd=check_live_hwnd)
            retry_res.recovery_attempts = attempt
            if retry_res.status in ("denied", "awaiting_approval", "ambiguous"):
                retry_res.verification = ver_engine.verify(
                    rec_action, retry_res, fresh_obs, None, expected_hwnd=req.expected_hwnd, check_live_hwnd=check_live_hwnd
                )
                return retry_res

            ver, _ = await ver_engine.verify_with_poll(
                rec_action,
                retry_res,
                fresh_obs,
                req.settings,
                expected_hwnd=req.expected_hwnd,
                timeout_sec=verify_timeout_sec,
                check_live_hwnd=check_live_hwnd,
            )
            retry_res.verification = ver
            if ver.status == VerificationStatus.VERIFIED_SUCCESS:
                retry_res.ok = True
                retry_res.status = "completed"
                return retry_res

            retry_res.ok = False
            retry_res.status = "failed"
            retry_res.error = ver.reason or retry_res.error or "Recovery verification failed."
            retry_res.failure_category = ver.failure_category or retry_res.failure_category
            result = retry_res

        return result
