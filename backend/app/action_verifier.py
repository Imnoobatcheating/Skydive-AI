from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from .app_discovery import get_app_registry
from .controller import compare_browser_urls
from .interaction_contracts import (
    InteractionResult,
    UnifiedObservation,
    VerificationResult,
    VerificationStatus,
    is_sensitive_ui_element,
)
from .schemas import ActionType, AgentAction, AppSettings, FailureCategory, WindowInfo
from .unified_perception import UnifiedPerceptionService


def _window_fields(win: Any) -> tuple[int, str, int, str, bool]:
    """Extract (hwnd, title, pid, process_name, responsive) from WindowInfo or dict."""
    if isinstance(win, WindowInfo):
        return int(win.hwnd), str(win.title or ""), int(win.pid), str(win.process_name or ""), bool(win.responsive)
    if isinstance(win, dict):
        return (
            int(win.get("hwnd", 0) or 0),
            str(win.get("title", "") or ""),
            int(win.get("pid", 0) or 0),
            str(win.get("process_name", "") or ""),
            bool(win.get("responsive", True)),
        )
    return 0, "", 0, "", True


def verify_process_window_match(
    visible_windows: Sequence[Any],
    expected_exe: str = "",
    *,
    launched_pid: int = 0,
    title_hints: Sequence[str] = (),
) -> tuple[bool, dict[str, Any], str]:
    """Verify a visible application window by process identity (PID + process_name) with safe title fallback.

    Handles single-instance Electron apps (where launched_pid forwards focus to an existing process whose
    window title may not contain the app name) while rejecting unrelated processes and PID/process mismatches.

    Returns (matched, match_info, reason).
    """
    exp_exe_base = Path(expected_exe).name.lower() if expected_exe else ""
    hints = [h.strip().lower() for h in title_hints if h and h.strip()]

    # 1. Exact PID check first (and detect PID/process mismatch explicitly)
    if launched_pid > 0:
        for w in visible_windows:
            hwnd, title, pid, proc, resp = _window_fields(w)
            if pid == launched_pid:
                if exp_exe_base and proc and proc.lower() != exp_exe_base:
                    return (
                        False,
                        {"hwnd": hwnd, "pid": pid, "process_name": proc, "title": title, "mismatch": True},
                        f"PID/process mismatch: pid={pid} belongs to '{proc}', expected '{exp_exe_base}'.",
                    )
                return (
                    True,
                    {"hwnd": hwnd, "pid": pid, "process_name": proc or exp_exe_base, "title": title, "responsive": resp},
                    f"Verified launched process '{proc or exp_exe_base}' (pid={pid}, hwnd={hwnd}).",
                )

    # 2. Process-name match (supports single-instance Electron apps forwarding focus to an existing PID)
    if exp_exe_base:
        for w in visible_windows:
            hwnd, title, pid, proc, resp = _window_fields(w)
            if proc and proc.lower() == exp_exe_base:
                return (
                    True,
                    {"hwnd": hwnd, "pid": pid, "process_name": proc, "title": title, "responsive": resp},
                    f"Verified running process '{proc}' (pid={pid}, hwnd={hwnd}, title='{title}').",
                )

    # 3. Title hint fallback ONLY for windows without process_name metadata (avoids unrelated-process false positives)
    if hints:
        for w in visible_windows:
            hwnd, title, pid, proc, resp = _window_fields(w)
            if proc and exp_exe_base and proc.lower() != exp_exe_base:
                continue
            title_low = title.lower()
            if any(h in title_low for h in hints):
                return (
                    True,
                    {"hwnd": hwnd, "pid": pid, "process_name": proc, "title": title, "responsive": resp},
                    f"Verified visible window '{title}' matching title hint.",
                )

    return False, {}, f"No visible window matched process '{exp_exe_base or 'unknown'}' or hints {hints}."


def _ui_signature(obs: UnifiedObservation) -> tuple[Any, ...]:
    """Compact structural fingerprint of observable UI state (excluding raw sensitive values)."""
    el_sig = tuple(
        (
            el.element_id if not el.is_sensitive else "sensitive",
            el.role,
            "[REDACTED]" if el.is_sensitive else el.name,
            el.bounds,
            el.enabled,
            "" if el.is_sensitive else str(el.accessibility_info.get("value", ""))[:120],
        )
        for el in obs.elements[:60]
    )
    return (
        obs.hwnd,
        obs.window_title,
        obs.page_url,
        len(obs.visible_windows),
        len(obs.elements),
        el_sig,
    )


class ActionVerificationEngine:
    """Post-action state verification engine built on Phase 1 UnifiedPerceptionService.

    Never treats dispatch success as semantic task success; compares before/after observations,
    enforces freshness and HWND identity, and strictly redacts sensitive content.
    """

    DEFAULT_TIMEOUT_SEC = 2.5
    DEFAULT_POLL_INTERVAL_SEC = 0.25

    def __init__(self, perception: UnifiedPerceptionService) -> None:
        self.perception = perception

    def verify(
        self,
        action: AgentAction,
        dispatch_result: InteractionResult,
        before_obs: Optional[UnifiedObservation],
        after_obs: Optional[UnifiedObservation],
        *,
        expected_hwnd: int = 0,
        check_live_hwnd: bool = True,
    ) -> VerificationResult:
        """Synchronously evaluate post-action state against expected outcome."""
        at = action.action_type

        # 1. Blocked / denied / awaiting approval
        if dispatch_result.status in ("denied", "awaiting_approval"):
            return VerificationResult(
                status=VerificationStatus.BLOCKED,
                action_type=at.value,
                expected_state=action.expected_result or at.value,
                observed_state=dispatch_result.status,
                verification_method="policy_gate",
                confidence=1.0,
                reason=dispatch_result.error or f"Action blocked ({dispatch_result.status}).",
                failure_category=FailureCategory.POLICY_DENIED,
            )

        # 2. Dispatch itself failed
        if not dispatch_result.ok:
            return VerificationResult(
                status=VerificationStatus.VERIFIED_FAILURE,
                action_type=at.value,
                expected_state=action.expected_result or at.value,
                observed_state="dispatch_failed",
                verification_method="dispatch_result",
                confidence=0.95,
                reason=dispatch_result.error or "Action dispatch failed.",
                failure_category=dispatch_result.failure_category or FailureCategory.UNKNOWN_ERROR,
            )

        # 3. Require fresh post-action observation (never equate dispatch ok with verified success!)
        if after_obs is None:
            return VerificationResult(
                status=VerificationStatus.UNCERTAIN,
                action_type=at.value,
                expected_state=action.expected_result or at.value,
                observed_state="no_post_observation",
                verification_method="post_observation_missing",
                confidence=0.3,
                reason="Action was dispatched, but no post-action observation is available to verify state.",
                failure_category=FailureCategory.VERIFICATION_FAILED,
            )

        if not self.perception.is_fresh(after_obs, check_live_hwnd=check_live_hwnd):
            return VerificationResult(
                status=VerificationStatus.VERIFIED_FAILURE,
                action_type=at.value,
                expected_state=action.expected_result or at.value,
                observed_state="stale_observation",
                verification_method="freshness_gate",
                confidence=0.95,
                reason=f"Rejected stale post-action observation '{after_obs.observation_id}'.",
                failure_category=FailureCategory.STALE_ELEMENT,
                observation_id=after_obs.observation_id,
            )

        # 4. Window / HWND identity check (skip for OPEN_APP / FOCUS_WINDOW which intentionally change active HWND)
        if expected_hwnd and at not in (ActionType.OPEN_APP, ActionType.FOCUS_WINDOW) and after_obs.hwnd != expected_hwnd:
            return VerificationResult(
                status=VerificationStatus.VERIFIED_FAILURE,
                action_type=at.value,
                expected_state=f"Active window hwnd={expected_hwnd}",
                observed_state=f"Active window hwnd={after_obs.hwnd}",
                verification_method="hwnd_identity_check",
                confidence=0.95,
                reason=f"Window/HWND identity mismatch after action: expected hwnd={expected_hwnd}, observed hwnd={after_obs.hwnd}.",
                failure_category=FailureCategory.WINDOW_CHANGED,
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
                matched_pid=after_obs.pid,
                matched_process=after_obs.process_name,
            )

        # 5. Action-specific semantic verification
        if at == ActionType.OPEN_APP:
            return self._verify_open_app(action, dispatch_result, after_obs)
        if at == ActionType.OPEN_URL:
            return self._verify_open_url(action, before_obs, after_obs)
        if at == ActionType.CLICK_ELEMENT:
            return self._verify_click(action, before_obs, after_obs)
        if at == ActionType.TYPE_TEXT:
            return self._verify_type_text(action, before_obs, after_obs)
        if at == ActionType.FOCUS_WINDOW:
            return self._verify_focus_window(action, after_obs)

        # Generic delta check for keyboard/mouse/scroll/other actions
        if before_obs is not None and _ui_signature(before_obs) != _ui_signature(after_obs):
            return VerificationResult(
                status=VerificationStatus.VERIFIED_SUCCESS,
                action_type=at.value,
                expected_state=action.expected_result or f"State change after {at.value}",
                observed_state="ui_state_changed",
                verification_method="observation_delta",
                confidence=0.85,
                reason=f"Observed fresh UI state transition after '{at.value}'.",
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
                matched_pid=after_obs.pid,
                matched_process=after_obs.process_name,
            )

        return VerificationResult(
            status=VerificationStatus.UNCERTAIN,
            action_type=at.value,
            expected_state=action.expected_result or at.value,
            observed_state="no_observable_delta",
            verification_method="observation_delta",
            confidence=0.45,
            reason=f"Action '{at.value}' dispatched, but observable state did not conclusively change.",
            observation_id=after_obs.observation_id,
            matched_hwnd=after_obs.hwnd,
        )

    def _verify_open_app(
        self,
        action: AgentAction,
        dispatch_result: InteractionResult,
        after_obs: UnifiedObservation,
    ) -> VerificationResult:
        target = str(action.params.get("app", action.params.get("name", ""))).strip()
        expected_exe = str(dispatch_result.data.get("exe", "") or "")
        launched_pid = int(dispatch_result.data.get("pid", 0) or 0)
        hints: list[str] = [target.lower()] if target else []

        resolved = get_app_registry().resolve(target, allow_refresh=False)
        if resolved.ok and resolved.app is not None:
            if not expected_exe and resolved.app.launch_kind == "executable":
                expected_exe = resolved.app.target
            if resolved.app.display_name.lower() not in hints:
                hints.append(resolved.app.display_name.lower())

        windows = list(after_obs.visible_windows)
        if after_obs.window is not None and not any(w.hwnd == after_obs.window.hwnd for w in windows):
            windows.insert(0, after_obs.window)

        matched, info, reason = verify_process_window_match(
            windows,
            expected_exe=expected_exe,
            launched_pid=launched_pid,
            title_hints=hints,
        )
        if matched:
            if info.get("responsive") is False:
                return VerificationResult(
                    status=VerificationStatus.UNCERTAIN,
                    action_type=ActionType.OPEN_APP.value,
                    expected_state=f"Responsive window for '{target}'",
                    observed_state=f"Unresponsive window (hwnd={info.get('hwnd')})",
                    verification_method="process_window_check",
                    confidence=0.5,
                    reason=f"Process '{info.get('process_name')}' window is visible but not responding.",
                    failure_category=FailureCategory.APPLICATION_NOT_RESPONDING,
                    observation_id=after_obs.observation_id,
                    matched_hwnd=int(info.get("hwnd", 0)),
                    matched_pid=int(info.get("pid", 0)),
                    matched_process=str(info.get("process_name", "")),
                )
            return VerificationResult(
                status=VerificationStatus.VERIFIED_SUCCESS,
                action_type=ActionType.OPEN_APP.value,
                expected_state=f"Application '{target}' window visible",
                observed_state=f"process={info.get('process_name')}, hwnd={info.get('hwnd')}, pid={info.get('pid')}",
                verification_method="process_window_check",
                confidence=0.95,
                reason=reason,
                observation_id=after_obs.observation_id,
                matched_hwnd=int(info.get("hwnd", 0)),
                matched_pid=int(info.get("pid", 0)),
                matched_process=str(info.get("process_name", "")),
            )

        return VerificationResult(
            status=VerificationStatus.VERIFIED_FAILURE,
            action_type=ActionType.OPEN_APP.value,
            expected_state=f"Application '{target}' window visible",
            observed_state=f"{len(windows)} visible window(s) checked, no process match",
            verification_method="process_window_check",
            confidence=0.9,
            reason=reason,
            failure_category=FailureCategory.WINDOW_CHANGED if info.get("mismatch") else FailureCategory.VERIFICATION_FAILED,
            observation_id=after_obs.observation_id,
            matched_hwnd=int(info.get("hwnd", 0)),
            matched_pid=int(info.get("pid", 0)),
            matched_process=str(info.get("process_name", "")),
        )

    def _verify_open_url(
        self,
        action: AgentAction,
        before_obs: Optional[UnifiedObservation],
        after_obs: UnifiedObservation,
    ) -> VerificationResult:
        requested = str(action.params.get("url", "")).strip()
        before_url = before_obs.page_url if before_obs is not None else ""
        matched, match_type, detail = compare_browser_urls(
            requested,
            after_obs.page_url or "",
            before_url=before_url,
            allow_redirect=True,
        )
        if matched:
            return VerificationResult(
                status=VerificationStatus.VERIFIED_SUCCESS,
                action_type=ActionType.OPEN_URL.value,
                expected_state=f"Browser navigates to {requested}",
                observed_state=after_obs.page_url,
                verification_method=f"url_check:{match_type}",
                confidence=0.95,
                reason=detail,
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
            )
        status = VerificationStatus.UNCERTAIN if match_type == "unreadable" else VerificationStatus.VERIFIED_FAILURE
        return VerificationResult(
            status=status,
            action_type=ActionType.OPEN_URL.value,
            expected_state=f"Browser navigates to {requested}",
            observed_state=after_obs.page_url or "unreadable",
            verification_method=f"url_check:{match_type}",
            confidence=0.85 if status == VerificationStatus.VERIFIED_FAILURE else 0.4,
            reason=detail,
            failure_category=FailureCategory.VERIFICATION_FAILED,
            observation_id=after_obs.observation_id,
            matched_hwnd=after_obs.hwnd,
        )

    def _verify_click(
        self,
        action: AgentAction,
        before_obs: Optional[UnifiedObservation],
        after_obs: UnifiedObservation,
    ) -> VerificationResult:
        target = str(action.params.get("target", "")).strip()
        if before_obs is None:
            return VerificationResult(
                status=VerificationStatus.UNCERTAIN,
                action_type=ActionType.CLICK_ELEMENT.value,
                expected_state=action.expected_result or f"UI changes after clicking '{target}'",
                observed_state="no_before_observation",
                verification_method="ui_delta_check",
                confidence=0.45,
                reason="Click dispatched without a pre-action baseline observation; state change is uncertain.",
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
            )

        if _ui_signature(before_obs) != _ui_signature(after_obs):
            return VerificationResult(
                status=VerificationStatus.VERIFIED_SUCCESS,
                action_type=ActionType.CLICK_ELEMENT.value,
                expected_state=action.expected_result or f"UI changes after clicking '{target}'",
                observed_state="ui_state_changed",
                verification_method="ui_delta_check",
                confidence=0.9,
                reason=f"Verified UI state transition after clicking '{target}'.",
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
                matched_pid=after_obs.pid,
                matched_process=after_obs.process_name,
            )

        return VerificationResult(
            status=VerificationStatus.VERIFIED_FAILURE,
            action_type=ActionType.CLICK_ELEMENT.value,
            expected_state=action.expected_result or f"UI changes after clicking '{target}'",
            observed_state="ui_state_unchanged",
            verification_method="ui_delta_check",
            confidence=0.9,
            reason=f"Click on '{target}' was dispatched, but observed application state remained unchanged.",
            failure_category=FailureCategory.VERIFICATION_FAILED,
            observation_id=after_obs.observation_id,
            matched_hwnd=after_obs.hwnd,
        )

    def _verify_type_text(
        self,
        action: AgentAction,
        before_obs: Optional[UnifiedObservation],
        after_obs: UnifiedObservation,
    ) -> VerificationResult:
        raw_text = str(action.params.get("text", ""))
        sensitive_context = (
            after_obs.sensitive_elements_redacted > 0
            or any(el.is_sensitive for el in after_obs.elements)
            or is_sensitive_ui_element(name=action.description, description=str(action.params.get("target", "")))
        )
        if sensitive_context:
            # Never log or expose typed text or observed values when sensitive fields are present
            changed = before_obs is not None and _ui_signature(before_obs) != _ui_signature(after_obs)
            return VerificationResult(
                status=VerificationStatus.VERIFIED_SUCCESS if changed else VerificationStatus.UNCERTAIN,
                action_type=ActionType.TYPE_TEXT.value,
                expected_state="Text entered [REDACTED]",
                observed_state="State updated [REDACTED]" if changed else "Unverified [REDACTED]",
                verification_method="sensitive_redacted_check",
                confidence=0.8 if changed else 0.4,
                reason="Sensitive context detected; verification output redacted.",
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
                sensitive_redacted=True,
            )

        # Check non-sensitive element values for the typed text
        for el in after_obs.elements:
            if el.is_sensitive:
                continue
            val = str(el.accessibility_info.get("value", "") or "")
            if raw_text and raw_text in val:
                return VerificationResult(
                    status=VerificationStatus.VERIFIED_SUCCESS,
                    action_type=ActionType.TYPE_TEXT.value,
                    expected_state=f"Text entered (len={len(raw_text)})",
                    observed_state=f"Matched in control '{el.name}' (len={len(val)})",
                    verification_method="uia_value_check",
                    confidence=0.95,
                    reason=f"Verified text appears in control '{el.name}'.",
                    observation_id=after_obs.observation_id,
                    matched_hwnd=after_obs.hwnd,
                )

        if before_obs is not None and _ui_signature(before_obs) != _ui_signature(after_obs):
            return VerificationResult(
                status=VerificationStatus.VERIFIED_SUCCESS,
                action_type=ActionType.TYPE_TEXT.value,
                expected_state=f"Text entered (len={len(raw_text)})",
                observed_state="ui_state_changed",
                verification_method="ui_delta_check",
                confidence=0.8,
                reason="Observed UI state transition after text input.",
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
            )

        return VerificationResult(
            status=VerificationStatus.UNCERTAIN,
            action_type=ActionType.TYPE_TEXT.value,
            expected_state=f"Text entered (len={len(raw_text)})",
            observed_state="text_not_observed",
            verification_method="uia_value_check",
            confidence=0.45,
            reason="Text input was dispatched, but the typed text could not be confirmed in accessible controls.",
            observation_id=after_obs.observation_id,
            matched_hwnd=after_obs.hwnd,
        )

    def _verify_focus_window(self, action: AgentAction, after_obs: UnifiedObservation) -> VerificationResult:
        needle = str(action.params.get("title", "")).strip().lower()
        if needle and needle in (after_obs.window_title or "").lower():
            return VerificationResult(
                status=VerificationStatus.VERIFIED_SUCCESS,
                action_type=ActionType.FOCUS_WINDOW.value,
                expected_state=f"Window matching '{needle}' focused",
                observed_state=after_obs.window_title,
                verification_method="foreground_window_check",
                confidence=0.95,
                reason=f"Foreground window '{after_obs.window_title}' matches '{needle}'.",
                observation_id=after_obs.observation_id,
                matched_hwnd=after_obs.hwnd,
            )
        return VerificationResult(
            status=VerificationStatus.VERIFIED_FAILURE,
            action_type=ActionType.FOCUS_WINDOW.value,
            expected_state=f"Window matching '{needle}' focused",
            observed_state=after_obs.window_title or "none",
            verification_method="foreground_window_check",
            confidence=0.9,
            reason=f"Foreground window '{after_obs.window_title}' did not match '{needle}'.",
            failure_category=FailureCategory.WINDOW_CHANGED,
            observation_id=after_obs.observation_id,
            matched_hwnd=after_obs.hwnd,
        )

    async def verify_with_poll(
        self,
        action: AgentAction,
        dispatch_result: InteractionResult,
        before_obs: Optional[UnifiedObservation],
        settings: Optional[AppSettings] = None,
        *,
        expected_hwnd: int = 0,
        timeout_sec: Optional[float] = None,
        poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
        check_live_hwnd: bool = True,
    ) -> tuple[VerificationResult, Optional[UnifiedObservation]]:
        """Poll fresh observations up to timeout_sec until verification succeeds or fails definitively."""
        if dispatch_result.status in ("denied", "awaiting_approval") or not dispatch_result.ok:
            return self.verify(
                action, dispatch_result, before_obs, None, expected_hwnd=expected_hwnd, check_live_hwnd=check_live_hwnd
            ), None

        deadline = time.monotonic() + (self.DEFAULT_TIMEOUT_SEC if timeout_sec is None else max(0.0, float(timeout_sec)))
        last_ver: Optional[VerificationResult] = None
        last_obs: Optional[UnifiedObservation] = None

        while True:
            after_obs = await self.perception.observe(settings or AppSettings(), force_refresh=True)
            ver = self.verify(
                action,
                dispatch_result,
                before_obs,
                after_obs,
                expected_hwnd=expected_hwnd,
                check_live_hwnd=check_live_hwnd,
            )
            last_ver, last_obs = ver, after_obs
            if ver.status in (VerificationStatus.VERIFIED_SUCCESS, VerificationStatus.BLOCKED):
                return ver, after_obs
            if ver.failure_category in (FailureCategory.STALE_ELEMENT, FailureCategory.WINDOW_CHANGED):
                return ver, after_obs
            if time.monotonic() >= deadline:
                return ver, after_obs
            await asyncio.sleep(min(poll_interval_sec, max(0.01, deadline - time.monotonic())))
