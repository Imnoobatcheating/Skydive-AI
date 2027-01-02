from __future__ import annotations

import asyncio
from typing import Any, Optional, Protocol

from .browser_adapter import BrowserAdapter
from .controller import DesktopController
from .interaction_contracts import (
    BackendCapabilities,
    InteractionBackendType,
    InteractionRequest,
    InteractionResult,
    UnifiedObservation,
    UnifiedUIElement,
)
from .schemas import ActionType, FailureCategory
from .vision import VisionEngine


class InteractionBackend(Protocol):
    backend_type: InteractionBackendType

    async def probe(self, req: InteractionRequest, obs: UnifiedObservation) -> BackendCapabilities: ...

    async def execute(
        self,
        req: InteractionRequest,
        obs: UnifiedObservation,
        cap: BackendCapabilities,
    ) -> InteractionResult: ...


def _has_clickable_bounds(el: UnifiedUIElement) -> bool:
    _, _, w, h = el.bounds
    return w > 0 and h > 0


def _match_element_in_observation(
    obs: UnifiedObservation,
    target: str,
    *,
    source_backend: InteractionBackendType,
    control_type: Optional[str] = None,
    min_confidence: float = 0.6,
) -> tuple[Optional[UnifiedUIElement], bool, bool, str]:
    """Find a matching visible, enabled element for a backend.

    Returns (matched_element, ambiguous, sensitive_blocked, reason).
    """
    q = " ".join((target or "").strip().lower().split())
    if not q:
        return None, False, False, "Empty target label."
    ct = (control_type or "").strip().lower()

    candidates = [
        el
        for el in obs.elements
        if el.source_backend == source_backend and el.visible and el.enabled and el.confidence >= min_confidence
    ]
    if ct:
        candidates = [
            el
            for el in candidates
            if ct == (el.role or "").lower()
            or ct == str(el.accessibility_info.get("control_type", "")).lower()
            or ct == str(el.accessibility_info.get("tag", "")).lower()
        ]

    # Exact matches first, then safe substring matches
    exact = [el for el in candidates if (el.name or "").strip().lower() == q]
    matches = exact or [el for el in candidates if q in (el.name or "").strip().lower()]

    if not matches:
        # Check if the only matching control was redacted as sensitive
        if any(el.source_backend == source_backend and el.is_sensitive for el in obs.elements):
            return None, False, False, f"No non-sensitive {source_backend.value} element matched '{target}'."
        return None, False, False, f"No {source_backend.value} element matched '{target}'."

    if any(el.is_sensitive for el in matches):
        return None, False, True, f"Target '{target}' matched a sensitive/password control and is blocked."

    if len(matches) > 1:
        # Ambiguous if top two matches have close confidence
        matches.sort(key=lambda e: e.confidence, reverse=True)
        if (matches[0].confidence - matches[1].confidence) < 0.08:
            return None, True, False, f"Multiple {source_backend.value} elements match '{target}' ambiguously."

    return matches[0], False, False, ""


class BrowserDOMAdapter:
    """Thin adapter reusing the existing BrowserAdapter/CDP without creating another CDP manager."""

    backend_type = InteractionBackendType.BROWSER_DOM
    SUPPORTED_ACTIONS = frozenset({ActionType.CLICK_ELEMENT, ActionType.TYPE_TEXT, ActionType.OPEN_URL, ActionType.SCROLL})

    def __init__(self, adapter: Optional[BrowserAdapter] = None) -> None:
        self.adapter = adapter

    async def probe(self, req: InteractionRequest, obs: UnifiedObservation) -> BackendCapabilities:
        at = req.action.action_type
        if at not in self.SUPPORTED_ACTIONS:
            return BackendCapabilities(backend=self.backend_type, reason=f"Action '{at.value}' not handled by Browser DOM.")
        if self.adapter is None or not self.adapter.is_connected:
            return BackendCapabilities(backend=self.backend_type, reason="Browser CDP adapter is not connected.")
        if obs.app_type != "browser":
            return BackendCapabilities(backend=self.backend_type, reason=f"Active window is '{obs.app_type}', not a browser.")

        if at in (ActionType.OPEN_URL, ActionType.SCROLL):
            return BackendCapabilities(
                backend=self.backend_type,
                available=True,
                suitable=True,
                reliability=0.95,
                confidence=0.95,
                reason="Connected Browser CDP session ready.",
            )

        if obs.browser_observation is None:
            return BackendCapabilities(backend=self.backend_type, reason="No fresh BrowserObservation attached for DOM grounding.")

        target = str(req.action.params.get("target") or "").strip()
        if at == ActionType.TYPE_TEXT and not target:
            return BackendCapabilities(
                backend=self.backend_type,
                reason="TYPE_TEXT without a DOM target delegates to Keyboard/Mouse.",
            )

        el, ambiguous, sens_blocked, err = _match_element_in_observation(
            obs,
            target,
            source_backend=InteractionBackendType.BROWSER_DOM,
            control_type=req.action.params.get("control_type"),
            min_confidence=float(req.action.params.get("min_confidence", 0.6)),
        )
        if sens_blocked:
            return BackendCapabilities(backend=self.backend_type, sensitive_blocked=True, reason=err)
        if ambiguous:
            return BackendCapabilities(backend=self.backend_type, ambiguous=True, reason=err)
        if el is None:
            return BackendCapabilities(backend=self.backend_type, reason=err)

        node_id = el.backend_ref.get("backend_node_id")
        if not node_id:
            return BackendCapabilities(backend=self.backend_type, reason="Matched DOM element lacks backend_node_id.")

        ok_ref, ref_err = self.adapter.validate_element_reference(el.element_id, obs.browser_observation.observation_id)
        if not ok_ref:
            return BackendCapabilities(backend=self.backend_type, reason=ref_err)

        return BackendCapabilities(
            backend=self.backend_type,
            available=True,
            suitable=True,
            reliability=0.95,
            confidence=el.confidence,
            matched_element=el,
            reason="Grounded DOM node verified via connected CDP.",
        )

    async def execute(
        self,
        req: InteractionRequest,
        obs: UnifiedObservation,
        cap: BackendCapabilities,
    ) -> InteractionResult:
        assert self.adapter is not None
        at = req.action.action_type
        p = req.action.params
        try:
            if at == ActionType.OPEN_URL:
                res = await asyncio.wait_for(self.adapter.navigate_tab(str(p["url"])), timeout=req.timeout_sec)
                return InteractionResult(
                    ok=bool(res.get("ok")),
                    backend_used=self.backend_type,
                    status="completed" if res.get("ok") else "failed",
                    error=str(res.get("error", "")),
                    data=res,
                )
            if at == ActionType.SCROLL:
                clicks = int(p.get("clicks", -3))
                res = await asyncio.wait_for(self.adapter.scroll_page(delta_y=-clicks * 120), timeout=req.timeout_sec)
                return InteractionResult(ok=bool(res.get("ok")), backend_used=self.backend_type, data=res)

            el = cap.matched_element
            if el is None or el.is_sensitive:
                return InteractionResult(
                    ok=False,
                    backend_used=self.backend_type,
                    status="denied" if (el and el.is_sensitive) else "failed",
                    error="Missing or sensitive DOM element reference.",
                )
            node_id = int(el.backend_ref["backend_node_id"])
            if at == ActionType.CLICK_ELEMENT:
                res = await asyncio.wait_for(self.adapter.click_node(node_id), timeout=req.timeout_sec)
                return InteractionResult(
                    ok=bool(res.get("ok")),
                    backend_used=self.backend_type,
                    status="completed" if res.get("ok") else "failed",
                    error=str(res.get("error", "")),
                    data={**res, "element_id": el.element_id},
                )
            if at == ActionType.TYPE_TEXT:
                res = await asyncio.wait_for(
                    self.adapter.focus_and_type(node_id, str(p["text"]), press_enter=bool(p.get("submit", False))),
                    timeout=req.timeout_sec,
                )
                return InteractionResult(
                    ok=bool(res.get("ok")),
                    backend_used=self.backend_type,
                    status="completed" if res.get("ok") else "failed",
                    error=str(res.get("error", "")),
                    data={**res, "element_id": el.element_id},
                )
        except TimeoutError:
            return InteractionResult(
                ok=False,
                backend_used=self.backend_type,
                status="failed",
                failure_category=FailureCategory.TIMEOUT,
                non_idempotent_guarded=True,
                error=f"Browser DOM operation '{at.value}' timed out after {req.timeout_sec}s; aborted without blind replay.",
            )
        except Exception as exc:
            return InteractionResult(
                ok=False,
                backend_used=self.backend_type,
                status="failed",
                failure_category=FailureCategory.UNKNOWN_ERROR,
                error=f"Browser DOM execution failed: {exc}",
            )
        return InteractionResult(ok=False, backend_used=self.backend_type, status="failed", error="Unsupported DOM action.")


class WindowsUIAAdapter:
    """Thin adapter reusing Phase 1 UnifiedObservation (Windows UIA elements) and DesktopController."""

    backend_type = InteractionBackendType.WINDOWS_UIA

    def __init__(self, controller: DesktopController, vision: VisionEngine) -> None:
        self.controller = controller
        self.vision = vision

    async def probe(self, req: InteractionRequest, obs: UnifiedObservation) -> BackendCapabilities:
        if req.action.action_type != ActionType.CLICK_ELEMENT:
            return BackendCapabilities(backend=self.backend_type, reason="Windows UIA adapter handles grounded CLICK_ELEMENT.")
        if obs.window is None or obs.hwnd <= 0:
            return BackendCapabilities(backend=self.backend_type, reason="No valid active window/HWND in observation.")

        target = str(req.action.params.get("target") or "").strip()
        min_conf = float(req.action.params.get("min_confidence", 0.7))
        el, ambiguous, sens_blocked, err = _match_element_in_observation(
            obs,
            target,
            source_backend=InteractionBackendType.WINDOWS_UIA,
            control_type=req.action.params.get("control_type"),
            min_confidence=min_conf,
        )
        if sens_blocked:
            return BackendCapabilities(backend=self.backend_type, sensitive_blocked=True, reason=err)
        if ambiguous:
            return BackendCapabilities(backend=self.backend_type, ambiguous=True, reason=err)
        if el is None:
            return BackendCapabilities(backend=self.backend_type, reason=err)
        if not _has_clickable_bounds(el):
            return BackendCapabilities(backend=self.backend_type, reason=f"UIA element '{el.name}' has no clickable bounds.")

        return BackendCapabilities(
            backend=self.backend_type,
            available=True,
            suitable=True,
            reliability=0.88,
            confidence=el.confidence,
            matched_element=el,
            reason="Accessible Windows UIA control grounded with valid bounds.",
        )

    async def execute(
        self,
        req: InteractionRequest,
        obs: UnifiedObservation,
        cap: BackendCapabilities,
    ) -> InteractionResult:
        el = cap.matched_element
        if el is None or el.is_sensitive or not _has_clickable_bounds(el):
            return InteractionResult(
                ok=False,
                backend_used=self.backend_type,
                status="denied" if (el and el.is_sensitive) else "failed",
                error="Invalid or sensitive UIA element reference.",
            )
        x, y, w, h = el.bounds
        cx, cy = x + (w // 2), y + (h // 2)
        try:
            res = self.controller.click(cx, cy, "left", 1)
            return InteractionResult(
                ok=bool(res.get("ok")),
                backend_used=self.backend_type,
                status="completed" if res.get("ok") else "failed",
                error=str(res.get("error", "")),
                data={**res, "element_id": el.element_id, "center": [cx, cy], "hwnd": obs.hwnd},
            )
        except Exception as exc:
            return InteractionResult(
                ok=False,
                backend_used=self.backend_type,
                status="failed",
                failure_category=FailureCategory.UNKNOWN_ERROR,
                error=f"Windows UIA click failed: {exc}",
            )


class ComputerVisionAdapter:
    """Gated fallback adapter reusing VisionEngine detections ONLY when DOM/UIA are unavailable and fallback is allowed."""

    backend_type = InteractionBackendType.COMPUTER_VISION

    def __init__(self, controller: DesktopController, vision: VisionEngine) -> None:
        self.controller = controller
        self.vision = vision

    async def probe(self, req: InteractionRequest, obs: UnifiedObservation) -> BackendCapabilities:
        if req.action.action_type != ActionType.CLICK_ELEMENT:
            return BackendCapabilities(backend=self.backend_type, reason="Computer Vision adapter handles visual CLICK_ELEMENT.")
        if not req.allow_vision_fallback:
            return BackendCapabilities(backend=self.backend_type, reason="Vision fallback is disabled for this request.")
        if obs.window is None or obs.hwnd <= 0:
            return BackendCapabilities(backend=self.backend_type, reason="Valid window identity (HWND) is required for Vision.")

        target = str(req.action.params.get("target") or "").strip()
        el, ambiguous, sens_blocked, err = _match_element_in_observation(
            obs,
            target,
            source_backend=InteractionBackendType.COMPUTER_VISION,
            control_type=req.action.params.get("control_type"),
            min_confidence=0.55,
        )
        if sens_blocked:
            return BackendCapabilities(backend=self.backend_type, sensitive_blocked=True, reason=err)
        if ambiguous:
            return BackendCapabilities(backend=self.backend_type, ambiguous=True, reason=err)
        if el is None:
            return BackendCapabilities(backend=self.backend_type, reason=err)
        if not _has_clickable_bounds(el):
            return BackendCapabilities(backend=self.backend_type, reason=f"Visual element '{el.name}' has no valid bounds.")

        return BackendCapabilities(
            backend=self.backend_type,
            available=True,
            suitable=True,
            reliability=0.55,
            confidence=el.confidence,
            matched_element=el,
            reason="Fresh visual element grounded for gated Vision fallback.",
        )

    async def execute(
        self,
        req: InteractionRequest,
        obs: UnifiedObservation,
        cap: BackendCapabilities,
    ) -> InteractionResult:
        el = cap.matched_element
        if el is None or el.is_sensitive or not _has_clickable_bounds(el):
            return InteractionResult(
                ok=False,
                backend_used=self.backend_type,
                status="denied" if (el and el.is_sensitive) else "failed",
                error="Invalid or sensitive visual element reference.",
            )
        x, y, w, h = el.bounds
        cx, cy = x + (w // 2), y + (h // 2)
        try:
            res = self.controller.click(cx, cy, "left", 1)
            return InteractionResult(
                ok=bool(res.get("ok")),
                backend_used=self.backend_type,
                status="completed" if res.get("ok") else "failed",
                error=str(res.get("error", "")),
                data={**res, "element_id": el.element_id, "center": [cx, cy], "hwnd": obs.hwnd, "vision_fallback": True},
            )
        except Exception as exc:
            return InteractionResult(
                ok=False,
                backend_used=self.backend_type,
                status="failed",
                failure_category=FailureCategory.UNKNOWN_ERROR,
                error=f"Computer Vision click failed: {exc}",
            )


class KeyboardMouseAdapter:
    """Thin adapter reusing DesktopController for keyboard shortcuts, validated text input, and documented pointer actions."""

    backend_type = InteractionBackendType.KEYBOARD_MOUSE
    KEYBOARD_ACTIONS = frozenset({ActionType.TYPE_TEXT, ActionType.PRESS_KEY, ActionType.HOTKEY, ActionType.SCROLL, ActionType.FOCUS_WINDOW})
    POINTER_ACTIONS = frozenset({ActionType.CLICK, ActionType.RIGHT_CLICK, ActionType.DOUBLE_CLICK, ActionType.MOVE_MOUSE, ActionType.DRAG_DROP})

    def __init__(self, controller: DesktopController) -> None:
        self.controller = controller

    async def probe(self, req: InteractionRequest, obs: UnifiedObservation) -> BackendCapabilities:
        at = req.action.action_type
        p = req.action.params

        if at in self.KEYBOARD_ACTIONS:
            # Never allow blind keyboard typing when observation has an active sensitive/password field
            if at == ActionType.TYPE_TEXT and any(el.is_sensitive and el.visible for el in obs.elements):
                return BackendCapabilities(
                    backend=self.backend_type,
                    sensitive_blocked=True,
                    reason="Blocked automated keyboard input while a sensitive/password field is present.",
                )
            return BackendCapabilities(
                backend=self.backend_type,
                available=True,
                suitable=True,
                reliability=0.85,
                confidence=0.90,
                reason=f"Keyboard/window input ready for '{at.value}'.",
            )

        if at in self.POINTER_ACTIONS:
            # Reject arbitrary untrusted model coordinates unless explicitly grounded/documented
            if at in (ActionType.CLICK, ActionType.RIGHT_CLICK, ActionType.DOUBLE_CLICK):
                if "x" in p or "y" in p:
                    if not str(p.get("uia_unavailable_reason", "")).strip():
                        return BackendCapabilities(
                            backend=self.backend_type,
                            reason="Raw coordinate click rejected: requires documented 'uia_unavailable_reason'.",
                        )
            if obs.window is None or obs.hwnd <= 0:
                return BackendCapabilities(backend=self.backend_type, reason="Pointer action requires valid active window identity.")
            return BackendCapabilities(
                backend=self.backend_type,
                available=True,
                suitable=True,
                reliability=0.45,
                confidence=0.75,
                reason=f"Validated pointer input ready for '{at.value}'.",
            )

        return BackendCapabilities(backend=self.backend_type, reason=f"Action '{at.value}' not supported by Keyboard/Mouse.")

    async def execute(
        self,
        req: InteractionRequest,
        obs: UnifiedObservation,
        cap: BackendCapabilities,
    ) -> InteractionResult:
        at = req.action.action_type
        p = req.action.params
        try:
            if at == ActionType.TYPE_TEXT:
                res = self.controller.type_text(str(p["text"]))
            elif at == ActionType.PRESS_KEY:
                res = self.controller.press_key(str(p["key"]))
            elif at == ActionType.HOTKEY:
                res = self.controller.hotkey(list(p["keys"]))
            elif at == ActionType.SCROLL:
                res = self.controller.scroll(int(p.get("clicks", -3)))
            elif at == ActionType.FOCUS_WINDOW:
                res = self.controller.focus_window(str(p["title"]))
            elif at == ActionType.CLICK:
                res = self.controller.click(p.get("x"), p.get("y"), "left", 1)
            elif at == ActionType.RIGHT_CLICK:
                res = self.controller.click(p.get("x"), p.get("y"), "right", 1)
            elif at == ActionType.DOUBLE_CLICK:
                res = self.controller.click(p.get("x"), p.get("y"), "left", 2)
            elif at == ActionType.MOVE_MOUSE:
                res = self.controller.move_mouse(p["x"], p["y"])
            elif at == ActionType.DRAG_DROP:
                res = self.controller.drag_drop(p["start_x"], p["start_y"], p["end_x"], p["end_y"], p.get("duration", 0.3))
            else:
                return InteractionResult(ok=False, backend_used=self.backend_type, status="failed", error=f"Unsupported action '{at.value}'.")
            return InteractionResult(
                ok=bool(res.get("ok")),
                backend_used=self.backend_type,
                status="completed" if res.get("ok") else "failed",
                error=str(res.get("error", "")),
                data=res,
            )
        except Exception as exc:
            return InteractionResult(
                ok=False,
                backend_used=self.backend_type,
                status="failed",
                failure_category=FailureCategory.UNKNOWN_ERROR,
                error=f"Keyboard/Mouse execution failed: {exc}",
            )
