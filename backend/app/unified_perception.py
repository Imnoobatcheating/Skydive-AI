from __future__ import annotations

import sys
import time
import uuid
from typing import Optional

from .app_discovery import get_app_registry
from .browser_perception import HybridBrowserPerception
from .desktop_intelligence import DesktopIntelligence, is_valid_window_handle
from .interaction_contracts import (
    InteractionBackendType,
    UnifiedObservation,
    UnifiedUIElement,
    unified_element_from_browser,
    unified_element_from_ui,
)
from .schemas import AppSettings, DesktopSnapshot, VisualObservation, WindowInfo
from .vision import VisionEngine


def _resolve_app_id_for_window(window: Optional[WindowInfo]) -> str:
    """Resolve a stable app_id from a WindowInfo's process_name or title without triggering a full disk scan."""
    if window is None:
        return ""
    proc = (window.process_name or "").strip()
    if proc:
        res = get_app_registry().resolve(proc, allow_refresh=False)
        if res.ok and res.app is not None:
            return res.app.app_id
        return proc.lower().removesuffix(".exe")
    return ""


class UnifiedPerceptionService:
    """Unified UI Perception layer composing existing DesktopIntelligence, HybridBrowserPerception, and VisionEngine.

    Does not duplicate or replace frozen Phase 0-4 perception modules; normalizes their outputs into a single
    freshness-validated, window-bound, sensitive-field-protected UnifiedObservation.
    """

    DEFAULT_MAX_AGE_SEC = 2.5

    def __init__(
        self,
        desktop_intel: DesktopIntelligence,
        vision: VisionEngine,
        browser_perception: Optional[HybridBrowserPerception] = None,
        *,
        max_age_sec: float = DEFAULT_MAX_AGE_SEC,
    ) -> None:
        self.desktop_intel = desktop_intel
        self.vision = vision
        self.browser_perception = browser_perception
        self.default_max_age_sec = float(max_age_sec)
        self.last_observation: Optional[UnifiedObservation] = None

    def mark_stale(self) -> None:
        """Invalidate cached unified observation and underlying DesktopIntelligence cache."""
        if self.last_observation is not None:
            self.last_observation.stale = True
        self.desktop_intel.invalidate_cache()

    def _current_foreground_hwnd(self) -> int:
        if sys.platform != "win32":
            return 0
        try:
            active = self.desktop_intel.controller.get_active_window()
            return int((active or {}).get("hwnd", 0) or 0)
        except Exception:
            return 0

    def is_fresh(
        self,
        obs: Optional[UnifiedObservation] = None,
        *,
        max_age_sec: Optional[float] = None,
        check_live_hwnd: bool = True,
    ) -> bool:
        """Verify observation freshness: checks stale flag, TTL age, live HWND validity, and foreground window drift."""
        target = obs or self.last_observation
        if target is None or target.stale:
            return False
        limit = target.max_age_sec if max_age_sec is None else float(max_age_sec)
        if (time.time() - float(target.timestamp)) > limit:
            target.stale = True
            return False

        if check_live_hwnd and target.window is not None and target.window.hwnd > 0:
            if sys.platform == "win32" and not is_valid_window_handle(target.window.hwnd):
                target.stale = True
                return False
            fg = self._current_foreground_hwnd()
            if fg and fg != target.window.hwnd:
                target.stale = True
                return False
        return True

    def validate_element_reference(
        self,
        element: UnifiedUIElement,
        obs: Optional[UnifiedObservation] = None,
        *,
        check_live_hwnd: bool = True,
    ) -> tuple[bool, str]:
        """Reject interactions targeting stale observations, mismatched element refs, or sensitive/password fields."""
        target_obs = obs or self.last_observation
        if target_obs is None:
            return False, "No active unified observation; fresh observation is required."
        if not self.is_fresh(target_obs, check_live_hwnd=check_live_hwnd):
            return False, f"Stale observation '{target_obs.observation_id}'; fresh observation is required before acting."
        if element.observation_id != target_obs.observation_id:
            return (
                False,
                f"Stale element reference '{element.element_id}' belongs to '{element.observation_id}', "
                f"not current observation '{target_obs.observation_id}'.",
            )
        if element.is_sensitive:
            return False, f"Blocked automated access to sensitive/password field '{element.element_id}'."
        return True, ""

    async def observe(
        self,
        settings: Optional[AppSettings] = None,
        *,
        allow_vision_fallback: bool = False,
        include_uia: bool = True,
        force_refresh: bool = False,
    ) -> UnifiedObservation:
        """Collect a fresh UnifiedObservation choosing the best available perception source for the active window."""
        if not force_refresh and self.last_observation is not None and self.is_fresh(self.last_observation):
            return self.last_observation

        now = time.time()
        obs_id = f"uobs-{uuid.uuid4().hex[:8]}"
        desk: DesktopSnapshot = self.desktop_intel.observe(include_uia=False, force=True)
        active_win = desk.active_window
        app_id = _resolve_app_id_for_window(active_win)
        warnings: list[str] = []

        if active_win is not None and not active_win.responsive:
            warnings.append(f"Active window '{active_win.title}' (hwnd={active_win.hwnd}) is not responding.")

        # 1. Browser DOM/CDP when active window is a browser and CDP is connected
        if (
            active_win is not None
            and active_win.app_type == "browser"
            and self.browser_perception is not None
            and self.browser_perception.adapter.is_connected
        ):
            eff_settings = settings or AppSettings()
            b_obs = await self.browser_perception.observe(
                eff_settings,
                allow_vision_fallback=allow_vision_fallback,
            )
            unified_els = [unified_element_from_browser(el, obs_id) for el in b_obs.elements]
            redacted = sum(1 for e in unified_els if e.is_sensitive)
            src = (
                InteractionBackendType.BROWSER_DOM
                if b_obs.source in ("cdp", "hybrid")
                else InteractionBackendType.COMPUTER_VISION
                if b_obs.source == "vision"
                else InteractionBackendType.WINDOWS_UIA
            )
            result = UnifiedObservation(
                observation_id=obs_id,
                app_id=app_id or b_obs.browser,
                window=active_win,
                page_url=b_obs.page_url,
                url_verified=b_obs.url_verified,
                elements=unified_els,
                visible_windows=list(desk.visible_windows),
                timestamp=now,
                max_age_sec=self.default_max_age_sec,
                stale=False,
                confidence=b_obs.confidence or 0.92,
                source_backend=src,
                warnings=warnings + list(b_obs.warnings),
                sensitive_elements_redacted=redacted,
                browser_observation=b_obs,
                desktop_snapshot=desk,
            )
            self.last_observation = result
            return result

        # 2. Windows UI Automation (and optional vision fallback if UIA yields no interactive elements)
        vis_obs: Optional[VisualObservation] = None
        unified_els: list[UnifiedUIElement] = []
        source_backend = InteractionBackendType.WINDOWS_UIA
        confidence = desk.confidence

        if include_uia:
            vis_obs = self.vision.observe_desktop(self.desktop_intel.controller, include_ocr=False)
            unified_els = [unified_element_from_ui(el, obs_id) for el in vis_obs.elements]
            if vis_obs.elements:
                confidence = max(0.85, sum(e.confidence for e in vis_obs.elements) / len(vis_obs.elements))
            elif allow_vision_fallback and settings is not None and self.browser_perception is not None:
                # On-demand vision fallback ONLY when explicitly allowed and UIA has no controls
                try:
                    shot = self.vision.capture_screenshot()
                    enriched = await self.vision.analyze_with_vision_model(
                        self.browser_perception.providers, vis_obs, shot["image_base64"]
                    )
                    unified_els = [unified_element_from_ui(el, obs_id) for el in enriched.elements]
                    source_backend = InteractionBackendType.COMPUTER_VISION
                    confidence = 0.65 if unified_els else 0.4
                except Exception as exc:
                    warnings.append(f"Vision fallback failed: {exc}")

        redacted = sum(1 for e in unified_els if e.is_sensitive)
        page_url = vis_obs.browser_url if vis_obs is not None else ""
        result = UnifiedObservation(
            observation_id=obs_id,
            app_id=app_id,
            window=active_win,
            page_url=page_url,
            url_verified=bool(page_url),
            elements=unified_els,
            visible_windows=list(desk.visible_windows),
            timestamp=now,
            max_age_sec=self.default_max_age_sec,
            stale=False,
            confidence=round(min(1.0, max(0.0, confidence)), 3),
            source_backend=source_backend,
            warnings=warnings,
            sensitive_elements_redacted=redacted,
            desktop_snapshot=desk,
        )
        self.last_observation = result
        return result
