from __future__ import annotations
import sys
import time
import uuid
from typing import Any, Optional
from .agent import APP_WINDOW_HINTS
from .controller import urls_equivalent
from .desktop_intelligence import DesktopIntelligence, is_valid_window_handle
from .schemas import (
    AppReuseDecision,
    BrowserPresence,
    DesktopChange,
    DesktopSnapshot,
    IntentType,
    ParsedIntent,
    WindowInfo,
    WorldStateSnapshot,
)
from .vision import VisionEngine

BROWSER_PROCESS_MAP: dict[str, str] = {
    "chrome.exe": "chrome",
    "msedge.exe": "edge",
    "firefox.exe": "firefox",
    "brave.exe": "brave",
}


class WorldStateManager:
    """Unified, freshness-validated desktop World State built directly on DesktopIntelligence and VisionEngine."""

    DEFAULT_MAX_AGE_SEC = 2.0

    def __init__(self, desktop_intel: DesktopIntelligence, vision: VisionEngine) -> None:
        self.desktop_intel = desktop_intel
        self.vision = vision
        self._last_snapshot: Optional[WorldStateSnapshot] = None
        self._last_desktop_snap: Optional[DesktopSnapshot] = None

    def mark_stale(self, reason: str = "") -> None:
        """Mark the cached snapshot stale and invalidate DesktopIntelligence cache after desktop/action changes."""
        if self._last_snapshot is not None:
            self._last_snapshot.stale = True
        self.desktop_intel.invalidate_cache()

    def _current_foreground_hwnd(self) -> int:
        if sys.platform != "win32":
            return 0
        try:
            active = self.desktop_intel.controller.get_active_window()
            return int((active or {}).get("hwnd", 0) or 0)
        except Exception:
            return 0

    def is_snapshot_fresh(
        self,
        snapshot: Optional[WorldStateSnapshot] = None,
        max_age_sec: Optional[float] = None,
        check_live_hwnd: bool = True,
    ) -> bool:
        """Validate snapshot freshness: checks stale flag, age, active HWND validity, and foreground window drift."""
        snap = snapshot or self._last_snapshot
        if snap is None or snap.stale:
            return False
        limit = self.DEFAULT_MAX_AGE_SEC if max_age_sec is None else float(max_age_sec)
        if (time.time() - float(snap.timestamp)) > limit:
            snap.stale = True
            return False
        if check_live_hwnd and snap.active_window and snap.active_window.hwnd > 0:
            fg = self._current_foreground_hwnd()
            if fg and fg != snap.active_window.hwnd:
                snap.stale = True
                return False
            if sys.platform == "win32" and not is_valid_window_handle(snap.active_window.hwnd):
                snap.stale = True
                return False
        return True

    def _build_browser_presence(self, desk: DesktopSnapshot, uia_refreshed_now: bool = False) -> BrowserPresence:
        browser_wins = [
            w for w in desk.visible_windows
            if w.app_type == "browser"
            or (w.process_name or "").lower() in BROWSER_PROCESS_MAP
            or "chrome" in (w.title or "").lower()
        ]
        if not browser_wins:
            return BrowserPresence(running=False)

        # Prefer foreground browser window, then first non-minimized browser window
        active_browser = (
            next((w for w in browser_wins if w.is_foreground), None)
            or next((w for w in browser_wins if not w.minimized), None)
            or browser_wins[0]
        )
        proc_low = (active_browser.process_name or "").lower()
        bname = BROWSER_PROCESS_MAP.get(proc_low, "chrome" if "chrome" in active_browser.title.lower() else "browser")

        active_url = ""
        url_verified = False
        tab_titles: list[str] = []

        # Only attach UIA URL & tabs when the active browser is foreground AND the UIA observation is fresh (never stale!)
        last_vis = self.vision.last_observation
        if active_browser.is_foreground and last_vis and (time.time() - float(last_vis.captured_at or 0.0)) <= self.DEFAULT_MAX_AGE_SEC:
            vis_hwnd = int((last_vis.active_window or {}).get("hwnd", 0) or 0)
            if vis_hwnd == active_browser.hwnd or vis_hwnd == 0:
                if last_vis.browser_url:
                    active_url = last_vis.browser_url
                    url_verified = True
                tab_titles = [
                    e.name for e in last_vis.elements
                    if e.source == "uia" and e.control_type == "TabItem" and e.name.strip()
                ][:20]
        elif uia_refreshed_now and active_browser.is_foreground and getattr(self.vision, "_last_browser_url", ""):
            active_url = self.vision._last_browser_url
            url_verified = True

        return BrowserPresence(
            running=True,
            browser_name=bname,
            window_count=len(browser_wins),
            active_window_hwnd=active_browser.hwnd,
            active_window_title=active_browser.title,
            active_url=active_url,
            url_verified=url_verified,
            visible_tab_titles=tab_titles,
        )

    def refresh_world_state(self, include_uia: bool = True) -> WorldStateSnapshot:
        """Force a fresh WorldStateSnapshot using existing DesktopIntelligence + VisionEngine."""
        desk = self.desktop_intel.observe(include_uia=include_uia, force=True)
        changes = DesktopIntelligence.diff_snapshots(self._last_desktop_snap, desk)
        # Filter out invalid/minimized split cleanly
        visible = [w for w in desk.visible_windows if not w.minimized]
        minimized = [w for w in desk.visible_windows if w.minimized]
        browser = self._build_browser_presence(desk, uia_refreshed_now=include_uia)

        confidence = desk.confidence
        if desk.active_window and not desk.active_window.responsive:
            confidence = min(confidence, 0.5)
        elif not desk.visible_windows:
            confidence = 0.0

        snap = WorldStateSnapshot(
            snapshot_id=f"ws-{uuid.uuid4().hex[:8]}",
            timestamp=desk.timestamp or time.time(),
            max_age_sec=self.DEFAULT_MAX_AGE_SEC,
            stale=False,
            active_window=desk.active_window,
            foreground_app=desk.foreground_app,
            visible_windows=visible,
            minimized_windows=minimized,
            minimized_count=max(desk.minimized_count, len(minimized)),
            dialogs=list(desk.active_dialogs),
            browser=browser,
            uia_controls_count=desk.uia_controls_count,
            uia_observation_id=desk.observation_id,
            perception_sources=list(desk.perception_sources),
            confidence=confidence,
            changes=changes,
        )
        self._last_desktop_snap = desk
        self._last_snapshot = snap
        return snap

    def get_current_world_state(
        self,
        include_uia: bool = True,
        max_age_sec: Optional[float] = None,
    ) -> WorldStateSnapshot:
        """Return a fresh WorldStateSnapshot; refreshes automatically if missing, stale, expired, or window drifted."""
        if self.is_snapshot_fresh(self._last_snapshot, max_age_sec=max_age_sec):
            return self._last_snapshot  # type: ignore[return-value]
        return self.refresh_world_state(include_uia=include_uia)

    def get_active_application(self) -> dict[str, Any]:
        snap = self.get_current_world_state(include_uia=False)
        aw = snap.active_window
        return {
            "snapshot_id": snap.snapshot_id,
            "foreground_app": snap.foreground_app,
            "title": aw.title if aw else "",
            "process_name": aw.process_name if aw else "",
            "pid": aw.pid if aw else 0,
            "hwnd": aw.hwnd if aw else 0,
            "app_type": aw.app_type if aw else "unknown",
            "responsive": aw.responsive if aw else True,
        }

    def get_visible_windows(self) -> list[WindowInfo]:
        snap = self.get_current_world_state(include_uia=False)
        return list(snap.visible_windows)

    def detect_world_changes(self) -> list[DesktopChange]:
        snap = self.refresh_world_state(include_uia=False)
        return list(snap.changes)

    @staticmethod
    def evaluate_app_reuse(intent: ParsedIntent, snapshot: WorldStateSnapshot) -> AppReuseDecision:
        """App Reuse Intelligence: decide whether to reuse an open window/tab or launch an application.

        Never closes user windows/tabs and never treats Chrome window existence as proof a page is loaded.
        """
        browser_intents = {IntentType.SEARCH_WEB, IntentType.FIND_CONTENT, IntentType.NAVIGATE}
        needs_browser = intent.intent_type in browser_intents or intent.target_application.lower() == "chrome"

        if needs_browser:
            b = snapshot.browser
            if not b.running:
                return AppReuseDecision(
                    decision="launch_app",
                    target_app="chrome",
                    reuse_existing=False,
                    needs_navigation=True,
                    already_on_target=False,
                    reason="No running Chrome window detected in World State; launch Chrome first.",
                )

            # Chrome is running -> check whether active tab ALREADY has verified target URL/content
            target_content = (intent.target_content or "").strip()
            if intent.intent_type == IntentType.NAVIGATE and target_content:
                if b.url_verified and urls_equivalent(target_content, b.active_url):
                    return AppReuseDecision(
                        decision="reuse_already_on_target",
                        target_app="chrome",
                        reuse_existing=True,
                        existing_hwnd=b.active_window_hwnd,
                        existing_title=b.active_window_title,
                        needs_navigation=False,
                        already_on_target=True,
                        reason=f"Chrome is already open at verified URL '{b.active_url}'; no duplicate navigation needed.",
                    )

            # Check if a requested platform (e.g. YouTube) + specific query is ALREADY open and verified
            platform_constraints = [c.split(":", 1)[1].lower() for c in intent.constraints if c.startswith("platform:")]
            if platform_constraints and target_content and b.url_verified:
                plat = platform_constraints[0]
                url_low = (b.active_url or "").lower()
                title_low = (b.active_window_title or "").lower()
                if plat in url_low and target_content.lower() in f"{url_low} {title_low}":
                    return AppReuseDecision(
                        decision="reuse_already_on_target",
                        target_app="chrome",
                        reuse_existing=True,
                        existing_hwnd=b.active_window_hwnd,
                        existing_title=b.active_window_title,
                        needs_navigation=False,
                        already_on_target=True,
                        reason=f"Existing Chrome tab is already on verified {plat} content matching '{target_content}'.",
                    )

            return AppReuseDecision(
                decision="reuse_navigate_or_interact",
                target_app="chrome",
                reuse_existing=True,
                existing_hwnd=b.active_window_hwnd,
                existing_title=b.active_window_title,
                needs_navigation=True,
                already_on_target=False,
                reason=f"Reuse existing Chrome window '{b.active_window_title}' without spawning a duplicate browser window.",
            )

        target_app = (intent.target_application or "").strip().lower()
        if target_app:
            hints = APP_WINDOW_HINTS.get(target_app, (target_app,))
            all_wins = list(snapshot.visible_windows) + list(snapshot.minimized_windows)
            match = next(
                (
                    w for w in all_wins
                    if any(h and (h in w.title.lower() or h in (w.process_name or "").lower()) for h in hints)
                ),
                None,
            )
            if match:
                return AppReuseDecision(
                    decision="reuse_navigate_or_interact",
                    target_app=target_app,
                    reuse_existing=True,
                    existing_hwnd=match.hwnd,
                    existing_title=match.title,
                    needs_navigation=False,
                    already_on_target=(intent.intent_type == IntentType.OPEN_APPLICATION),
                    reason=f"Reuse existing '{target_app}' window '{match.title}' (hwnd={match.hwnd}).",
                )
            return AppReuseDecision(
                decision="launch_app",
                target_app=target_app,
                reuse_existing=False,
                needs_navigation=False,
                already_on_target=False,
                reason=f"No running '{target_app}' window detected; launch via allowlisted OPEN_APP.",
            )

        return AppReuseDecision(
            decision="no_app_needed",
            reason="Intent does not require launching or switching to a specific application.",
        )
