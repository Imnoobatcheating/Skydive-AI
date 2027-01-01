from __future__ import annotations
import ctypes
import os
import sys
import time
import uuid
from typing import Any, Optional
from .controller import DesktopController
from .schemas import DesktopChange, DesktopSnapshot, WindowInfo
from .vision import VisionEngine

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

APP_TYPE_MAP: dict[str, str] = {
    "notepad.exe": "editor",
    "code.exe": "editor",
    "chrome.exe": "browser",
    "msedge.exe": "browser",
    "firefox.exe": "browser",
    "calc.exe": "calculator",
    "calculatorapp.exe": "calculator",
    "mspaint.exe": "paint",
    "explorer.exe": "explorer",
    "powershell.exe": "terminal",
    "windowsterminal.exe": "terminal",
    "cmd.exe": "terminal",
    "electron.exe": "desktop_app",
}


def classify_app_type(process_name: str) -> str:
    return APP_TYPE_MAP.get((process_name or "").strip().lower(), "desktop_app")


def get_process_name(pid: int) -> str:
    """Safely query only the executable basename for a PID without inspecting args or env vars."""
    if sys.platform != "win32" or not pid or pid <= 0:
        return ""
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ""
        try:
            buf_len = ctypes.c_ulong(260)
            buf = ctypes.create_unicode_buffer(260)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                return os.path.basename(buf.value)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        pass
    return ""


def is_window_responsive(hwnd: int) -> bool:
    """Non-blocking Windows hung-window check. Never terminates or force-closes any process."""
    if sys.platform != "win32" or not hwnd:
        return True
    try:
        return not bool(ctypes.windll.user32.IsHungAppWindow(int(hwnd)))
    except Exception:
        return True


def is_valid_window_handle(hwnd: int) -> bool:
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        return bool(ctypes.windll.user32.IsWindow(int(hwnd)))
    except Exception:
        return False


class DesktopIntelligence:
    """Lightweight Windows desktop discovery, multi-window context, UI change detection, and responsiveness monitor."""

    CACHE_TTL_SEC = 1.0
    MAX_WINDOWS = 30
    MAX_CHANGE_HISTORY = 50

    def __init__(self, controller: DesktopController, vision: VisionEngine) -> None:
        self.controller = controller
        self.vision = vision
        self.last_snapshot: Optional[DesktopSnapshot] = None
        self.change_history: list[DesktopChange] = []
        self._last_uia_signature: tuple[int, int] = (0, 0)  # (hwnd, uia_count)

    def _enumerate_windows(self) -> tuple[list[WindowInfo], int]:
        if sys.platform != "win32":
            return [], 0
        windows: list[WindowInfo] = []
        minimized_count = 0
        try:
            import win32gui
            import win32process

            fg_hwnd = int(win32gui.GetForegroundWindow() or 0)

            def _cb(hwnd: int, _: Any) -> None:
                nonlocal minimized_count
                if len(windows) >= self.MAX_WINDOWS:
                    return
                if not win32gui.IsWindowVisible(hwnd):
                    return
                title = (win32gui.GetWindowText(hwnd) or "").strip()
                if not title:
                    return
                minimized = bool(win32gui.IsIconic(hwnd))
                if minimized:
                    minimized_count += 1
                try:
                    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                    w, h = max(0, right - left), max(0, bottom - top)
                except Exception:
                    left = top = w = h = 0
                try:
                    _, pid = win32process.GetWindowThreadProcessId(hwnd)
                except Exception:
                    pid = 0
                try:
                    cls = win32gui.GetClassName(hwnd) or ""
                except Exception:
                    cls = ""
                proc_name = get_process_name(int(pid))
                is_dlg = "#32770" in cls or any(
                    k in title.lower() for k in ("find", "replace", "save", "open", "confirm", "dialog")
                )
                windows.append(
                    WindowInfo(
                        hwnd=int(hwnd),
                        title=title[:160],
                        pid=int(pid),
                        process_name=proc_name,
                        app_type=classify_app_type(proc_name),
                        x=left,
                        y=top,
                        width=w,
                        height=h,
                        visible=True,
                        minimized=minimized,
                        is_foreground=(int(hwnd) == fg_hwnd),
                        responsive=is_window_responsive(int(hwnd)),
                        is_dialog=is_dlg,
                    )
                )

            win32gui.EnumWindows(_cb, None)
        except Exception:
            pass
        return windows, minimized_count

    def is_window_stale(self, hwnd: int, expected_pid: Optional[int] = None) -> bool:
        """Detect stale or closed window handles before acting."""
        if not hwnd or not is_valid_window_handle(hwnd):
            return True
        if self.last_snapshot:
            match = next((w for w in self.last_snapshot.visible_windows if w.hwnd == hwnd), None)
            if match is None:
                return True
            if expected_pid is not None and match.pid and match.pid != expected_pid:
                return True
        return False

    def invalidate_cache(self) -> None:
        self.last_snapshot = None

    @staticmethod
    def diff_snapshots(prev: Optional[DesktopSnapshot], curr: DesktopSnapshot) -> list[DesktopChange]:
        """Compute lightweight structured UI & window changes between two DesktopSnapshots."""
        if prev is None:
            return []
        changes: list[DesktopChange] = []
        now = curr.timestamp or time.time()

        prev_map = {w.hwnd: w for w in prev.visible_windows}
        curr_map = {w.hwnd: w for w in curr.visible_windows}

        # Windows opened / closed
        for hwnd, w in curr_map.items():
            if hwnd not in prev_map:
                changes.append(DesktopChange(change_type="window_opened", summary=f"Window opened: {w.title}", hwnd=hwnd, app_name=w.process_name, timestamp=now))
        for hwnd, w in prev_map.items():
            if hwnd not in curr_map:
                changes.append(DesktopChange(change_type="window_closed", summary=f"Window closed: {w.title}", hwnd=hwnd, app_name=w.process_name, timestamp=now))

        # Active window changed
        prev_fg = prev.active_window.hwnd if prev.active_window else 0
        curr_fg = curr.active_window.hwnd if curr.active_window else 0
        if curr_fg != prev_fg and curr.active_window:
            changes.append(
                DesktopChange(
                    change_type="active_window_changed",
                    summary=f"Active window changed to '{curr.active_window.title}'",
                    hwnd=curr_fg,
                    app_name=curr.active_window.process_name,
                    timestamp=now,
                )
            )
        elif curr.active_window and prev.active_window:
            pw, cw = prev.active_window, curr.active_window
            if (pw.x, pw.y, pw.width, pw.height) != (cw.x, cw.y, cw.width, cw.height):
                changes.append(
                    DesktopChange(
                        change_type="window_moved",
                        summary=f"Window geometry changed for '{cw.title}'",
                        hwnd=curr_fg,
                        app_name=cw.process_name,
                        timestamp=now,
                    )
                )

        # Unresponsive active app
        if curr.active_window and not curr.active_window.responsive:
            changes.append(
                DesktopChange(
                    change_type="app_unresponsive",
                    summary=f"Window '{curr.active_window.title}' is not responding",
                    hwnd=curr.active_window.hwnd,
                    app_name=curr.active_window.process_name,
                    timestamp=now,
                )
            )

        # Dialogs appeared / closed
        prev_dlgs = {d.hwnd for d in prev.active_dialogs}
        curr_dlgs = {d.hwnd for d in curr.active_dialogs}
        for d in curr.active_dialogs:
            if d.hwnd not in prev_dlgs:
                changes.append(DesktopChange(change_type="dialog_appeared", summary=f"Dialog appeared: {d.title}", hwnd=d.hwnd, app_name=d.process_name, timestamp=now))
        for d in prev.active_dialogs:
            if d.hwnd not in curr_dlgs:
                changes.append(DesktopChange(change_type="dialog_closed", summary=f"Dialog closed: {d.title}", hwnd=d.hwnd, app_name=d.process_name, timestamp=now))

        # Menus opened / closed
        prev_menus = set(prev.menus_open)
        curr_menus = set(curr.menus_open)
        if curr_menus - prev_menus:
            changes.append(DesktopChange(change_type="menu_opened", summary=f"Menu opened: {sorted(curr_menus - prev_menus)}", hwnd=curr_fg, app_name=curr.foreground_app, timestamp=now))
        if prev_menus - curr_menus:
            changes.append(DesktopChange(change_type="menu_closed", summary=f"Menu closed: {sorted(prev_menus - curr_menus)}", hwnd=curr_fg, app_name=curr.foreground_app, timestamp=now))

        # UIA control count delta on same window
        if curr_fg == prev_fg and prev.uia_controls_count != curr.uia_controls_count:
            changes.append(
                DesktopChange(
                    change_type="controls_changed",
                    summary=f"UIA controls changed ({prev.uia_controls_count} -> {curr.uia_controls_count})",
                    hwnd=curr_fg,
                    app_name=curr.foreground_app,
                    timestamp=now,
                )
            )

        return changes

    def observe(self, include_uia: bool = True, force: bool = False) -> DesktopSnapshot:
        """Capture a structured DesktopSnapshot with bounded short-lived caching (never triggers Moondream)."""
        now = time.time()
        if not force and self.last_snapshot and (now - self.last_snapshot.timestamp) < self.CACHE_TTL_SEC:
            return self.last_snapshot

        obs_id = f"desk-{uuid.uuid4().hex[:8]}"
        windows, minimized_count = self._enumerate_windows()
        active = next((w for w in windows if w.is_foreground), None)
        if active is None and windows:
            active = windows[0]

        same_app: list[WindowInfo] = []
        active_dialogs: list[WindowInfo] = []
        if active:
            for w in windows:
                same_proc = bool(active.process_name and w.process_name.lower() == active.process_name.lower()) or (
                    active.pid > 0 and w.pid == active.pid
                )
                if same_proc:
                    same_app.append(w)
                    if w.is_dialog:
                        active_dialogs.append(w)

        uia_count = 0
        menus_open: list[str] = []
        sources = ["window_api"]
        if include_uia and active and active.hwnd:
            sw, sh = self.vision.last_size if self.vision.last_size != (0, 0) else (1920, 1080)
            uia_els, menus_open, _ = self.vision.ground_uia_elements(active.hwnd, sw, sh, obs_id=obs_id)
            uia_count = len(uia_els)
            if uia_count > 0:
                sources.insert(0, "uia")

        snap = DesktopSnapshot(
            observation_id=obs_id,
            timestamp=now,
            active_window=active,
            foreground_app=(active.process_name or active.title) if active else "",
            visible_windows=windows,
            minimized_count=minimized_count,
            same_app_windows=same_app,
            active_dialogs=active_dialogs,
            uia_controls_count=uia_count,
            menus_open=menus_open,
            perception_sources=sources,
            confidence=0.95 if "uia" in sources else 0.85,
            changes=[],
        )
        changes = self.diff_snapshots(self.last_snapshot, snap)
        snap.changes = changes
        if changes:
            self.change_history = (changes + self.change_history)[: self.MAX_CHANGE_HISTORY]
        self.last_snapshot = snap
        return snap

    def get_status(self) -> dict[str, Any]:
        snap = self.last_snapshot or self.observe(include_uia=True, force=False)
        last_change = self.change_history[0].model_dump() if self.change_history else None
        return {
            "observation_id": snap.observation_id,
            "timestamp": snap.timestamp,
            "foreground_app": snap.foreground_app,
            "active_window": snap.active_window.model_dump() if snap.active_window else None,
            "visible_window_count": len(snap.visible_windows),
            "minimized_count": snap.minimized_count,
            "same_app_window_count": len(snap.same_app_windows),
            "active_dialog_count": len(snap.active_dialogs),
            "uia_controls_count": snap.uia_controls_count,
            "menus_open": snap.menus_open,
            "perception_sources": snap.perception_sources,
            "responsive": snap.active_window.responsive if snap.active_window else True,
            "confidence": snap.confidence,
            "last_change": last_change,
        }

    def build_planner_context(self, snap: Optional[DesktopSnapshot] = None) -> str:
        """Compact, sanitized desktop context string for Qwen planning (never exposes private contents)."""
        s = snap or self.observe(include_uia=False, force=False)
        act = s.active_window
        act_str = f"{act.title} ({act.process_name}, hwnd={act.hwnd}, type={act.app_type}, responsive={act.responsive})" if act else "None"
        win_titles = [f"{w.title} [{w.process_name}]" for w in s.visible_windows[:10]]
        return (
            f"Active window: {act_str}\n"
            f"Same-app windows: {len(s.same_app_windows)} | Open dialogs: {len(s.active_dialogs)} | Menus open: {s.menus_open}\n"
            f"Visible windows: {', '.join(win_titles)}"
        )
