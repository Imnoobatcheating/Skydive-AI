from __future__ import annotations
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

ALLOWED_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "mspaint": "mspaint.exe",
    "chrome": "chrome.exe",
}

APP_ALIASES: dict[str, str] = {
    "notepad": "notepad",
    "notepad.exe": "notepad",
    "calc": "calc",
    "calc.exe": "calc",
    "calculator": "calc",
    "mspaint": "mspaint",
    "mspaint.exe": "mspaint",
    "paint": "mspaint",
    "chrome": "chrome",
    "chrome.exe": "chrome",
    "google chrome": "chrome",
    "google-chrome": "chrome",
}

ALLOWED_URL_SCHEMES = {"http", "https"}


def normalize_allowed_app(app_name: Any) -> str | None:
    """Resolve an application name/alias via the dynamic AppDiscoveryRegistry. Rejects paths, blocked tools, and unknown apps."""
    from .app_discovery import get_app_registry

    res = get_app_registry().resolve(app_name)
    return res.app.app_id if res.ok and res.app is not None else None


def validate_safe_url(url: Any) -> tuple[bool, str]:
    """Allow only clean http/https URLs with a valid hostname; reject javascript:, file:, data:, etc."""
    if not isinstance(url, str) or not url.strip():
        return False, "Missing or empty URL."
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\t", " ")):
        return False, "URL must not contain whitespace or control characters."
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_URL_SCHEMES:
        return False, f"Unsupported URL scheme '{scheme or 'none'}' (only http and https are allowed)."
    if not parsed.netloc or "." not in parsed.netloc and parsed.hostname not in ("localhost", "127.0.0.1"):
        return False, f"Invalid URL host in '{cleaned}'."
    return True, cleaned


def normalize_url(url: str) -> dict[str, str]:
    """Normalize a requested or Chrome-omnibox URL (handling omitted scheme, www., default ports, trailing slash)."""
    raw = (url or "").strip()
    if not raw:
        return {"raw": "", "host": "", "domain": "", "path": "", "query": "", "canonical": ""}
    candidate = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    port = parsed.port
    if port and not ((parsed.scheme == "http" and port == 80) or (parsed.scheme == "https" and port == 443)):
        host_with_port = f"{host}:{port}"
    else:
        host_with_port = host
    path = (parsed.path or "").rstrip("/")
    query = parsed.query or ""
    parts = host.split(".")
    domain = ".".join(parts[-2:]) if len(parts) >= 2 and not host.replace(".", "").isdigit() else host
    canonical = f"{host_with_port}{path}" + (f"?{query}" if query else "")
    return {
        "raw": raw,
        "host": host_with_port,
        "domain": domain,
        "path": path,
        "query": query,
        "canonical": canonical,
    }


def urls_equivalent(url_a: str, url_b: str) -> bool:
    """Return True when two URLs refer to the exact same normalized destination (scheme/www/trailing-slash insensitive)."""
    na = normalize_url(url_a)
    nb = normalize_url(url_b)
    return bool(na["canonical"] and na["canonical"] == nb["canonical"])


def compare_browser_urls(
    requested: str,
    observed: str,
    before_url: str = "",
    allow_redirect: bool = False,
) -> tuple[bool, str, str]:
    """Compare observed Chrome address-bar URL against requested URL, handling normalization and safe redirects."""
    req = normalize_url(requested)
    obs = normalize_url(observed)
    if not obs["canonical"]:
        return False, "unreadable", "Chrome address bar URL could not be read via UIA."
    if not req["canonical"]:
        return False, "invalid_target", "Requested URL is empty or invalid."

    # 1. Exact canonical match (handles http/https, www., trailing slash)
    if obs["canonical"] == req["canonical"]:
        return True, "exact", f"Observed URL '{observed}' matches requested '{requested}'."

    # 2. Same host + requested path prefix (e.g. query params or sub-route appended by server)
    if obs["host"] == req["host"] and (not req["path"] or obs["path"].startswith(req["path"])):
        return True, "redirect_same_host", f"Observed URL '{observed}' redirected cleanly on '{obs['host']}'."

    # 3. If Chrome stayed on the exact previous URL, navigation did not take effect
    prev = normalize_url(before_url)
    if prev["canonical"] and obs["canonical"] == prev["canonical"]:
        return False, "unchanged", f"Chrome remained on previous URL '{before_url}' instead of '{requested}'."

    # 4. Safe same-domain redirect ONLY after an actual navigation attempt (never before navigating!)
    if allow_redirect and req["domain"] and obs["domain"] == req["domain"]:
        if not prev["canonical"] or obs["canonical"] != prev["canonical"]:
            return True, "redirect_same_domain", f"Observed redirect to '{observed}' on domain '{obs['domain']}'."

    return False, "mismatch", f"Chrome URL '{observed}' did not match requested '{requested}'."


def resolve_chrome_executable() -> Optional[str]:
    """Resolve Google Chrome strictly from trusted Windows install paths or App Paths registry."""
    if sys.platform != "win32":
        return None
    trusted_paths = [
        Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.getenv("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.getenv("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for p in trusted_paths:
        if p.is_file():
            return str(p)
    try:
        import winreg

        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe") as key:
                    val, _ = winreg.QueryValueEx(key, "")
                    if isinstance(val, str) and val.lower().endswith("chrome.exe") and Path(val).is_file():
                        return val
            except OSError:
                continue
    except Exception:
        pass
    return None


class DesktopController:
    """Validated Windows desktop automation controller."""

    def __init__(self) -> None:
        self._pyautogui = None

    def is_chrome_running(self) -> Optional[dict[str, Any]]:
        """Check whether a visible Google Chrome window is already open."""
        for w in self.list_windows():
            if "google chrome" in w["title"].lower() or w["title"].lower().endswith("- chrome"):
                return w
        return None

    def open_app(self, app_name: str) -> dict[str, Any]:
        from .app_discovery import get_app_registry

        registry = get_app_registry()
        res = registry.resolve(app_name)
        if not res.ok or res.app is None:
            return {
                "ok": False,
                "stage": "execution",
                "ambiguous": res.status == "ambiguous",
                "candidates": [c.display_name for c in res.candidates] if res.status == "ambiguous" else [],
                "error": res.error or f"Unsupported application '{app_name}'.",
            }

        app = res.app
        canonical = app.app_id

        if canonical == "chrome":
            existing = self.is_chrome_running()
            if existing:
                foc = self.focus_window(existing["title"])
                return {
                    "ok": True,
                    "app": "chrome",
                    "display_name": app.display_name,
                    "exe": "chrome.exe",
                    "already_running": True,
                    "focused": bool(foc.get("ok")),
                    "window": existing,
                }
            chrome_exe = resolve_chrome_executable()
            if not chrome_exe:
                return {
                    "ok": False,
                    "stage": "execution",
                    "error": "Google Chrome was not found in trusted Windows installation paths.",
                }
            try:
                proc = subprocess.Popen([chrome_exe])
                time.sleep(1.0)
                return {
                    "ok": True,
                    "app": "chrome",
                    "display_name": app.display_name,
                    "exe": chrome_exe,
                    "pid": proc.pid,
                    "already_running": False,
                }
            except Exception as exc:
                return {"ok": False, "stage": "execution", "error": str(exc)}

        # Re-verify target immediately before launch (catches post-plan uninstall or broken shortcut)
        ok_verify, verify_err = registry.verify_before_launch(app)
        if not ok_verify:
            registry.refresh()
            retry = registry.resolve(app_name, allow_refresh=False)
            if retry.ok and retry.app is not None:
                ok_verify, verify_err = registry.verify_before_launch(retry.app)
                if ok_verify:
                    app = retry.app
                    canonical = app.app_id
        if not ok_verify:
            return {
                "ok": False,
                "stage": "execution",
                "error": verify_err or f"Application '{app.display_name}' is no longer installed or launchable.",
            }

        try:
            if app.launch_kind == "uwp":
                cmd = ["explorer.exe", f"shell:AppsFolder\\{app.target}"]
                proc = subprocess.Popen(cmd, shell=False)
            else:
                cmd = [app.target, *app.args]
                cwd = app.working_dir if (app.working_dir and Path(app.working_dir).is_dir()) else None
                proc = subprocess.Popen(cmd, shell=False, cwd=cwd)
            time.sleep(0.8)
            return {
                "ok": True,
                "app": canonical,
                "display_name": app.display_name,
                "exe": app.target,
                "source": app.source,
                "pid": proc.pid,
            }
        except Exception as exc:
            return {"ok": False, "stage": "execution", "error": str(exc)}

    def open_url(self, url: str) -> dict[str, Any]:
        """Safely navigate Google Chrome to a validated http/https URL."""
        ok, res_or_err = validate_safe_url(url)
        if not ok:
            return {"ok": False, "stage": "validation", "error": res_or_err}
        chrome_exe = resolve_chrome_executable()
        if not chrome_exe:
            return {
                "ok": False,
                "stage": "execution",
                "error": "Google Chrome was not found in trusted Windows installation paths.",
            }
        try:
            proc = subprocess.Popen([chrome_exe, res_or_err])
            time.sleep(1.2)
            existing = self.is_chrome_running()
            if existing:
                self.focus_window(existing["title"])
            return {"ok": True, "app": "chrome", "url": res_or_err, "pid": proc.pid}
        except Exception as exc:
            return {"ok": False, "stage": "execution", "error": str(exc)}

    def _pg(self):
        if self._pyautogui is None:
            import pyautogui
            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.05
            self._pyautogui = pyautogui
        return self._pyautogui

    def get_active_window(self) -> dict[str, Any]:
        if sys.platform != "win32":
            return {"title": "Non-Windows", "hwnd": 0}
        try:
            import win32gui
            hwnd = win32gui.GetForegroundWindow()
            title = win32gui.GetWindowText(hwnd) if hwnd else ""
            return {"title": title or "Desktop", "hwnd": int(hwnd)}
        except Exception:
            return {"title": "Unknown", "hwnd": 0}

    def list_windows(self) -> list[dict[str, Any]]:
        if sys.platform != "win32":
            return []
        windows: list[dict[str, Any]] = []
        try:
            import win32gui

            def _enum_cb(hwnd, _):
                if win32gui.IsWindowVisible(hwnd):
                    title = win32gui.GetWindowText(hwnd).strip()
                    if title:
                        windows.append({"hwnd": int(hwnd), "title": title})

            win32gui.EnumWindows(_enum_cb, None)
        except Exception:
            pass
        return windows

    def focus_window(self, title_contains: str) -> dict[str, Any]:
        needle = title_contains.lower().strip()
        if not needle:
            return {"ok": False, "error": "Window title is required."}
        for w in self.list_windows():
            if needle in w["title"].lower():
                try:
                    import win32gui
                    win32gui.SetForegroundWindow(w["hwnd"])
                    return {"ok": True, "window": w}
                except Exception as exc:
                    return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": f"No visible window matching '{title_contains}'."}

    def move_mouse(self, x: int, y: int) -> dict[str, Any]:
        pg = self._pg()
        pg.moveTo(int(x), int(y), duration=0.15)
        return {"ok": True, "x": int(x), "y": int(y)}

    def click(self, x: int | None = None, y: int | None = None, button: str = "left", clicks: int = 1) -> dict[str, Any]:
        pg = self._pg()
        if x is not None and y is not None:
            pg.click(int(x), int(y), clicks=int(clicks), button=button)
        else:
            pg.click(clicks=int(clicks), button=button)
        return {"ok": True, "x": x, "y": y, "button": button, "clicks": clicks}

    def type_text(self, text: str) -> dict[str, Any]:
        pg = self._pg()
        pg.write(str(text), interval=0.02)
        return {"ok": True, "length": len(str(text))}

    def press_key(self, key: str) -> dict[str, Any]:
        pg = self._pg()
        pg.press(str(key))
        return {"ok": True, "key": str(key)}

    def hotkey(self, keys: list[str]) -> dict[str, Any]:
        pg = self._pg()
        pg.hotkey(*[str(k) for k in keys])
        return {"ok": True, "keys": keys}

    def scroll(self, clicks: int) -> dict[str, Any]:
        pg = self._pg()
        pg.scroll(int(clicks))
        return {"ok": True, "clicks": int(clicks)}

    def drag_drop(self, start_x: int, start_y: int, end_x: int, end_y: int, duration: float = 0.3) -> dict[str, Any]:
        pg = self._pg()
        pg.moveTo(int(start_x), int(start_y))
        pg.dragTo(int(end_x), int(end_y), duration=float(duration), button="left")
        return {"ok": True, "from": [start_x, start_y], "to": [end_x, end_y]}

    def wait(self, seconds: float = 1.0) -> dict[str, Any]:
        clamped = max(0.0, min(float(seconds), 10.0))
        time.sleep(clamped)
        return {"ok": True, "seconds": clamped}
