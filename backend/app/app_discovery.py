from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shlex
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

# Executables that open_app must NEVER discover or launch (shells, script hosts, admin/system tools).
BLOCKED_EXECUTABLES: frozenset[str] = frozenset(
    {
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "wscript",
        "wscript.exe",
        "cscript",
        "cscript.exe",
        "mshta",
        "mshta.exe",
        "regedit",
        "regedit.exe",
        "reg",
        "reg.exe",
        "rundll32",
        "rundll32.exe",
        "msiexec",
        "msiexec.exe",
        "schtasks",
        "schtasks.exe",
        "net",
        "net.exe",
        "netsh",
        "netsh.exe",
        "sc",
        "sc.exe",
        "wmic",
        "wmic.exe",
        "certutil",
        "certutil.exe",
        "bitsadmin",
        "bitsadmin.exe",
        "bash",
        "bash.exe",
        "wsl",
        "wsl.exe",
        "conhost",
        "conhost.exe",
        "taskkill",
        "taskkill.exe",
        "format",
        "format.com",
        "diskpart",
        "diskpart.exe",
        "bcdedit",
        "bcdedit.exe",
        "shutdown",
        "shutdown.exe",
        "runas",
        "runas.exe",
        "control",
        "control.exe",
    }
)

# Only real Windows executable binaries are allowed as file launch targets.
ALLOWED_TARGET_EXTENSIONS: frozenset[str] = frozenset({".exe"})

# Shell metacharacters forbidden in user/LLM queries and shortcut arguments.
_UNSAFE_QUERY_RE = re.compile(r'[\\/:*?"<>|;&`$\r\n\x00]')
_UNSAFE_ARG_META_RE = re.compile(r'[&|;`\r\n\x00<>]|\$\(')
_UNSAFE_ARG_TOKENS: frozenset[str] = frozenset(
    {
        "/c",
        "/k",
        "-c",
        "-command",
        "-enc",
        "-encodedcommand",
        "-ep",
        "-executionpolicy",
        "bypass",
        "iex",
        "invoke-expression",
        "downloadstring",
        "cmd.exe",
        "powershell.exe",
        "powershell",
        "pwsh.exe",
        "mshta",
        "wscript",
        "cscript",
    }
)
_UNINSTALLER_NAME_RE = re.compile(r"^(?:uninstall|remove|gỡ\s+cài\s+đặt)\b|unins\d+", re.IGNORECASE)
_AUMID_RE = re.compile(r"^[A-Za-z0-9._-]+![A-Za-z0-9._-]+$")

# Friendly aliases added ONLY when a matching app is actually discovered.
COMMON_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "visual studio code": ("vs code", "vscode", "code"),
    "google chrome": ("chrome", "chrome.exe", "google chrome", "google-chrome"),
    "microsoft edge": ("edge", "msedge", "microsoft edge"),
    "mozilla firefox": ("firefox",),
    "notepad": ("notepad", "notepad.exe"),
    "calculator": ("calc", "calc.exe", "calculator", "máy tính"),
    "paint": ("mspaint", "mspaint.exe", "paint"),
    "windows terminal": ("terminal", "wt"),
}

ResolutionStatus = Literal["found", "not_found", "ambiguous", "blocked"]


@dataclass(frozen=True)
class DiscoveredApp:
    app_id: str
    display_name: str
    aliases: tuple[str, ...]
    source: str
    launch_kind: Literal["executable", "uwp"]
    target: str
    args: tuple[str, ...] = ()
    working_dir: str = ""
    shortcut_path: str = ""


@dataclass
class AppResolutionResult:
    status: ResolutionStatus
    app: Optional[DiscoveredApp] = None
    candidates: list[DiscoveredApp] = field(default_factory=list)
    query: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "found" and self.app is not None


def _norm_key(text: str) -> str:
    """Normalize display name / alias for case-insensitive lookup while preserving Unicode letters."""
    return " ".join(unicodedata.normalize("NFC", text or "").strip().lower().split())


def _slugify(text: str) -> str:
    norm = _norm_key(text)
    slug = re.sub(r"[^\w]+", "-", norm, flags=re.UNICODE).strip("-")
    return slug or "app"


def _canonical_target_key(launch_kind: str, target: str, args: tuple[str, ...]) -> tuple[str, str, tuple[str, ...]]:
    norm_target = os.path.normcase(os.path.normpath(target)) if launch_kind == "executable" else target.lower()
    return (launch_kind, norm_target, tuple(a.lower() for a in args))


def is_blocked_executable(name_or_path: str) -> bool:
    """Return True if the executable basename or stem is on the blocked security list."""
    raw = (name_or_path or "").strip().strip('"').strip("'")
    if not raw:
        return True
    base = Path(raw).name.lower()
    stem = Path(raw).stem.lower()
    return base in BLOCKED_EXECUTABLES or stem in BLOCKED_EXECUTABLES


def validate_shortcut_args(raw_args: str) -> tuple[bool, tuple[str, ...]]:
    """Parse and validate shortcut arguments; reject any shell metacharacters or script-execution flags."""
    cleaned = (raw_args or "").strip()
    if not cleaned:
        return True, ()
    if _UNSAFE_ARG_META_RE.search(cleaned):
        return False, ()
    try:
        tokens = shlex.split(cleaned, posix=False)
    except ValueError:
        return False, ()
    safe_tokens: list[str] = []
    for tok in tokens:
        unquoted = tok.strip('"').strip("'")
        low = unquoted.lower()
        if low in _UNSAFE_ARG_TOKENS or _UNSAFE_ARG_META_RE.search(unquoted):
            return False, ()
        # Reject tokens embedding suspicious executable calls (e.g. "cmd.exe /c ...")
        if any(bad in low for bad in ("powershell", "cmd.exe", "mshta", "invoke-expression", "downloadstring")):
            return False, ()
        safe_tokens.append(unquoted)
    return True, tuple(safe_tokens)


def validate_executable_target(
    target: str,
    raw_args: str = "",
    *,
    require_exists: bool = True,
) -> tuple[bool, str, tuple[str, ...], str]:
    """Validate an executable launch target and optional shortcut arguments.

    Returns (ok, normalized_target, parsed_args, reason).
    """
    cleaned = os.path.expandvars((target or "").strip().strip('"').strip("'"))
    if not cleaned:
        return False, "", (), "Empty executable target."
    p = Path(cleaned)
    if p.suffix.lower() not in ALLOWED_TARGET_EXTENSIONS:
        return False, "", (), f"Disallowed target extension '{p.suffix or 'none'}' (only .exe is permitted)."
    if is_blocked_executable(cleaned):
        return False, "", (), f"Blocked system/shell executable '{p.name}'."
    if _UNINSTALLER_NAME_RE.search(p.stem):
        return False, "", (), f"Uninstaller executable '{p.name}' is not launchable."
    if require_exists:
        if not p.is_absolute() or not p.is_file():
            return False, "", (), f"Executable target does not exist: '{cleaned}'."
    ok_args, parsed_args = validate_shortcut_args(raw_args)
    if not ok_args:
        return False, "", (), f"Shortcut arguments failed security validation for '{p.name}'."
    return True, str(p), parsed_args, ""


def _resolve_indirect_string(value: str) -> str:
    """Resolve Windows @ms-resource / @{pkg?ms-resource://...} display names via SHLoadIndirectString."""
    if not value or not value.startswith("@"):
        return value
    if sys.platform != "win32":
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        hr = ctypes.windll.shlwapi.SHLoadIndirectString(value, buf, len(buf), None)
        if hr == 0 and buf.value.strip():
            return buf.value.strip()
    except Exception:
        pass
    return ""


def _build_aliases(display_name: str, target: str, extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    aliases: set[str] = set()
    dn = _norm_key(display_name)
    if dn:
        aliases.add(dn)
        for known_name, friendly in COMMON_APP_ALIASES.items():
            if dn == known_name or known_name in dn:
                aliases.update(_norm_key(a) for a in friendly)
    if target and not _AUMID_RE.match(target):
        p = Path(target)
        stem = _norm_key(p.stem)
        name = _norm_key(p.name)
        if stem and not is_blocked_executable(stem):
            aliases.add(stem)
        if name and not is_blocked_executable(name):
            aliases.add(name)
        for known_name, friendly in COMMON_APP_ALIASES.items():
            if stem in friendly or name in friendly:
                aliases.add(known_name)
                aliases.update(_norm_key(a) for a in friendly)
    for ex in extra:
        nx = _norm_key(ex)
        if nx:
            aliases.add(nx)
    aliases.discard("")
    return tuple(sorted(aliases))


def _resolve_lnk_shortcut(lnk_path: Path) -> Optional[tuple[str, str, str]]:
    """Read (target_path, arguments, working_dir) from a Windows .lnk file without spawning shells."""
    if sys.platform != "win32":
        return None
    try:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        try:
            shell = win32com.client.Dispatch("WScript.Shell")
            shortcut = shell.CreateShortcut(str(lnk_path))
            target = str(getattr(shortcut, "TargetPath", "") or "").strip()
            args = str(getattr(shortcut, "Arguments", "") or "").strip()
            workdir = str(getattr(shortcut, "WorkingDirectory", "") or "").strip()
            return target, args, workdir
        finally:
            pythoncom.CoUninitialize()
    except Exception:
        return None


def _default_start_menu_dirs() -> list[tuple[str, Path]]:
    dirs: list[tuple[str, Path]] = []
    appdata = os.getenv("APPDATA", "")
    if appdata:
        dirs.append(("start_menu_user", Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"))
    programdata = os.getenv("ProgramData", "")
    if programdata:
        dirs.append(("start_menu_common", Path(programdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"))
    return dirs


def _discover_builtin_apps() -> list[DiscoveredApp]:
    """Always-available legacy Windows core apps so existing aliases remain 100% compatible."""
    from .controller import resolve_chrome_executable

    chrome_exe = resolve_chrome_executable() or "chrome.exe"
    return [
        DiscoveredApp(
            app_id="notepad",
            display_name="Notepad",
            aliases=("notepad", "notepad.exe"),
            source="builtin",
            launch_kind="executable",
            target="notepad.exe",
        ),
        DiscoveredApp(
            app_id="calc",
            display_name="Calculator",
            aliases=("calc", "calc.exe", "calculator", "máy tính"),
            source="builtin",
            launch_kind="executable",
            target="calc.exe",
        ),
        DiscoveredApp(
            app_id="mspaint",
            display_name="Paint",
            aliases=("mspaint", "mspaint.exe", "paint"),
            source="builtin",
            launch_kind="executable",
            target="mspaint.exe",
        ),
        DiscoveredApp(
            app_id="chrome",
            display_name="Google Chrome",
            aliases=("chrome", "chrome.exe", "google chrome", "google-chrome"),
            source="builtin",
            launch_kind="executable",
            target=chrome_exe,
        ),
    ]


def _discover_start_menu_apps(
    menu_dirs: Optional[list[tuple[str, Path]]] = None,
    lnk_reader: Optional[Callable[[Path], Optional[tuple[str, str, str]]]] = None,
) -> list[DiscoveredApp]:
    results: list[DiscoveredApp] = []
    dirs = menu_dirs if menu_dirs is not None else _default_start_menu_dirs()
    lnk_entries: list[tuple[str, Path]] = []
    for source_name, root in dirs:
        if not root.is_dir():
            continue
        try:
            for lnk in root.rglob("*.lnk"):
                lnk_entries.append((source_name, lnk))
        except OSError:
            continue
    if not lnk_entries:
        return results

    shell = None
    com_initialized = False
    if lnk_reader is None and sys.platform == "win32":
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            com_initialized = True
            shell = win32com.client.Dispatch("WScript.Shell")
        except Exception:
            shell = None

    try:
        for source_name, lnk in lnk_entries:
            display_name = lnk.stem.strip()
            if not display_name or _UNINSTALLER_NAME_RE.search(display_name):
                continue
            if lnk_reader is not None:
                parsed = lnk_reader(lnk)
            elif shell is not None:
                try:
                    sc = shell.CreateShortcut(str(lnk))
                    parsed = (
                        str(getattr(sc, "TargetPath", "") or "").strip(),
                        str(getattr(sc, "Arguments", "") or "").strip(),
                        str(getattr(sc, "WorkingDirectory", "") or "").strip(),
                    )
                    del sc
                except Exception:
                    parsed = None
            else:
                parsed = _resolve_lnk_shortcut(lnk)
            if not parsed:
                continue
            target, raw_args, workdir = parsed
            ok, norm_target, safe_args, _ = validate_executable_target(target, raw_args, require_exists=True)
            if not ok:
                continue
            valid_wd = workdir if (workdir and Path(workdir).is_dir()) else ""
            results.append(
                DiscoveredApp(
                    app_id=_slugify(display_name),
                    display_name=display_name,
                    aliases=_build_aliases(display_name, norm_target),
                    source=source_name,
                    launch_kind="executable",
                    target=norm_target,
                    args=safe_args,
                    working_dir=valid_wd,
                    shortcut_path=str(lnk),
                )
            )
    finally:
        shell = None
        if com_initialized:
            try:
                import pythoncom

                pythoncom.CoUninitialize()
            except Exception:
                pass
    return results


def _discover_registry_app_paths() -> list[DiscoveredApp]:
    if sys.platform != "win32":
        return []
    import winreg

    results: list[DiscoveredApp] = []
    subkey_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, subkey_path) as base_key:
                subkey_count = winreg.QueryInfoKey(base_key)[0]
                for idx in range(subkey_count):
                    try:
                        exe_key_name = winreg.EnumKey(base_key, idx)
                        with winreg.OpenKey(base_key, exe_key_name) as app_key:
                            val, _ = winreg.QueryValueEx(app_key, "")
                        if not isinstance(val, str) or not val.strip():
                            continue
                        ok, norm_target, _, _ = validate_executable_target(val, require_exists=True)
                        if not ok:
                            continue
                        display_name = Path(norm_target).stem
                        results.append(
                            DiscoveredApp(
                                app_id=_slugify(display_name),
                                display_name=display_name,
                                aliases=_build_aliases(display_name, norm_target, extra=(exe_key_name,)),
                                source="registry_app_paths",
                                launch_kind="executable",
                                target=norm_target,
                            )
                        )
                    except OSError:
                        continue
        except OSError:
            continue
    return results


def _discover_store_apps() -> list[DiscoveredApp]:
    """Discover installed Microsoft Store (UWP) apps from HKCU without admin privileges."""
    if sys.platform != "win32":
        return []
    import winreg

    results: list[DiscoveredApp] = []
    root_path = r"Software\Classes\Extensions\ContractId\Windows.Launch\PackageId"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, root_path) as pkg_root:
            pkg_count = winreg.QueryInfoKey(pkg_root)[0]
            for i in range(pkg_count):
                try:
                    pkg_full = winreg.EnumKey(pkg_root, i)
                    # PackageFullName format: Name_Version_Arch_ResourceId_PublisherId -> FamilyName = Name_PublisherId
                    parts = pkg_full.split("_")
                    if len(parts) < 5:
                        continue
                    family_name = f"{parts[0]}_{parts[-1]}"
                    act_path = f"{root_path}\\{pkg_full}\\ActivatableClassId"
                    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, act_path) as act_root:
                        cls_count = winreg.QueryInfoKey(act_root)[0]
                        for j in range(cls_count):
                            cls_name = winreg.EnumKey(act_root, j)
                            with winreg.OpenKey(act_root, cls_name) as cls_key:
                                try:
                                    raw_dn, _ = winreg.QueryValueEx(cls_key, "DisplayName")
                                except OSError:
                                    continue
                                if not isinstance(raw_dn, str) or not raw_dn.strip():
                                    continue
                                display_name = _resolve_indirect_string(raw_dn) if raw_dn.startswith("@") else raw_dn.strip()
                                if not display_name or display_name.startswith("@") or _UNINSTALLER_NAME_RE.search(display_name):
                                    continue
                                app_id_suffix = cls_name
                                try:
                                    with winreg.OpenKey(cls_key, "CustomProperties") as cp_key:
                                        cp_id, _ = winreg.QueryValueEx(cp_key, "AppUserModelId")
                                        if isinstance(cp_id, str) and cp_id.strip():
                                            aumid = cp_id.strip()
                                        else:
                                            aumid = f"{family_name}!{app_id_suffix}"
                                except OSError:
                                    aumid = f"{family_name}!{app_id_suffix}"
                                if not _AUMID_RE.match(aumid):
                                    continue
                                results.append(
                                    DiscoveredApp(
                                        app_id=_slugify(display_name),
                                        display_name=display_name,
                                        aliases=_build_aliases(display_name, aumid),
                                        source="store_app",
                                        launch_kind="uwp",
                                        target=aumid,
                                    )
                                )
                except OSError:
                    continue
    except OSError:
        return []
    return results


def _deduplicate_and_assign_ids(raw_apps: list[DiscoveredApp]) -> list[DiscoveredApp]:
    """Deduplicate apps pointing to the same canonical target while keeping genuinely distinct targets separate."""
    by_target: dict[tuple[str, str, tuple[str, ...]], DiscoveredApp] = {}
    order: list[tuple[str, str, tuple[str, ...]]] = []

    for app in raw_apps:
        tkey = _canonical_target_key(app.launch_kind, app.target, app.args)
        if tkey in by_target:
            existing = by_target[tkey]
            merged_aliases = tuple(sorted(set(existing.aliases) | set(app.aliases)))
            # Keep the higher-priority source (builtin > start_menu > registry > store)
            by_target[tkey] = DiscoveredApp(
                app_id=existing.app_id,
                display_name=existing.display_name,
                aliases=merged_aliases,
                source=existing.source,
                launch_kind=existing.launch_kind,
                target=existing.target,
                args=existing.args,
                working_dir=existing.working_dir or app.working_dir,
                shortcut_path=existing.shortcut_path or app.shortcut_path,
            )
        else:
            by_target[tkey] = app
            order.append(tkey)

    # Count base app_id collisions so genuinely distinct same-named apps BOTH get disambiguated IDs
    id_counts: dict[str, int] = {}
    for tkey in order:
        base_id = by_target[tkey].app_id
        id_counts[base_id] = id_counts.get(base_id, 0) + 1

    used_ids: set[str] = set()
    final: list[DiscoveredApp] = []
    for tkey in order:
        app = by_target[tkey]
        aid = app.app_id
        # Built-in legacy apps always keep their exact canonical ID (notepad, calc, mspaint, chrome)
        if app.source != "builtin" and (id_counts.get(aid, 0) > 1 or aid in used_ids):
            digest = hashlib.sha1(f"{app.launch_kind}:{app.target}:{' '.join(app.args)}".encode("utf-8")).hexdigest()[:6]
            aid = f"{aid}-{digest}"
        used_ids.add(aid)
        if aid != app.app_id:
            app = DiscoveredApp(
                app_id=aid,
                display_name=app.display_name,
                aliases=app.aliases,
                source=app.source,
                launch_kind=app.launch_kind,
                target=app.target,
                args=app.args,
                working_dir=app.working_dir,
                shortcut_path=app.shortcut_path,
            )
        final.append(app)
    return final


class AppDiscoveryRegistry:
    """Cached, security-validated Windows application discovery and resolver."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 60.0,
        refresh_cooldown_seconds: float = 5.0,
        discovery_fn: Optional[Callable[[], list[DiscoveredApp]]] = None,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._refresh_cooldown_seconds = refresh_cooldown_seconds
        self._discovery_fn = discovery_fn
        self._lock = threading.RLock()
        self._apps: list[DiscoveredApp] = []
        self._last_refresh: float = 0.0

    def _run_discovery(self) -> list[DiscoveredApp]:
        if self._discovery_fn is not None:
            return _deduplicate_and_assign_ids(self._discovery_fn())
        collected: list[DiscoveredApp] = []
        collected.extend(_discover_builtin_apps())
        collected.extend(_discover_start_menu_apps())
        collected.extend(_discover_registry_app_paths())
        collected.extend(_discover_store_apps())
        return _deduplicate_and_assign_ids(collected)

    def refresh(self) -> list[DiscoveredApp]:
        with self._lock:
            self._apps = self._run_discovery()
            self._last_refresh = time.monotonic()
            return list(self._apps)

    def list_apps(self, *, force_refresh: bool = False) -> list[DiscoveredApp]:
        with self._lock:
            now = time.monotonic()
            if force_refresh or not self._apps or (now - self._last_refresh) >= self._ttl_seconds:
                self._apps = self._run_discovery()
                self._last_refresh = now
            return list(self._apps)

    def _match_apps(self, apps: list[DiscoveredApp], cleaned: str) -> list[DiscoveredApp]:
        # 1. Exact builtin legacy app_id or alias match (preserves notepad/calc/mspaint/chrome canonical IDs)
        for app in apps:
            if app.source == "builtin" and (app.app_id.lower() == cleaned or cleaned in app.aliases):
                return [app]

        # 2. Exact app_id match (unambiguous by construction)
        for app in apps:
            if app.app_id.lower() == cleaned:
                return [app]

        # 3. Exact display_name or exact alias match
        exact: list[DiscoveredApp] = []
        for app in apps:
            if _norm_key(app.display_name) == cleaned or cleaned in app.aliases:
                exact.append(app)
        if exact:
            return exact

        # 4. Safe word-boundary match on display_name for queries >= 3 chars (e.g., "antigravity" -> "Antigravity IDE")
        if len(cleaned) >= 3:
            pat = re.compile(rf"(?<!\w){re.escape(cleaned)}(?!\w)", re.UNICODE)
            partial = [app for app in apps if pat.search(_norm_key(app.display_name))]
            if partial:
                return partial

        return []

    def resolve(self, query: Any, *, allow_refresh: bool = True) -> AppResolutionResult:
        """Resolve an app name, alias, or app_id strictly against verified discovered applications."""
        if not isinstance(query, str):
            return AppResolutionResult(
                status="blocked",
                query="",
                error="Missing or invalid application name for 'open_app'.",
            )
        raw = query.strip()
        cleaned = _norm_key(raw)
        if not cleaned:
            return AppResolutionResult(
                status="blocked",
                query=raw,
                error="Missing or empty application name for 'open_app'.",
            )

        # Reject paths, drive letters, quotes, and shell metacharacters immediately
        if _UNSAFE_QUERY_RE.search(raw):
            return AppResolutionResult(
                status="blocked",
                query=raw,
                error=f"Unsupported application '{raw}': arbitrary paths and shell characters are not allowed.",
            )

        # Reject blocked shells / interpreters / system admin binaries immediately
        if is_blocked_executable(cleaned):
            return AppResolutionResult(
                status="blocked",
                query=raw,
                error=f"Unsupported application '{raw}': shells, script hosts, and system tools are blocked for security.",
            )

        apps = self.list_apps()
        matches = self._match_apps(apps, cleaned)

        # Auto-refresh once on miss if cooldown elapsed (handles newly installed apps)
        if not matches and allow_refresh:
            with self._lock:
                can_refresh = (time.monotonic() - self._last_refresh) >= self._refresh_cooldown_seconds
            if can_refresh:
                apps = self.refresh()
                matches = self._match_apps(apps, cleaned)

        if len(matches) == 1:
            return AppResolutionResult(status="found", app=matches[0], candidates=matches, query=raw)

        if len(matches) > 1:
            # Prefer builtin if exact legacy alias collided with a same-named non-builtin shortcut (e.g. Calculator)
            builtins = [m for m in matches if m.source == "builtin" and (m.app_id == cleaned or cleaned in m.aliases)]
            if len(builtins) == 1 and all(_norm_key(m.display_name) == _norm_key(builtins[0].display_name) for m in matches):
                return AppResolutionResult(status="found", app=builtins[0], candidates=[builtins[0]], query=raw)

            labels = ", ".join(f"{m.display_name} ({m.app_id})" for m in matches[:5])
            return AppResolutionResult(
                status="ambiguous",
                candidates=matches,
                query=raw,
                error=f"Multiple installed applications match '{raw}': {labels}. Please specify which application to open.",
            )

        return AppResolutionResult(
            status="not_found",
            query=raw,
            error=f"Unsupported application '{raw}': application was not found or is not installed on this system.",
        )

    def verify_before_launch(self, app: DiscoveredApp) -> tuple[bool, str]:
        """Re-verify a resolved app immediately before launching (detects post-plan uninstall or tampering)."""
        if app.launch_kind == "uwp":
            if not _AUMID_RE.match(app.target):
                return False, f"Invalid Store application identifier for '{app.display_name}'."
            return True, ""

        # Built-in system executables (e.g. notepad.exe, calc.exe, mspaint.exe) use trusted system lookup
        if app.source == "builtin" and not Path(app.target).is_absolute():
            if is_blocked_executable(app.target):
                return False, f"Blocked executable '{app.target}'."
            return True, ""

        ok, _, _, reason = validate_executable_target(app.target, " ".join(app.args), require_exists=True)
        if not ok:
            return (
                False,
                f"Application '{app.display_name}' is no longer available or failed pre-launch verification ({reason}).",
            )
        return True, ""


_GLOBAL_REGISTRY: Optional[AppDiscoveryRegistry] = None
_GLOBAL_LOCK = threading.Lock()


def get_app_registry() -> AppDiscoveryRegistry:
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        with _GLOBAL_LOCK:
            if _GLOBAL_REGISTRY is None:
                _GLOBAL_REGISTRY = AppDiscoveryRegistry()
    return _GLOBAL_REGISTRY


def set_app_registry(registry: Optional[AppDiscoveryRegistry]) -> None:
    """Replace the global app discovery registry (primarily for isolated testing)."""
    global _GLOBAL_REGISTRY
    with _GLOBAL_LOCK:
        _GLOBAL_REGISTRY = registry
