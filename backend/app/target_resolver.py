from __future__ import annotations
import re
from typing import Optional
from .app_discovery import get_app_registry
from .controller import validate_safe_url
from .schemas import ResolvedTarget, TargetCategory

# General website directory (never treated as desktop apps for open_app)
KNOWN_WEBSITES: dict[str, tuple[str, str]] = {
    "youtube": ("YouTube", "https://www.youtube.com/"),
    "youtu.be": ("YouTube", "https://www.youtube.com/"),
    "google": ("Google", "https://www.google.com/"),
    "github": ("GitHub", "https://github.com/"),
    "wikipedia": ("Wikipedia", "https://www.wikipedia.org/"),
    "wiki": ("Wikipedia", "https://www.wikipedia.org/"),
    "gmail": ("Gmail", "https://mail.google.com/"),
    "google drive": ("Google Drive", "https://drive.google.com/"),
    "google docs": ("Google Docs", "https://docs.google.com/"),
    "reddit": ("Reddit", "https://www.reddit.com/"),
    "stackoverflow": ("Stack Overflow", "https://stackoverflow.com/"),
    "stack overflow": ("Stack Overflow", "https://stackoverflow.com/"),
    "facebook": ("Facebook", "https://www.facebook.com/"),
    "twitter": ("X / Twitter", "https://x.com/"),
    "linkedin": ("LinkedIn", "https://www.linkedin.com/"),
    "netflix": ("Netflix", "https://www.netflix.com/"),
    "notion": ("Notion", "https://www.notion.so/"),
    "figma": ("Figma", "https://www.figma.com/"),
    "canva": ("Canva", "https://www.canva.com/"),
    "shopee": ("Shopee", "https://shopee.vn/"),
    "vnexpress": ("VnExpress", "https://vnexpress.net/"),
    "chatgpt": ("ChatGPT", "https://chatgpt.com/"),
}

# Known desktop apps outside the safe allowlist -> classified honestly as unsupported desktop apps
UNSUPPORTED_DESKTOP_APPS: dict[str, str] = {
    "photoshop": "Adobe Photoshop",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "discord": "Discord",
    "spotify": "Spotify",
    "vlc": "VLC Media Player",
    "steam": "Steam",
    "powershell": "PowerShell (blocked by safety policy)",
    "cmd": "Command Prompt (blocked by safety policy)",
}

KNOWN_FOLDERS: dict[str, str] = {
    "documents": "Documents",
    "my documents": "Documents",
    "tài liệu": "Documents",
    "downloads": "Downloads",
    "tải xuống": "Downloads",
    "desktop": "Desktop",
    "pictures": "Pictures",
    "hình ảnh": "Pictures",
}

_URL_RE = re.compile(r"https?://[^\s\"'<>),]+", re.IGNORECASE)
_BARE_DOMAIN_RE = re.compile(
    r"\b([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]{1,63})+\.(?:com|org|net|io|dev|edu|gov|vn|co|app|ai|tv)(?:/[^\s\"'<>),]*)?)\b|\b([a-z0-9-]{2,40}\.(?:com|org|net|io|dev|edu|gov|vn|co|app|ai|tv)(?:/[^\s\"'<>),]*)?)\b",
    re.IGNORECASE,
)
_FILE_EXT_RE = re.compile(r"\b[\w\-. ]+\.(?:pdf|txt|md|docx?|xlsx?|csv|json|png|jpe?g|pptx?)\b", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"[a-zA-Z]:\\[^\s\"'<>]+")


class TargetResolver:
    """Deterministic target classifier distinguishing websites, desktop apps, files, folders, tabs, windows, and UI elements."""

    @staticmethod
    def resolve_website_url(name_or_domain: str) -> Optional[str]:
        low = (name_or_domain or "").strip().lower()
        if not low:
            return None
        if low in KNOWN_WEBSITES:
            return KNOWN_WEBSITES[low][1]
        if low.startswith(("http://", "https://")):
            ok, clean = validate_safe_url(low)
            return clean if ok else None
        if _BARE_DOMAIN_RE.fullmatch(low):
            ok, clean = validate_safe_url(f"https://{low}")
            return clean if ok else None
        return None

    @classmethod
    def resolve(cls, text: str) -> ResolvedTarget:
        raw = " ".join((text or "").strip().split())
        low = raw.lower()
        if not raw:
            return ResolvedTarget(raw_target="", category=TargetCategory.AMBIGUOUS, supported=False, confidence=0.0, requires_clarification=True, reason="Empty target.")

        # 1. Explicit http/https URL
        url_m = _URL_RE.search(raw)
        if url_m:
            url = url_m.group(0).rstrip(".,;:")
            ok, clean_or_err = validate_safe_url(url)
            return ResolvedTarget(
                raw_target=url,
                category=TargetCategory.URL,
                canonical_name=clean_or_err if ok else url,
                resolved_url=clean_or_err if ok else "",
                browser_app="chrome",
                supported=ok,
                confidence=0.98 if ok else 0.2,
                requires_clarification=not ok,
                reason="Explicit URL resolved for browser navigation." if ok else clean_or_err,
            )

        # 2. Browser tab reference
        if re.search(r"\b(current\s+(?:browser\s+)?tab|active\s+tab|tab\s+hiện\s+tại|tab\s+này|switch\s+tab)\b", low):
            return ResolvedTarget(
                raw_target=raw,
                category=TargetCategory.BROWSER_TAB,
                canonical_name="current_tab",
                browser_app="chrome",
                supported=True,
                confidence=0.9,
                reason="Resolved as active browser tab target.",
            )

        # 3. Local file (explicit path or file extension or "this file" / "file này")
        path_m = _WIN_PATH_RE.search(raw)
        file_m = _FILE_EXT_RE.search(raw)
        if path_m or file_m or re.search(r"\b(a\s+local\s+pdf|this\s+file|this\s+document|file\s+này|tệp\s+này|tài\s+liệu\s+này)\b", low):
            tok = path_m.group(0) if path_m else (file_m.group(0).strip() if file_m else raw)
            needs_clar = not bool(path_m or file_m)
            return ResolvedTarget(
                raw_target=tok,
                category=TargetCategory.FILE,
                canonical_name=tok,
                supported=True,
                confidence=0.92 if not needs_clar else 0.65,
                requires_clarification=needs_clar,
                reason="Local file target detected (never invents file paths)." if not needs_clar else "File referenced without an explicit file path or active document.",
            )

        # 4. Folder target
        for key, label in KNOWN_FOLDERS.items():
            if re.search(rf"\b{re.escape(key)}\b", low) and (
                low == key or re.search(r"\b(folder|directory|thư mục|open|mở|save\s+in|lưu\s+(?:trong|vào))\b", low)
            ):
                return ResolvedTarget(
                    raw_target=key,
                    category=TargetCategory.FOLDER,
                    canonical_name=label,
                    supported=True,
                    confidence=0.92,
                    reason=f"Resolved as standard user folder '{label}'.",
                )

        # 5. Known website name (checked BEFORE desktop apps so "YouTube" / "Google" / "GitHub" are NEVER passed to open_app!)
        for site_key, (display_name, site_url) in KNOWN_WEBSITES.items():
            if re.search(rf"\b{re.escape(site_key)}\b", low):
                # Avoid false match on "Google Chrome" -> desktop app Chrome!
                if site_key == "google" and "google chrome" in low:
                    continue
                return ResolvedTarget(
                    raw_target=site_key,
                    category=TargetCategory.WEBSITE,
                    canonical_name=display_name,
                    resolved_url=site_url,
                    browser_app="chrome",
                    supported=True,
                    confidence=0.96,
                    reason=f"Classified '{display_name}' as website ({site_url}), routed through Chrome browser.",
                )

        # 6. Bare domain name (e.g. "example.com")
        dom_m = _BARE_DOMAIN_RE.search(raw)
        if dom_m:
            dom = (dom_m.group(1) or dom_m.group(2) or "").rstrip(".,;:")
            ok, clean = validate_safe_url(f"https://{dom}")
            if ok:
                return ResolvedTarget(
                    raw_target=dom,
                    category=TargetCategory.WEBSITE,
                    canonical_name=dom,
                    resolved_url=clean,
                    browser_app="chrome",
                    supported=True,
                    confidence=0.94,
                    reason=f"Classified bare domain '{dom}' as website ({clean}).",
                )

        # 7. Installed / Discovered Desktop Applications (dynamic Windows discovery + built-in legacy aliases)
        registry = get_app_registry()
        open_app_m = re.match(r"^(?:please\s+)?(?:open|launch|start|mở)\s+(?:app\s+|ứng\s+dụng\s+)?(.+?)[.!?]*$", raw, re.IGNORECASE)
        is_single_open = bool(
            open_app_m
            and not re.search(
                r'\b(and|then|và|rồi|sau đó|window|cửa sổ|file|tệp|folder|thư mục)\b|["\']',
                open_app_m.group(1),
                re.IGNORECASE,
            )
        )
        candidate_query = open_app_m.group(1).strip() if is_single_open and open_app_m else raw

        # First try resolving the extracted/raw candidate directly against discovered apps
        res = registry.resolve(candidate_query, allow_refresh=False)
        if res.ok and res.app is not None:
            return ResolvedTarget(
                raw_target=candidate_query,
                category=TargetCategory.DESKTOP_APP,
                canonical_name=res.app.app_id,
                supported=True,
                confidence=0.97,
                reason=f"Classified '{candidate_query}' as installed desktop application '{res.app.display_name}' ({res.app.app_id}).",
            )
        if res.status == "ambiguous":
            return ResolvedTarget(
                raw_target=candidate_query,
                category=TargetCategory.DESKTOP_APP,
                canonical_name=candidate_query,
                supported=False,
                confidence=0.85,
                requires_clarification=True,
                reason=res.error,
            )
        if res.status == "blocked" and is_single_open:
            return ResolvedTarget(
                raw_target=candidate_query,
                category=TargetCategory.DESKTOP_APP,
                canonical_name=candidate_query,
                supported=False,
                confidence=0.95,
                requires_clarification=False,
                reason=res.error,
            )

        # Also check known app aliases mentioned inside longer multi-step sentences
        for alias, canon in (
            ("google chrome", "chrome"),
            ("chrome.exe", "chrome"),
            ("chrome", "chrome"),
            ("notepad.exe", "notepad"),
            ("notepad", "notepad"),
            ("calculator", "calc"),
            ("calc.exe", "calc"),
            ("calc", "calc"),
            ("mspaint.exe", "mspaint"),
            ("mspaint", "mspaint"),
            ("paint", "mspaint"),
        ):
            if re.search(rf"\b{re.escape(alias)}\b", low):
                resolved_alias = registry.resolve(canon, allow_refresh=False)
                canonical = resolved_alias.app.app_id if resolved_alias.ok and resolved_alias.app else canon
                return ResolvedTarget(
                    raw_target=alias,
                    category=TargetCategory.DESKTOP_APP,
                    canonical_name=canonical,
                    supported=True,
                    confidence=0.97,
                    reason=f"Classified '{alias}' as installed desktop application '{canonical}'.",
                )

        # 8. Uninstalled / unknown desktop applications (check discovery first; only report unsupported if NOT installed!)
        for bad_app, display in UNSUPPORTED_DESKTOP_APPS.items():
            if re.search(rf"\b{re.escape(bad_app)}\b", low):
                dyn = registry.resolve(display, allow_refresh=False)
                if not dyn.ok:
                    dyn = registry.resolve(bad_app, allow_refresh=False)
                if dyn.ok and dyn.app is not None:
                    return ResolvedTarget(
                        raw_target=bad_app,
                        category=TargetCategory.DESKTOP_APP,
                        canonical_name=dyn.app.app_id,
                        supported=True,
                        confidence=0.96,
                        reason=f"Classified '{display}' as installed desktop application '{dyn.app.display_name}' ({dyn.app.app_id}).",
                    )
                return ResolvedTarget(
                    raw_target=bad_app,
                    category=TargetCategory.DESKTOP_APP,
                    canonical_name=display,
                    supported=False,
                    confidence=0.92,
                    requires_clarification=False,
                    reason=f"Application '{display}' was not found or is not installed on this system.",
                )

        # Explicit "Open <UnknownApp>" / "Mở <UnknownApp>" when not a URL/website/file/folder
        if is_single_open:
            # Retry with refresh once in case app was just installed
            res_fresh = registry.resolve(candidate_query, allow_refresh=True)
            if res_fresh.ok and res_fresh.app is not None:
                return ResolvedTarget(
                    raw_target=candidate_query,
                    category=TargetCategory.DESKTOP_APP,
                    canonical_name=res_fresh.app.app_id,
                    supported=True,
                    confidence=0.97,
                    reason=f"Classified '{candidate_query}' as installed desktop application '{res_fresh.app.display_name}' ({res_fresh.app.app_id}).",
                )
            if res_fresh.status == "ambiguous":
                return ResolvedTarget(
                    raw_target=candidate_query,
                    category=TargetCategory.DESKTOP_APP,
                    canonical_name=candidate_query,
                    supported=False,
                    confidence=0.85,
                    requires_clarification=True,
                    reason=res_fresh.error,
                )
            return ResolvedTarget(
                raw_target=candidate_query,
                category=TargetCategory.DESKTOP_APP,
                canonical_name=candidate_query,
                supported=False,
                confidence=0.9,
                requires_clarification=False,
                reason=res_fresh.error or f"Application '{candidate_query}' was not found or is not installed on this system.",
            )

        # 9. Application window reference
        if re.search(r"\b(cửa sổ đang làm việc|cửa sổ trước|previous window|working window|active window|switch window)\b", low):
            return ResolvedTarget(
                raw_target=raw,
                category=TargetCategory.WINDOW,
                canonical_name="working_window",
                supported=True,
                confidence=0.88,
                reason="Resolved as desktop application window focus target.",
            )

        # 10. UI Element reference
        if re.search(r"\b(button|menu|search box|input field|nút|ô tìm kiếm|thanh tìm kiếm)\b", low):
            return ResolvedTarget(
                raw_target=raw,
                category=TargetCategory.UI_ELEMENT,
                canonical_name=raw,
                supported=True,
                confidence=0.85,
                reason="Resolved as UI element target.",
            )

        # 11. Search query
        if re.search(r"\b(search|find|tìm|tìm kiếm|tutorial|hướng dẫn|video)\b", low):
            return ResolvedTarget(
                raw_target=raw,
                category=TargetCategory.SEARCH_QUERY,
                canonical_name=raw,
                browser_app="chrome",
                supported=True,
                confidence=0.82,
                reason="Resolved as web/content search query target.",
            )

        return ResolvedTarget(
            raw_target=raw,
            category=TargetCategory.AMBIGUOUS,
            supported=False,
            confidence=0.35,
            requires_clarification=True,
            reason="Target could not be unambiguously classified as an application, website, file, folder, or UI element.",
        )
