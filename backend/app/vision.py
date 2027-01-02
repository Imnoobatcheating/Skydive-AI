from __future__ import annotations
import asyncio
import base64
import hashlib
import io
import math
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional
from .providers import AIProviderManager, extract_json_object
from .schemas import AppSettings, UIElement, VisualObservation

VISION_ANALYZE_PROMPT = """Analyze this desktop screenshot and return ONLY a JSON object:
{
  "summary": "<concise description of visible interface>",
  "dialogs": ["<any visible dialog titles>"],
  "elements": [
    {
      "name": "<label or text>",
      "control_type": "Button|Edit|MenuItem|Dialog|Window|Text",
      "description": "<role on screen>",
      "norm_x": 0.0,
      "norm_y": 0.0,
      "norm_width": 0.1,
      "norm_height": 0.05,
      "confidence": 0.85
    }
  ]
}
All norm_* coordinates must be floats in [0.0, 1.0]. Never fabricate elements not visible."""

UIA_TYPE_MAP: dict[str, str] = {
    "ButtonControl": "Button",
    "EditControl": "Edit",
    "DocumentControl": "Document",
    "HyperlinkControl": "Hyperlink",
    "MenuItemControl": "MenuItem",
    "MenuBarControl": "MenuBar",
    "MenuControl": "Menu",
    "CheckBoxControl": "CheckBox",
    "TabItemControl": "TabItem",
    "ComboBoxControl": "ComboBox",
    "ListItemControl": "ListItem",
    "WindowControl": "Dialog",
    "PaneControl": "Pane",
    "TextControl": "Text",
}

SOURCE_PRIORITY: dict[str, int] = {
    "uia": 4,
    "window_api": 3,
    "ocr": 2,
    "vision_model": 1,
    "visual_guess": 0,
}


MOONDREAM_DESCRIBE_PROMPT = (
    "Describe the visible Windows application, menus, buttons, dialogs, readable text, and layout "
    "in this screenshot concisely. Report only what is visibly present; do not invent hidden state."
)


def _validate_base64_image(image_base64: str) -> None:
    """Validate that image_base64 is non-empty valid base64 without logging raw image data."""
    if not isinstance(image_base64, str) or len(image_base64.strip()) < 4:
        raise ValueError("Invalid screenshot image data: empty or malformed base64.")
    try:
        base64.b64decode(image_base64, validate=True)
    except Exception as exc:
        raise ValueError("Invalid screenshot image data: failed base64 decoding.") from exc


def _clamp01(v: Any) -> float:
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return 0.0
        return max(0.0, min(1.0, f))
    except Exception:
        return 0.0


def _is_valid_norm_bbox(nx: Any, ny: Any, nw: Any, nh: Any) -> bool:
    try:
        vals = [float(nx), float(ny), float(nw), float(nh)]
    except Exception:
        return False
    if any(math.isnan(v) or math.isinf(v) for v in vals):
        return False
    x, y, w, h = vals
    return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and w > 0.0 and h > 0.0 and (x + w) <= 1.05 and (y + h) <= 1.05


def count_matching_controls(obs: VisualObservation, name: str, control_type: Optional[str] = None) -> int:
    """Count visible enabled UIA controls matching an exact name and optional control_type."""
    q = name.strip().lower()
    ct = (control_type or "").strip().lower()
    return sum(
        1
        for el in obs.elements
        if el.source == "uia"
        and el.visible
        and el.enabled
        and el.name.strip().lower() == q
        and (not ct or ct == el.control_type.lower() or ct == el.element_type.lower())
    )


def summarize_control_counts(elements: list[UIElement]) -> dict[str, int]:
    """Build exact counts of visible enabled UIA controls keyed as '<ControlType>:<Name>'."""
    counts: dict[str, int] = {}
    for el in elements:
        if el.source == "uia" and el.visible and el.enabled and el.name.strip():
            if el.control_type in ("Button", "MenuItem", "TabItem", "CheckBox", "Edit", "Hyperlink"):
                key = f"{el.control_type}:{el.name.strip()}"
                counts[key] = counts.get(key, 0) + 1
    return counts


def _bbox_iou(a: UIElement, b: UIElement) -> float:
    """Compute bounding-box Intersection-over-Union in screen pixel coordinates."""
    if a.width <= 0 or a.height <= 0 or b.width <= 0 or b.height <= 0:
        return 0.0
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.width, b.x + b.width)
    y2 = min(a.y + a.height, b.y + b.height)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = a.width * a.height
    area_b = b.width * b.height
    return inter / float(area_a + area_b - inter)


def merge_elements(elements: list[UIElement], iou_threshold: float = 0.5) -> list[UIElement]:
    """Combine multi-source elements without duplicates, preserving highest-priority source and corroborating confidence."""
    ordered = sorted(elements, key=lambda e: (SOURCE_PRIORITY.get(e.source, 0), e.confidence), reverse=True)
    merged: list[UIElement] = []
    for cand in ordered:
        dup_idx: Optional[int] = None
        cand_name = cand.name.strip().lower()
        for i, existing in enumerate(merged):
            same_name = bool(cand_name and cand_name == existing.name.strip().lower())
            same_type = cand.control_type.lower() == existing.control_type.lower()
            iou = _bbox_iou(existing, cand)
            if iou >= iou_threshold and (same_name or same_type):
                dup_idx = i
                break
            if same_name and same_type and (existing.width == 0 or cand.width == 0):
                dup_idx = i
                break
        if dup_idx is not None:
            ex = merged[dup_idx]
            # Boost confidence slightly when corroborated by a distinct perception source
            if ex.source != cand.source:
                ex.confidence = round(min(0.98, max(ex.confidence, cand.confidence) + 0.03), 3)
            continue
        merged.append(cand)
    return merged


def detect_tesseract() -> dict[str, Any]:
    """Detect pytesseract package, Windows Tesseract executable, and installed language packs (eng/vie)."""
    pytess_ok = False
    try:
        import pytesseract  # noqa: F401
        pytess_ok = True
    except ImportError:
        pytess_ok = False

    candidates = [
        os.getenv("TESSERACT_CMD", ""),
        shutil.which("tesseract") or "",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
    ]
    exe_path = next((p for p in candidates if p and Path(p).is_file()), "")

    languages: list[str] = []
    if exe_path:
        tessdata_dirs = [
            Path(os.getenv("TESSDATA_PREFIX", "")) if os.getenv("TESSDATA_PREFIX") else None,
            Path(exe_path).parent / "tessdata",
        ]
        for td in tessdata_dirs:
            if td and td.is_dir():
                languages = sorted(p.stem for p in td.glob("*.traineddata"))
                break

    available = bool(pytess_ok and exe_path)
    setup_msg = ""
    if not available:
        missing = []
        if not pytess_ok:
            missing.append("pip install pytesseract")
        if not exe_path:
            missing.append("Install Tesseract OCR for Windows (include Vietnamese 'vie' language data if needed)")
        setup_msg = "; ".join(missing)

    return {
        "available": available,
        "pytesseract_installed": pytess_ok,
        "executable_path": exe_path or None,
        "languages": languages,
        "english_supported": "eng" in languages,
        "vietnamese_supported": "vie" in languages,
        "setup_instructions": setup_msg,
    }


def resolve_ocr_languages(requested: str, installed: list[str]) -> str:
    """Resolve requested OCR language string (e.g. 'eng+vie') against installed tessdata packs."""
    if not installed:
        return "eng"
    wanted = [p.strip() for p in (requested or "eng").split("+") if p.strip()]
    matched = [lang for lang in wanted if lang in installed]
    if matched:
        return "+".join(matched)
    return "eng" if "eng" in installed else installed[0]


class VisionEngine:
    """Desktop vision: screenshot capture, Windows UI Automation grounding, text readback, OCR, and vision-model analysis."""

    def __init__(self) -> None:
        self.last_capture_at: float = 0.0
        self.last_size: tuple[int, int] = (0, 0)
        self.last_observation: Optional[VisualObservation] = None
        self._last_browser_url: str = ""

    def capture_screenshot(self, max_width: int = 1280) -> dict[str, Any]:
        """Capture primary screen on demand and return base64 PNG + metadata."""
        import mss
        from PIL import Image

        with mss.MSS() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(monitor)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        orig_w, orig_h = img.size
        if orig_w > max_width:
            ratio = max_width / float(orig_w)
            img = img.resize((max_width, int(orig_h * ratio)))

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        raw_bytes = buf.getvalue()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        img_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
        self.last_capture_at = time.time()
        self.last_size = (orig_w, orig_h)
        return {
            "image_base64": b64,
            "image_hash": img_hash,
            "width": orig_w,
            "height": orig_h,
            "captured_at": self.last_capture_at,
        }

    def map_coordinate(self, norm_x: float, norm_y: float) -> tuple[int, int]:
        """Map normalized [0..1] coordinates to actual screen pixels."""
        w, h = self.last_size if self.last_size != (0, 0) else (1920, 1080)
        return (max(0, min(w - 1, int(_clamp01(norm_x) * w))), max(0, min(h - 1, int(_clamp01(norm_y) * h))))

    def _read_uia_is_password(self, ctrl: Any) -> Optional[bool]:
        """Read native Windows UI Automation IsPassword property when available; returns None if unavailable."""
        try:
            raw = getattr(ctrl, "IsPassword", None)
            if isinstance(raw, bool):
                return raw
            if callable(raw):
                val = raw()
                if isinstance(val, bool):
                    return val
        except Exception:
            pass
        try:
            get_prop = getattr(ctrl, "GetPropertyValue", None)
            if callable(get_prop):
                # UIA_IsPasswordPropertyId = 30019
                val = get_prop(30019)
                if isinstance(val, bool):
                    return val
        except Exception:
            pass
        return None

    def _read_control_text(self, ctrl: Any, max_chars: int = 4000) -> str:
        # Defense-in-depth: never read text/value from a native UIA password control
        if self._read_uia_is_password(ctrl) is True:
            return ""
        try:
            tp = ctrl.GetTextPattern()
            if tp:
                txt = tp.DocumentRange.GetText(max_chars)
                if isinstance(txt, str):
                    return txt
        except Exception:
            pass
        try:
            vp = ctrl.GetValuePattern()
            if vp and isinstance(vp.Value, str):
                return vp.Value[:max_chars]
        except Exception:
            pass
        return ""

    def ground_uia_elements(
        self, hwnd: int, screen_w: int, screen_h: int, obs_id: str = ""
    ) -> tuple[list[UIElement], list[str], str]:
        """Enumerate real Windows UI Automation controls, detect open menus, and read Document/Edit text."""
        if sys.platform != "win32" or not hwnd or screen_w <= 0 or screen_h <= 0:
            return [], [], ""

        found: list[UIElement] = []
        menus_open: list[str] = []
        focused_text = ""
        self._last_browser_url = ""

        proc_name = ""
        try:
            import win32process
            from .desktop_intelligence import get_process_name
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = get_process_name(int(pid))
        except Exception:
            pass

        # Primary: Real Windows UI Automation COM tree (sees WinUI3/XAML menus, Chrome web DOM, TextPattern, enabled/visible)
        try:
            import uiautomation as auto

            with auto.UIAutomationInitializerInThread():
                root = auto.ControlFromHandle(hwnd)
                if root:
                    idx = 0

                    def _append_ctrl(
                        node: Any,
                        ct_raw: str,
                        ctype: str,
                        name: str,
                        val: str,
                        visible: bool,
                        enabled: bool,
                        left: int,
                        top: int,
                        w: int,
                        h: int,
                        is_password: Optional[bool] = None,
                    ) -> None:
                        nonlocal idx
                        idx += 1
                        safe_val = "" if is_password is True else (val[:500] if val else "")
                        found.append(
                            UIElement(
                                id=f"{obs_id}:uia:{idx}" if obs_id else f"uia:{idx}",
                                observation_id=obs_id,
                                hwnd=int(hwnd),
                                process_name=proc_name,
                                name=name or ctype,
                                element_type=ctype.lower(),
                                control_type=ctype,
                                description=f"UIA {ct_raw}",
                                value=safe_val,
                                source="uia",
                                confidence=0.95,
                                visible=visible,
                                enabled=enabled,
                                is_password=is_password,
                                x=left,
                                y=top,
                                width=w,
                                height=h,
                                norm_x=round(_clamp01(left / screen_w), 4),
                                norm_y=round(_clamp01(top / screen_h), 4),
                                norm_width=round(_clamp01(w / screen_w), 4),
                                norm_height=round(_clamp01(h / screen_h), 4),
                            )
                        )

                    def _walk(node: Any, depth: int = 0, max_depth: int = 8, max_items: int = 80) -> None:
                        nonlocal focused_text
                        if depth > max_depth or len(found) >= max_items:
                            return
                        ct_raw = getattr(node, "ControlTypeName", "") or ""
                        ctype = UIA_TYPE_MAP.get(ct_raw)
                        name = (getattr(node, "Name", "") or "").strip()
                        try:
                            rect = node.BoundingRectangle
                            left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
                        except Exception:
                            left = top = right = bottom = 0
                        w, h = max(0, right - left), max(0, bottom - top)
                        visible = not bool(getattr(node, "IsOffscreen", False)) and w >= 4 and h >= 4
                        enabled = bool(getattr(node, "IsEnabled", True))

                        is_password = self._read_uia_is_password(node)

                        if ct_raw == "MenuControl" and visible:
                            menus_open.append(name or "Menu")

                        val = ""
                        if ct_raw in ("DocumentControl", "EditControl") and is_password is not True:
                            val = self._read_control_text(node)
                            if ct_raw == "EditControl" and val and ("." in val or "://" in val or "localhost" in val):
                                if not self._last_browser_url:
                                    self._last_browser_url = val.strip()
                            if val and not focused_text:
                                focused_text = val
                            elif not focused_text and ct_raw == "DocumentControl":
                                focused_text = val

                        if ctype and visible and (name or ctype in ("Document", "Edit", "Menu", "MenuBar")):
                            _append_ctrl(
                                node, ct_raw, ctype, name, val, visible, enabled, left, top, w, h, is_password=is_password
                            )

                        try:
                            children = node.GetChildren()
                        except Exception:
                            children = []
                        for ch in children:
                            _walk(ch, depth + 1, max_depth=max_depth, max_items=max_items)

                    # For Chromium browsers (Chrome/Edge), traverse web page DocumentControl & address bar explicitly
                    is_browser = proc_name.lower() in ("chrome.exe", "msedge.exe", "brave.exe") or "chrome" in (getattr(root, "Name", "") or "").lower()
                    if is_browser:
                        try:
                            addr = root.EditControl(searchDepth=12)
                            if addr.Exists(0.5, 0.1):
                                vp = addr.GetValuePattern()
                                if vp and isinstance(vp.Value, str) and vp.Value.strip():
                                    self._last_browser_url = vp.Value.strip()
                        except Exception:
                            pass
                        try:
                            root_name = (getattr(root, "Name", "") or "").strip()
                            page_title = root_name.rsplit(" - ", 1)[0].strip() if " - " in root_name else ""
                            web_doc = None
                            if page_title:
                                cand = root.DocumentControl(Name=page_title, searchDepth=16)
                                if cand.Exists(0.8, 0.1):
                                    web_doc = cand
                            if web_doc is None:
                                for k in range(1, 5):
                                    cand = root.DocumentControl(foundIndex=k, searchDepth=16)
                                    if not cand.Exists(0.3, 0.05):
                                        break
                                    r = cand.BoundingRectangle
                                    if r.width() >= 300 and r.height() >= 200 and not cand.IsOffscreen:
                                        web_doc = cand
                                        break
                            if web_doc is not None:
                                _walk(web_doc, depth=0, max_depth=10, max_items=100)
                        except Exception:
                            pass

                    _walk(root, 0, max_depth=8, max_items=max(80, len(found) + 40))

                    # Also detect popup MenuControl belonging to the same process (WinUI3 flyouts live at desktop root)
                    try:
                        proc_id = root.ProcessId
                        desktop = auto.GetRootControl()
                        for top_node in desktop.GetChildren():
                            if getattr(top_node, "ProcessId", None) != proc_id:
                                continue
                            if getattr(top_node, "NativeWindowHandle", 0) == hwnd:
                                continue
                            t_ct = getattr(top_node, "ControlTypeName", "")
                            t_name = (getattr(top_node, "Name", "") or "").strip()
                            if t_ct == "MenuControl" or "popup" in t_name.lower():
                                _walk(top_node, 1)
                                menus_open.append(t_name or t_ct)
                    except Exception:
                        pass

                    # Heuristic for XAML menu flyouts hosted inside the same HWND (menu items stacked vertically below menu bar)
                    menu_items = [e for e in found if e.control_type == "MenuItem" and e.name.lower() not in ("file", "edit", "view", "system")]
                    if len(menu_items) >= 2 and not menus_open:
                        menus_open.append(f"PopupMenu({len(menu_items)} items)")

                    if found:
                        return found, menus_open, focused_text
        except Exception:
            pass

        # Fallback: win32gui child window enumeration
        try:
            import win32gui

            idx = 0

            def _cb(child_hwnd, _):
                nonlocal idx
                if not win32gui.IsWindowVisible(child_hwnd):
                    return
                cls = win32gui.GetClassName(child_hwnd) or ""
                txt = win32gui.GetWindowText(child_hwnd).strip()
                left, top, right, bottom = win32gui.GetWindowRect(child_hwnd)
                w, h = max(0, right - left), max(0, bottom - top)
                if w < 4 or h < 4:
                    return
                ctype = "Edit" if ("edit" in cls.lower() or "richedit" in cls.lower()) else (
                    "Button" if "button" in cls.lower() else (
                        "Dialog" if "#32770" in cls else cls or "Control"
                    )
                )
                idx += 1
                found.append(
                    UIElement(
                        id=f"{obs_id}:uia:{idx}" if obs_id else f"uia:{idx}",
                        observation_id=obs_id,
                        name=txt or cls,
                        element_type=ctype.lower(),
                        control_type=ctype,
                        description=f"Windows control ({cls})",
                        source="uia",
                        confidence=0.90,
                        visible=True,
                        enabled=bool(win32gui.IsWindowEnabled(child_hwnd)),
                        x=left,
                        y=top,
                        width=w,
                        height=h,
                        norm_x=round(_clamp01(left / screen_w), 4),
                        norm_y=round(_clamp01(top / screen_h), 4),
                        norm_width=round(_clamp01(w / screen_w), 4),
                        norm_height=round(_clamp01(h / screen_h), 4),
                    )
                )

            win32gui.EnumChildWindows(hwnd, _cb, None)
        except Exception:
            pass
        return found[:40], menus_open, focused_text

    def is_element_stale(self, element_id: str) -> bool:
        """Return True if an element_id belongs to an outdated observation."""
        if not element_id or not self.last_observation:
            return True
        current_obs_id = self.last_observation.observation_id
        if not current_obs_id:
            return True
        return not element_id.startswith(f"{current_obs_id}:")

    def ground_element(
        self,
        obs: VisualObservation,
        query: str,
        control_type: Optional[str] = None,
        min_confidence: float = 0.7,
        expected_hwnd: Optional[int] = None,
        expected_process: Optional[str] = None,
        occurrence_index: Optional[int] = None,
    ) -> dict[str, Any]:
        """Intelligently ground a UI element by priority (UIA > Window API > OCR > Vision), rejecting ambiguous/stale/disabled matches."""
        q = query.lower().strip()
        if not q:
            return {"ok": False, "ambiguous": False, "element": None, "error": "Empty element query."}
        ct_filter = control_type.lower().strip() if control_type else ""
        proc_filter = expected_process.lower().strip() if expected_process else ""

        scored: list[tuple[int, int, float, UIElement]] = []
        for el in obs.elements:
            if not el.visible or not el.enabled:
                continue
            if el.confidence < min_confidence:
                continue
            if expected_hwnd and el.hwnd and el.hwnd != expected_hwnd:
                continue
            if proc_filter and el.process_name and proc_filter not in el.process_name.lower():
                continue
            if ct_filter and ct_filter not in el.control_type.lower() and ct_filter not in el.element_type.lower():
                continue

            name_l = el.name.lower().strip()
            if name_l == q:
                match_tier = 3
            elif name_l.startswith(q):
                match_tier = 2
            elif q in name_l or q in el.control_type.lower() or q in el.description.lower():
                match_tier = 1
            else:
                continue

            scored.append((SOURCE_PRIORITY.get(el.source, 0), match_tier, el.confidence, el))

        if not scored:
            return {
                "ok": False,
                "ambiguous": False,
                "element": None,
                "error": f"No visible enabled UI element matching '{query}' with confidence >= {min_confidence:.2f}.",
            }

        scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
        top_key = (scored[0][0], scored[0][1])
        tied = [t[3] for t in scored if (t[0], t[1]) == top_key and abs(t[2] - scored[0][2]) < 0.05]
        # Deduplicate identical boxes; sort deterministically top-to-bottom, left-to-right
        seen_boxes: set[tuple[int, int, int, int]] = set()
        unique_tied: list[UIElement] = []
        for e in sorted(tied, key=lambda el: (el.y, el.x)):
            box = (e.x, e.y, e.width, e.height)
            if box not in seen_boxes:
                seen_boxes.add(box)
                unique_tied.append(e)

        if len(unique_tied) > 1:
            if occurrence_index is not None:
                if 0 <= occurrence_index < len(unique_tied):
                    return {"ok": True, "ambiguous": False, "element": unique_tied[occurrence_index], "match_count": len(unique_tied), "error": ""}
                return {
                    "ok": False,
                    "ambiguous": False,
                    "element": None,
                    "error": f"occurrence_index={occurrence_index} out of range for {len(unique_tied)} matching '{query}' controls.",
                }
            return {
                "ok": False,
                "ambiguous": True,
                "element": None,
                "candidates": [e.model_dump() for e in unique_tied[:5]],
                "error": f"Ambiguous element match for '{query}': {len(unique_tied)} candidates tied at source={unique_tied[0].source}.",
            }

        best = unique_tied[0]
        return {"ok": True, "ambiguous": False, "element": best, "match_count": 1, "error": ""}

    def find_element(self, obs: VisualObservation, query: str, min_confidence: float = 0.7) -> Optional[UIElement]:
        """Compatibility helper returning the best unambiguous grounded element or None."""
        res = self.ground_element(obs, query, min_confidence=min_confidence)
        return res["element"] if res["ok"] else None

    def observe_desktop(self, controller: Any, include_ocr: bool = False) -> VisualObservation:
        """Build a structured visual observation combining Windows UIA, window API, and optional OCR."""
        obs_id = f"obs-{uuid.uuid4().hex[:8]}"
        cap = self.capture_screenshot()
        active = controller.get_active_window()
        windows = controller.list_windows()
        elements: list[UIElement] = []

        hwnd = int(active.get("hwnd", 0) or 0)
        uia_els, menus_open, focused_text = self.ground_uia_elements(hwnd, cap["width"], cap["height"], obs_id=obs_id)
        elements.extend(uia_els)

        for idx, w in enumerate(windows[:20], start=1):
            elements.append(
                UIElement(
                    id=f"{obs_id}:win:{idx}",
                    observation_id=obs_id,
                    name=w["title"],
                    element_type="window",
                    control_type="Window",
                    source="window_api",
                    confidence=0.95,
                    visible=True,
                    enabled=True,
                )
            )

        dialogs = [
            w["title"]
            for w in windows
            if any(k in w["title"].lower() for k in ("find", "save", "open", "confirm", "replace", "dialog"))
        ]
        ocr_text = ""
        ocr_ok = False
        if include_ocr:
            ocr_res = self.run_ocr(cap["image_base64"])
            ocr_ok = bool(ocr_res.get("ok"))
            ocr_text = ocr_res.get("text", "")

        prev_hash = self.last_observation.image_hash if self.last_observation else ""
        sources = []
        if any(e.source == "uia" for e in elements):
            sources.append("uia")
        if any(e.source == "window_api" for e in elements):
            sources.append("window_api")
        if ocr_ok:
            sources.append("ocr")

        merged = merge_elements(elements)
        obs = VisualObservation(
            observation_id=obs_id,
            captured_at=cap["captured_at"],
            width=cap["width"],
            height=cap["height"],
            image_hash=cap["image_hash"],
            screen_changed=bool(prev_hash and prev_hash != cap["image_hash"]),
            active_window=active,
            visible_windows=windows[:25],
            elements=merged,
            dialogs=dialogs,
            menus_open=menus_open,
            browser_url=self._last_browser_url,
            control_counts=summarize_control_counts(merged),
            focused_text=focused_text,
            ocr_text=ocr_text,
            ocr_available=ocr_ok,
            perception_sources=sources,
        )
        self.last_observation = obs
        return obs

    def compress_screenshot_for_vision(self, max_width: int = 768, quality: int = 75) -> dict[str, Any]:
        """Capture and compress desktop screenshot (JPEG) preserving aspect ratio and releasing temporary buffers."""
        import mss
        from PIL import Image

        with mss.MSS() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(monitor)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        try:
            orig_w, orig_h = img.size
            target_w = max(320, min(int(max_width), orig_w))
            if orig_w > target_w:
                ratio = target_w / float(orig_w)
                resized = img.resize((target_w, max(1, int(orig_h * ratio))))
                img.close()
                img = resized

            q = max(30, min(95, int(quality)))
            with io.BytesIO() as buf:
                img.save(buf, format="JPEG", quality=q, optimize=True)
                raw_bytes = buf.getvalue()
            sent_w, sent_h = img.size
        finally:
            img.close()

        return {
            "image_base64": base64.b64encode(raw_bytes).decode("ascii"),
            "width": orig_w,
            "height": orig_h,
            "sent_width": sent_w,
            "sent_height": sent_h,
            "bytes": len(raw_bytes),
        }

    async def analyze_with_vision_model(
        self,
        providers: AIProviderManager,
        obs: VisualObservation,
        image_base64: str,
        prompt: str = VISION_ANALYZE_PROMPT,
    ) -> VisualObservation:
        """Send screenshot to configured vision-capable model (validating image, capability, privacy, response, and bounding boxes)."""
        _validate_base64_image(image_base64)
        provider = providers._select_provider(is_vision=True)
        model = providers.settings.cloud_vision_model if provider == "cloud" else providers.settings.local_vision_model
        caps = providers.detect_capabilities(model, provider)
        if not caps["supports_vision"]:
            raise ValueError(f"Configured model '{model}' ({provider}) does not declare vision capability.")

        is_moondream = "moondream" in (model or "").lower()
        effective_prompt = MOONDREAM_DESCRIBE_PROMPT if (is_moondream and prompt == VISION_ANALYZE_PROMPT) else prompt
        use_json_mode = not is_moondream

        t0 = time.monotonic()
        res = await providers.chat(
            [{"role": "user", "content": effective_prompt}],
            image_base64=image_base64,
            json_mode=use_json_mode,
            role="vision",
            caller="VisionEngine.analyze_with_vision_model",
        )
        latency_ms = int(res.get("latency_ms") or ((time.monotonic() - t0) * 1000))
        raw_content = str(res.get("content", "")).strip()
        if not raw_content:
            raise ValueError("Vision model returned empty output.")

        data = extract_json_object(raw_content)
        if not data or (not data.get("summary") and not data.get("elements")):
            if is_moondream:
                # Moondream natively produces concise plain-text visual descriptions (inferred, never verified UIA facts)
                if len(raw_content) < 5 or raw_content.startswith("{"):
                    raise ValueError("Vision model returned malformed or empty structured JSON output.")
                obs.vision_summary = raw_content[:1200]
                obs.vision_provider = res.get("provider", provider)
                obs.vision_model = res.get("model", model)
                obs.vision_latency_ms = latency_ms
                obs.vision_error = ""
                if "vision_model" not in obs.perception_sources:
                    obs.perception_sources.append("vision_model")
                self.last_observation = obs
                return obs
            raise ValueError("Vision model returned malformed or empty structured JSON output.")

        w, h = obs.width or 1920, obs.height or 1080
        obs_id = obs.observation_id or f"obs-{uuid.uuid4().hex[:8]}"

        v_idx = 0
        new_elements: list[UIElement] = []
        for item in data.get("elements", []):
            if not isinstance(item, dict):
                continue
            raw_x = item.get("norm_x", 0.0)
            raw_y = item.get("norm_y", 0.0)
            raw_w = item.get("norm_width", 0.0)
            raw_h = item.get("norm_height", 0.0)
            try:
                if float(raw_w) <= 0 or float(raw_h) <= 0 or float(raw_x) < 0 or float(raw_y) < 0:
                    continue
            except Exception:
                continue
            nx, ny = _clamp01(raw_x), _clamp01(raw_y)
            nw, nh = _clamp01(raw_w), _clamp01(raw_h)
            if nw <= 0.0 or nh <= 0.0:
                continue
            conf = min(0.85, _clamp01(item.get("confidence", 0.5)))
            v_idx += 1
            new_elements.append(
                UIElement(
                    id=f"{obs_id}:vis:{v_idx}",
                    observation_id=obs_id,
                    name=str(item.get("name", "Element")),
                    element_type=str(item.get("control_type", "control")).lower(),
                    control_type=str(item.get("control_type", "Control")),
                    description=str(item.get("description", "")),
                    source="vision_model",
                    confidence=conf,
                    visible=True,
                    enabled=True,
                    x=int(nx * w),
                    y=int(ny * h),
                    width=int(nw * w),
                    height=int(nh * h),
                    norm_x=nx,
                    norm_y=ny,
                    norm_width=nw,
                    norm_height=nh,
                )
            )

        obs.elements = merge_elements(obs.elements + new_elements)
        obs.vision_summary = str(data.get("summary", ""))
        obs.vision_provider = res.get("provider", provider)
        obs.vision_model = res.get("model", model)
        obs.vision_latency_ms = latency_ms
        obs.vision_error = ""
        if "vision_model" not in obs.perception_sources:
            obs.perception_sources.append("vision_model")
        for d in data.get("dialogs", []):
            if isinstance(d, str) and d and d not in obs.dialogs:
                obs.dialogs.append(d)
        self.last_observation = obs
        return obs

    def extract_ocr_elements(
        self,
        image_base64: Optional[str] = None,
        screen_w: int = 1920,
        screen_h: int = 1080,
        obs_id: str = "",
        languages: str = "eng+vie",
    ) -> dict[str, Any]:
        """Extract visible text and bounding boxes via pytesseract when Tesseract OCR is installed."""
        info = detect_tesseract()
        if not info["available"]:
            return {
                "ok": False,
                "text": "",
                "elements": [],
                "languages_used": "",
                "error": info["setup_instructions"] or "Tesseract OCR is not installed.",
            }
        try:
            import pytesseract
            from PIL import Image

            pytesseract.pytesseract.tesseract_cmd = info["executable_path"]
            lang = resolve_ocr_languages(languages, info["languages"])
            if image_base64 is None:
                image_base64 = self.capture_screenshot()["image_base64"]
            img = Image.open(io.BytesIO(base64.b64decode(image_base64)))
            img_w, img_h = img.size
            scale_x = screen_w / float(img_w) if img_w else 1.0
            scale_y = screen_h / float(img_h) if img_h else 1.0

            data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
            words: list[str] = []
            ocr_els: list[UIElement] = []
            count = len(data.get("text", []))
            o_idx = 0
            for i in range(count):
                txt = str(data["text"][i] or "").strip()
                try:
                    conf_raw = float(data["conf"][i])
                except Exception:
                    conf_raw = -1.0
                if not txt or conf_raw < 40.0:
                    continue
                words.append(txt)
                left = int(data["left"][i] * scale_x)
                top = int(data["top"][i] * scale_y)
                bw = int(data["width"][i] * scale_x)
                bh = int(data["height"][i] * scale_y)
                if bw < 4 or bh < 4:
                    continue
                o_idx += 1
                ocr_els.append(
                    UIElement(
                        id=f"{obs_id}:ocr:{o_idx}" if obs_id else f"ocr:{o_idx}",
                        observation_id=obs_id,
                        name=txt,
                        element_type="text",
                        control_type="Text",
                        description="OCR text token",
                        value=txt,
                        source="ocr",
                        confidence=round(min(0.88, conf_raw / 100.0), 3),
                        visible=True,
                        enabled=True,
                        x=left,
                        y=top,
                        width=bw,
                        height=bh,
                        norm_x=round(_clamp01(left / max(1, screen_w)), 4),
                        norm_y=round(_clamp01(top / max(1, screen_h)), 4),
                        norm_width=round(_clamp01(bw / max(1, screen_w)), 4),
                        norm_height=round(_clamp01(bh / max(1, screen_h)), 4),
                    )
                )
            return {
                "ok": True,
                "text": " ".join(words).strip(),
                "elements": ocr_els[:80],
                "languages_used": lang,
            }
        except Exception as exc:
            return {"ok": False, "text": "", "elements": [], "languages_used": "", "error": str(exc)}

    async def run_ocr_async(
        self,
        image_base64: Optional[str] = None,
        screen_w: int = 1920,
        screen_h: int = 1080,
        obs_id: str = "",
        languages: str = "eng+vie",
    ) -> dict[str, Any]:
        """Run OCR off the main asyncio event loop so agent/API responsiveness is never blocked."""
        return await asyncio.to_thread(
            self.extract_ocr_elements, image_base64, screen_w, screen_h, obs_id, languages
        )

    def run_ocr(self, image_base64: Optional[str] = None, languages: str = "eng+vie") -> dict[str, Any]:
        """Synchronous OCR helper (returns text + honest unavailability message if Tesseract missing)."""
        res = self.extract_ocr_elements(image_base64=image_base64, languages=languages)
        return {"ok": res["ok"], "text": res["text"], "languages_used": res.get("languages_used", ""), **({"error": res["error"]} if "error" in res else {})}

    async def perceive(
        self,
        controller: Any,
        providers: AIProviderManager,
        settings: AppSettings,
        include_ocr: bool = True,
        use_vision_model: bool = False,
    ) -> VisualObservation:
        """Unified multi-source perception pipeline: UIA -> OCR (non-blocking) -> Vision Model -> Deduped observation."""
        obs = self.observe_desktop(controller, include_ocr=False)

        # Stage 2: Optional non-blocking OCR
        if include_ocr and settings.ocr_enabled:
            cap = self.capture_screenshot(max_width=1280)
            ocr_res = await self.run_ocr_async(
                image_base64=cap["image_base64"],
                screen_w=obs.width or 1920,
                screen_h=obs.height or 1080,
                obs_id=obs.observation_id,
                languages=settings.ocr_languages,
            )
            if ocr_res.get("ok"):
                obs.ocr_available = True
                obs.ocr_text = ocr_res.get("text", "")
                obs.elements = merge_elements(obs.elements + ocr_res.get("elements", []))
                if "ocr" not in obs.perception_sources:
                    obs.perception_sources.append("ocr")

        # Stage 3: Optional real vision model inference (verify local model exists before invoking)
        if use_vision_model:
            provider = providers._select_provider(is_vision=True)
            model = settings.cloud_vision_model if provider == "cloud" else settings.local_vision_model
            try:
                if provider == "local":
                    avail, _, msg = await providers.check_local_model_available(model)
                    if not avail:
                        raise LookupError(msg)
                v_cap = self.compress_screenshot_for_vision(
                    max_width=settings.vision_max_width,
                    quality=settings.vision_image_quality,
                )
                obs = await self.analyze_with_vision_model(providers, obs, v_cap["image_base64"])
            except Exception as exc:
                obs.vision_error = str(exc)

        self.last_observation = obs
        return obs
