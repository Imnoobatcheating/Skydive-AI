from __future__ import annotations
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse
import httpx
from .config import DATA_DIR
from .controller import validate_safe_url

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Strict CDP method allowlist: NO Runtime.evaluate, NO cookies/storage/credential reads.
ALLOWED_CDP_METHODS = frozenset(
    {
        "DOM.getDocument",
        "DOM.describeNode",
        "DOM.querySelectorAll",
        "DOM.getBoxModel",
        "DOM.focus",
        "DOM.scrollIntoViewIfNeeded",
        "Accessibility.getFullAXTree",
        "Page.getFrameTree",
        "Page.navigate",
        "Page.captureScreenshot",
        "Input.dispatchMouseEvent",
        "Input.dispatchKeyEvent",
        "Input.insertText",
    }
)

_SAFE_SELECTOR_RE = re.compile(r"^[a-zA-Z0-9_\-\s.#\[\]='\":,>+~*()/?-]{1,160}$")


def validate_cdp_endpoint(endpoint: str) -> tuple[bool, str]:
    """Allow ONLY explicitly configured loopback CDP endpoints (127.0.0.1, localhost, ::1)."""
    raw = (endpoint or "").strip()
    if not raw:
        return False, "CDP endpoint is required."
    if any(ch in raw for ch in (" ", "\t", "\r", "\n")):
        return False, "CDP endpoint must not contain whitespace."
    parsed = urlparse(raw)
    if (parsed.scheme or "").lower() not in ("http", "ws"):
        return False, f"Unsupported CDP scheme '{parsed.scheme or 'none'}' (only http/ws on loopback allowed)."
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        return False, f"Rejected non-loopback CDP host '{host or 'unknown'}'. Only 127.0.0.1, localhost, and ::1 are permitted."
    if not parsed.port or parsed.port < 1024 or parsed.port > 65535:
        return False, "CDP endpoint must specify a valid local port (1024-65535)."
    http_base = f"http://{host}:{parsed.port}" if ":" not in host else f"http://[{host}]:{parsed.port}"
    return True, http_base


def get_dedicated_profile_dir() -> Path:
    """Isolated automation Chrome profile directory (never touches or copies user's normal Chrome profile)."""
    p = DATA_DIR / "chrome_automation_profile"
    p.mkdir(parents=True, exist_ok=True)
    return p


class BrowserAdapter:
    """Restricted async CDP browser adapter with strict loopback-only security and method allowlisting."""

    CONNECT_TIMEOUT_SEC = 5.0
    OP_TIMEOUT_SEC = 8.0
    MAX_RETRIES = 1

    def __init__(self, configured_endpoint: str = "") -> None:
        self.configured_endpoint: str = configured_endpoint.strip()
        self._http_base: str = ""
        self._ws_url: str = ""
        self._ws: Any = None
        self._connected: bool = False
        self._active_tab_id: str = ""
        self._active_tab_meta: dict[str, Any] = {}
        self._cmd_id: int = 0
        self._lock = asyncio.Lock()
        self._last_obs_id: str = ""
        self._valid_element_ids: set[str] = set()
        self._last_error: str = ""

    @property
    def is_connected(self) -> bool:
        return bool(self._connected and self._ws is not None)

    def get_browser_status(self) -> dict[str, Any]:
        return {
            "cdp_enabled": bool(self.configured_endpoint or self._http_base),
            "connected": self.is_connected,
            "endpoint": self._http_base or self.configured_endpoint or None,
            "active_tab_id": self._active_tab_id or None,
            "page_title": self._active_tab_meta.get("title", ""),
            "page_url": self._active_tab_meta.get("url", ""),
            "allowed_methods_count": len(ALLOWED_CDP_METHODS),
            "last_error": self._last_error,
            "dedicated_profile_note": (
                "If using a dedicated automation Chrome session, it runs in an isolated profile and may require manual sign-in."
            ),
        }

    async def _http_get_json(self, url: str) -> Any:
        async with httpx.AsyncClient(timeout=self.CONNECT_TIMEOUT_SEC) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def _open_ws(self, ws_url: str) -> Any:
        import websockets

        return await asyncio.wait_for(
            websockets.connect(ws_url, max_size=4 * 1024 * 1024),
            timeout=self.CONNECT_TIMEOUT_SEC,
        )

    async def list_tabs(self, endpoint: Optional[str] = None) -> list[dict[str, Any]]:
        target = endpoint or self._http_base or self.configured_endpoint
        ok, base_or_err = validate_cdp_endpoint(target)
        if not ok:
            raise ValueError(base_or_err)
        raw = await self._http_get_json(f"{base_or_err}/json/list")
        if not isinstance(raw, list):
            return []
        tabs: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict) or item.get("type") != "page":
                continue
            ws_u = str(item.get("webSocketDebuggerUrl", ""))
            if ws_u:
                ok_ws, _ = validate_cdp_endpoint(ws_u)
                if not ok_ws:
                    continue
            tabs.append(
                {
                    "id": str(item.get("id", "")),
                    "title": str(item.get("title", ""))[:200],
                    "url": str(item.get("url", ""))[:500],
                    "ws_url": ws_u,
                }
            )
        return tabs

    async def connect(self, endpoint: Optional[str] = None, tab_id: Optional[str] = None) -> dict[str, Any]:
        target = (endpoint or self.configured_endpoint).strip()
        ok, base_or_err = validate_cdp_endpoint(target)
        if not ok:
            self._last_error = base_or_err
            raise ValueError(base_or_err)

        await self.disconnect()
        self.configured_endpoint = base_or_err
        self._http_base = base_or_err

        try:
            tabs = await self.list_tabs(base_or_err)
            if not tabs:
                self._last_error = "No inspectable browser page tabs found at local CDP endpoint."
                raise RuntimeError(self._last_error)

            chosen = None
            if tab_id:
                chosen = next((t for t in tabs if t["id"] == tab_id), None)
            if chosen is None:
                chosen = next((t for t in tabs if t["url"].startswith(("http://", "https://"))), tabs[0])

            ws_url = chosen.get("ws_url", "")
            if not ws_url:
                self._last_error = "Selected tab does not expose a local WebSocket debugger URL."
                raise RuntimeError(self._last_error)
            ok_ws, err_ws = validate_cdp_endpoint(ws_url)
            if not ok_ws:
                raise ValueError(err_ws)

            self._ws = await self._open_ws(ws_url)
            self._ws_url = ws_url
            self._connected = True
            self._active_tab_id = chosen["id"]
            self._active_tab_meta = {
                "id": chosen["id"],
                "title": chosen["title"],
                "url": chosen["url"],
            }
            self._last_error = ""
            return self.get_browser_status()
        except Exception as exc:
            self._connected = False
            self._ws = None
            self._last_error = str(exc)
            raise

    async def disconnect(self) -> dict[str, Any]:
        ws = self._ws
        self._ws = None
        self._connected = False
        self._ws_url = ""
        self._active_tab_id = ""
        self._active_tab_meta = {}
        self._valid_element_ids.clear()
        self._last_obs_id = ""
        if ws is not None:
            try:
                await asyncio.wait_for(ws.close(), timeout=2.0)
            except Exception:
                pass
        return {"ok": True, "connected": False}

    async def _send_cdp(self, method: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if method not in ALLOWED_CDP_METHODS:
            raise PermissionError(f"CDP method '{method}' is not in the restricted allowlist.")
        if not self.is_connected:
            raise ConnectionError("CDP browser session is not connected.")

        async with self._lock:
            self._cmd_id += 1
            cid = self._cmd_id
            payload = json.dumps({"id": cid, "method": method, "params": params or {}})
            try:
                await asyncio.wait_for(self._ws.send(payload), timeout=self.OP_TIMEOUT_SEC)
                deadline = time.monotonic() + self.OP_TIMEOUT_SEC
                while time.monotonic() < deadline:
                    rem = max(0.1, deadline - time.monotonic())
                    raw_msg = await asyncio.wait_for(self._ws.recv(), timeout=rem)
                    msg = json.loads(raw_msg)
                    if msg.get("id") == cid:
                        if "error" in msg:
                            raise RuntimeError(f"CDP error in {method}: {msg['error']}")
                        return msg.get("result") or {}
                raise TimeoutError(f"CDP call '{method}' timed out after {self.OP_TIMEOUT_SEC}s.")
            except (ConnectionError, OSError) as exc:
                self._connected = False
                self._ws = None
                self._last_error = f"CDP session disconnected: {exc}"
                raise ConnectionError(self._last_error) from exc

    async def get_active_tab(self) -> dict[str, Any]:
        if not self.is_connected:
            return {}
        try:
            tabs = await self.list_tabs(self._http_base)
            match = next((t for t in tabs if t["id"] == self._active_tab_id), None)
            if match:
                self._active_tab_meta = {"id": match["id"], "title": match["title"], "url": match["url"]}
        except Exception:
            pass
        return dict(self._active_tab_meta)

    async def get_page_metadata(self) -> dict[str, Any]:
        tab = await self.get_active_tab()
        frame_url = tab.get("url", "")
        try:
            ft = await self._send_cdp("Page.getFrameTree")
            frame = (ft.get("frameTree") or {}).get("frame") or {}
            if frame.get("url"):
                frame_url = str(frame["url"])
        except Exception:
            pass
        return {
            "tab_id": tab.get("id", self._active_tab_id),
            "title": tab.get("title", ""),
            "url": frame_url,
            "connected": self.is_connected,
        }

    async def get_dom_snapshot(self, depth: int = 6) -> dict[str, Any]:
        bounded_depth = max(1, min(10, int(depth)))
        res = await self._send_cdp("DOM.getDocument", {"depth": bounded_depth, "pierce": True})
        return res.get("root") or {}

    async def get_accessibility_snapshot(self, max_depth: int = 6) -> list[dict[str, Any]]:
        bounded_depth = max(1, min(10, int(max_depth)))
        res = await self._send_cdp("Accessibility.getFullAXTree", {"depth": bounded_depth})
        nodes = res.get("nodes")
        return nodes if isinstance(nodes, list) else []

    async def query_elements(self, selector: str) -> list[int]:
        """Validate a safe CSS selector and return matching DOM nodeIds (never accepts arbitrary unvalidated selectors)."""
        cleaned = (selector or "").strip()
        if not cleaned or not _SAFE_SELECTOR_RE.match(cleaned) or "javascript:" in cleaned.lower():
            raise ValueError(f"Rejected unsafe or invalid CSS selector: '{selector}'.")
        doc = await self._send_cdp("DOM.getDocument", {"depth": 1})
        root_id = int((doc.get("root") or {}).get("nodeId", 0) or 0)
        if not root_id:
            return []
        res = await self._send_cdp("DOM.querySelectorAll", {"nodeId": root_id, "selector": cleaned})
        return [int(nid) for nid in (res.get("nodeIds") or [])[:50]]

    async def query_described_nodes(self, selector: str, max_nodes: int = 30) -> list[dict[str, Any]]:
        """Retrieve bounded described DOM nodes matching a validated selector (for deeply nested SPAs like YouTube)."""
        nids = await self.query_elements(selector)
        nodes: list[dict[str, Any]] = []
        for nid in nids[:max_nodes]:
            try:
                res = await self._send_cdp("DOM.describeNode", {"nodeId": nid, "depth": 2})
                node = res.get("node")
                if isinstance(node, dict):
                    nodes.append(node)
            except Exception:
                continue
        return nodes

    def register_observation_elements(self, observation_id: str, element_ids: list[str]) -> None:
        self._last_obs_id = observation_id
        self._valid_element_ids = set(element_ids)

    def validate_element_reference(self, element_id: str, observation_id: str) -> tuple[bool, str]:
        if not observation_id or observation_id != self._last_obs_id:
            return False, f"Stale browser observation_id '{observation_id}' (latest='{self._last_obs_id}')."
        if not element_id or element_id not in self._valid_element_ids:
            return False, f"Element reference '{element_id}' is not valid in observation '{observation_id}'."
        return True, ""

    async def navigate_tab(self, url: str) -> dict[str, Any]:
        ok, clean_or_err = validate_safe_url(url)
        if not ok:
            return {"ok": False, "error": clean_or_err}
        res = await self._send_cdp("Page.navigate", {"url": clean_or_err})
        return {"ok": True, "url": clean_or_err, "frame_id": res.get("frameId", "")}

    async def click_node(self, backend_node_id: int) -> dict[str, Any]:
        await self._send_cdp("DOM.scrollIntoViewIfNeeded", {"backendNodeId": int(backend_node_id)})
        box = await self._send_cdp("DOM.getBoxModel", {"backendNodeId": int(backend_node_id)})
        content = (box.get("model") or {}).get("content") or []
        if len(content) < 6:
            return {"ok": False, "error": "Target DOM node has no clickable box model."}
        cx = float(content[0] + content[2]) / 2.0
        cy = float(content[1] + content[5]) / 2.0
        await self._send_cdp("Input.dispatchMouseEvent", {"type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": 1})
        await self._send_cdp("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": 1})
        return {"ok": True, "center": [int(cx), int(cy)]}

    async def focus_and_type(self, backend_node_id: int, text: str, press_enter: bool = False) -> dict[str, Any]:
        await self._send_cdp("DOM.scrollIntoViewIfNeeded", {"backendNodeId": int(backend_node_id)})
        await self._send_cdp("DOM.focus", {"backendNodeId": int(backend_node_id)})
        await self._send_cdp("Input.insertText", {"text": str(text)})
        if press_enter:
            await self._send_cdp("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
            await self._send_cdp("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
        return {"ok": True, "length": len(str(text)), "submitted": press_enter}

    async def scroll_page(self, delta_y: int = 400) -> dict[str, Any]:
        await self._send_cdp("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": 300, "y": 300, "deltaX": 0, "deltaY": int(delta_y)})
        return {"ok": True, "delta_y": int(delta_y)}
