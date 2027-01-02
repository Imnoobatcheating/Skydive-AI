from __future__ import annotations
from typing import Any, Callable
from .app_discovery import get_app_registry
from .controller import DesktopController, validate_safe_url
from .schemas import ActionType, AgentAction
from .vision import VisionEngine


class ActionRegistry:
    """Strict allowlisted registry mapping ActionType to safe controller methods."""

    def __init__(
        self,
        controller: DesktopController,
        vision: VisionEngine,
        interaction_router: Any = None,
    ) -> None:
        self.controller = controller
        self.vision = vision
        self.interaction_router = interaction_router
        self._handlers: dict[ActionType, Callable[[dict[str, Any]], dict[str, Any]]] = {
            ActionType.OPEN_APP: lambda p: self.controller.open_app(p["app"]),
            ActionType.OPEN_URL: lambda p: self.controller.open_url(p["url"]),
            ActionType.CLICK_ELEMENT: self._handle_click_element,
            ActionType.MOVE_MOUSE: lambda p: self.controller.move_mouse(p["x"], p["y"]),
            ActionType.CLICK: lambda p: self.controller.click(p.get("x"), p.get("y"), "left", 1),
            ActionType.RIGHT_CLICK: lambda p: self.controller.click(p.get("x"), p.get("y"), "right", 1),
            ActionType.DOUBLE_CLICK: lambda p: self.controller.click(p.get("x"), p.get("y"), "left", 2),
            ActionType.TYPE_TEXT: lambda p: self.controller.type_text(p["text"]),
            ActionType.PRESS_KEY: lambda p: self.controller.press_key(p["key"]),
            ActionType.HOTKEY: lambda p: self.controller.hotkey(p["keys"]),
            ActionType.SCROLL: lambda p: self.controller.scroll(p.get("clicks", -3)),
            ActionType.DRAG_DROP: lambda p: self.controller.drag_drop(
                p["start_x"], p["start_y"], p["end_x"], p["end_y"], p.get("duration", 0.3)
            ),
            ActionType.FOCUS_WINDOW: lambda p: self.controller.focus_window(p["title"]),
            ActionType.WAIT: lambda p: self.controller.wait(p.get("seconds", 1.0)),
            ActionType.SCREENSHOT: lambda _p: {
                "ok": True,
                "captured": True,
                "width": self.vision.capture_screenshot()["width"],
            },
            ActionType.FINISH: lambda p: {"ok": True, "summary": p.get("summary", "Task completed.")},
        }

    def _handle_click_element(self, p: dict[str, Any]) -> dict[str, Any]:
        """Strictly ground a named UI element on a fresh UIA observation (rejecting stale/ambiguous/mismatched controls) and click its center."""
        element_id = p.get("element_id")
        if element_id and self.vision.is_element_stale(str(element_id)):
            return {
                "ok": False,
                "stage": "grounding",
                "error": f"Stale element reference '{element_id}'; re-observation is required before clicking.",
            }

        obs_id = p.get("observation_id")
        if obs_id and (not self.vision.last_observation or self.vision.last_observation.observation_id != str(obs_id)):
            return {
                "ok": False,
                "stage": "grounding",
                "error": f"Stale observation_id '{obs_id}'; fresh UIA observation required.",
            }

        obs = self.vision.last_observation
        if obs is None or not obs.observation_id:
            obs = self.vision.observe_desktop(self.controller, include_ocr=False)

        target = str(p["target"])
        control_type = p.get("control_type")
        min_conf = float(p.get("min_confidence", 0.7))
        expected_hwnd = int(p["expected_hwnd"]) if p.get("expected_hwnd") else None
        expected_process = str(p["expected_process"]) if p.get("expected_process") else None
        occurrence_index = int(p["occurrence_index"]) if p.get("occurrence_index") is not None else None

        grounded = self.vision.ground_element(
            obs,
            target,
            control_type=control_type,
            min_confidence=min_conf,
            expected_hwnd=expected_hwnd,
            expected_process=expected_process,
            occurrence_index=occurrence_index,
        )
        if not grounded["ok"]:
            return {
                "ok": False,
                "stage": "grounding",
                "ambiguous": grounded.get("ambiguous", False),
                "error": grounded["error"],
            }

        el = grounded["element"]
        if el.source != "uia" and not p.get("allow_non_uia"):
            return {
                "ok": False,
                "stage": "grounding",
                "error": f"Element '{el.name}' was only detected via '{el.source}' (UIA required for strict click_element).",
            }
        if el.width <= 0 or el.height <= 0:
            return {
                "ok": False,
                "stage": "grounding",
                "error": f"Grounded element '{el.name}' has no clickable bounding box.",
            }
        cx = el.x + (el.width // 2)
        cy = el.y + (el.height // 2)
        click_res = self.controller.click(cx, cy, "left", 1)
        return {
            **click_res,
            "grounded_element": {
                "id": el.id,
                "observation_id": obs.observation_id,
                "hwnd": el.hwnd,
                "process_name": el.process_name,
                "name": el.name,
                "control_type": el.control_type,
                "source": el.source,
                "confidence": el.confidence,
                "center": [cx, cy],
            },
        }

    def is_allowed(self, action_type: ActionType) -> bool:
        return action_type in self._handlers

    def validate_action(self, action: AgentAction) -> tuple[bool, str]:
        """Validate required parameters and types; normalize safe OPEN_APP aliases in place."""
        if not self.is_allowed(action.action_type):
            return False, f"Action '{action.action_type}' is not in the allowlist."

        p = action.params if isinstance(action.params, dict) else {}
        at = action.action_type

        if at == ActionType.OPEN_APP:
            raw_app = p.get("app")
            if raw_app is None:
                raw_app = p.get("name", p.get("application"))
            if not isinstance(raw_app, str) or not raw_app.strip():
                return False, "Missing or empty required parameter 'app' for action_type 'open_app'."
            res = get_app_registry().resolve(raw_app)
            if not res.ok or res.app is None:
                return False, res.error or f"Unsupported application '{raw_app}' for action_type 'open_app'."
            p["app"] = res.app.app_id
            return True, ""

        if at == ActionType.OPEN_URL:
            ok_url, url_or_err = validate_safe_url(p.get("url"))
            if not ok_url:
                return False, f"Invalid parameter 'url' for action_type 'open_url': {url_or_err}"
            p["url"] = url_or_err
            return True, ""

        if at == ActionType.CLICK_ELEMENT:
            target = p.get("target")
            if not isinstance(target, str) or not target.strip():
                return False, "Missing or empty required string parameter 'target' for action_type 'click_element'."
            return True, ""

        if at in (ActionType.CLICK, ActionType.RIGHT_CLICK, ActionType.DOUBLE_CLICK):
            x, y = p.get("x"), p.get("y")
            if x is not None or y is not None:
                if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                    return False, f"Invalid coordinate types for action_type '{at.value}'."
                w, h = self.vision.last_size if self.vision.last_size != (0, 0) else (3840, 2160)
                if x < 0 or y < 0 or x >= w or y >= h:
                    return False, f"Coordinates ({x}, {y}) outside valid screen bounds ({w}x{h})."
                if p.get("require_uia_fallback_reason") and not str(p.get("uia_unavailable_reason", "")).strip():
                    return False, "Raw coordinate clicks require a documented 'uia_unavailable_reason' and fresh visual evidence."

        if at == ActionType.TYPE_TEXT:
            text = p.get("text")
            if not isinstance(text, str) or not text:
                return False, "Missing or empty required string parameter 'text' for action_type 'type_text'."

        elif at == ActionType.PRESS_KEY:
            key = p.get("key")
            if not isinstance(key, str) or not key.strip():
                return False, "Missing or empty required string parameter 'key' for action_type 'press_key'."

        elif at == ActionType.HOTKEY:
            keys = p.get("keys")
            if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k.strip() for k in keys):
                return False, "Missing or invalid required parameter 'keys' (non-empty list of strings) for action_type 'hotkey'."

        elif at == ActionType.FOCUS_WINDOW:
            title = p.get("title")
            if not isinstance(title, str) or not title.strip():
                return False, "Missing or empty required string parameter 'title' for action_type 'focus_window'."

        elif at == ActionType.MOVE_MOUSE:
            if not isinstance(p.get("x"), (int, float)) or not isinstance(p.get("y"), (int, float)):
                return False, "Missing or non-numeric required parameters 'x' and 'y' for action_type 'move_mouse'."

        elif at == ActionType.DRAG_DROP:
            for k in ("start_x", "start_y", "end_x", "end_y"):
                if not isinstance(p.get(k), (int, float)):
                    return False, f"Missing or non-numeric required parameter '{k}' for action_type 'drag_drop'."

        elif at == ActionType.SCROLL:
            if "clicks" in p and not isinstance(p["clicks"], int):
                return False, "Invalid parameter 'clicks' (must be int) for action_type 'scroll'."

        elif at == ActionType.WAIT:
            if "seconds" in p and not isinstance(p["seconds"], (int, float)):
                return False, "Invalid parameter 'seconds' (must be number) for action_type 'wait'."

        return True, ""

    def execute(self, action: AgentAction) -> dict[str, Any]:
        valid, err = self.validate_action(action)
        if not valid:
            return {"ok": False, "stage": "validation", "action_type": action.action_type.value, "error": err}
        handler = self._handlers[action.action_type]
        try:
            return handler(action.params)
        except KeyError as exc:
            return {"ok": False, "stage": "validation", "action_type": action.action_type.value, "error": f"Missing required parameter: {exc}"}
        except Exception as exc:
            return {"ok": False, "stage": "execution", "action_type": action.action_type.value, "error": str(exc)}

    async def execute_routed(
        self,
        action: AgentAction,
        settings: Any = None,
        *,
        task_id: str = "",
        observation: Any = None,
        expected_hwnd: int = 0,
        allow_vision_fallback: bool = False,
        check_live_hwnd: bool = True,
    ) -> dict[str, Any]:
        """Execute an action through AdaptiveInteractionRouter when attached, falling back to sync execute() otherwise."""
        if self.interaction_router is None:
            return self.execute(action)
        from .interaction_contracts import InteractionRequest
        from .schemas import AppSettings

        req = InteractionRequest(
            task_id=task_id,
            action=action,
            settings=settings or AppSettings(),
            observation=observation,
            expected_hwnd=expected_hwnd,
            allow_vision_fallback=allow_vision_fallback,
        )
        res = await self.interaction_router.route_and_execute(req, check_live_hwnd=check_live_hwnd)
        return {
            "ok": res.ok,
            "status": res.status,
            "backend_used": res.backend_used.value if res.backend_used else None,
            "fallback_chain": [b.value for b in res.fallback_chain],
            "requires_approval": res.requires_approval,
            "risk_level": res.risk_level.value if res.risk_level else None,
            "error": res.error,
            **res.data,
        }
