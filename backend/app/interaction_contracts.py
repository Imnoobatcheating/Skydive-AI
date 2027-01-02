from __future__ import annotations

import re
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field

from .browser_observation import is_sensitive_field
from .schemas import (
    AgentAction,
    AppSettings,
    BrowserElement,
    BrowserObservation,
    DesktopSnapshot,
    FailureCategory,
    RiskLevel,
    UIElement,
    WindowInfo,
)

_SENSITIVE_UI_RE = re.compile(
    r"(password|passwd|pwd|mật\s*khẩu|mat\s*khau|passphrase|secret|token|otp|pin\b|"
    r"cvv|cvc|credit\s*card|card\s*number|số\s*thẻ|credential|private\s*key|api\s*key)",
    re.IGNORECASE,
)


class InteractionBackendType(str, Enum):
    BROWSER_DOM = "browser_dom"
    WINDOWS_UIA = "windows_uia"
    COMPUTER_VISION = "computer_vision"
    KEYBOARD_MOUSE = "keyboard_mouse"


def is_sensitive_ui_element(
    *,
    name: str = "",
    role: str = "",
    description: str = "",
    input_type: str = "",
    placeholder: str = "",
    is_password: bool = False,
) -> bool:
    """Detect password, credential, OTP, or payment fields across both Browser DOM and Windows UIA."""
    if is_password:
        return True
    if is_sensitive_field({"type": input_type, "placeholder": placeholder}, name):
        return True
    combined = f"{name} {role} {description} {placeholder}".strip()
    return bool(combined and _SENSITIVE_UI_RE.search(combined))


class UnifiedUIElement(BaseModel):
    """Normalized UI element view across Browser DOM, Windows UIA, and Computer Vision."""

    element_id: str
    observation_id: str
    role: str = ""
    name: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, width, height)
    visible: bool = True
    enabled: bool = True
    is_sensitive: bool = False
    accessibility_info: dict[str, Any] = Field(default_factory=dict)
    visual_info: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    source_backend: InteractionBackendType = InteractionBackendType.WINDOWS_UIA
    backend_ref: dict[str, Any] = Field(default_factory=dict)


class UnifiedObservation(BaseModel):
    """Unified, freshness-validated UI observation composing existing DesktopSnapshot and BrowserObservation."""

    observation_id: str
    app_id: str = ""
    window: Optional[WindowInfo] = None
    page_url: str = ""
    url_verified: bool = False
    elements: list[UnifiedUIElement] = Field(default_factory=list)
    visible_windows: list[WindowInfo] = Field(default_factory=list)
    timestamp: float = 0.0
    max_age_sec: float = 2.5
    stale: bool = False
    confidence: float = 0.0
    source_backend: InteractionBackendType = InteractionBackendType.WINDOWS_UIA
    warnings: list[str] = Field(default_factory=list)
    sensitive_elements_redacted: int = 0
    # Optional references to underlying existing snapshots (reused directly, never duplicated)
    browser_observation: Optional[BrowserObservation] = None
    desktop_snapshot: Optional[DesktopSnapshot] = None

    @property
    def hwnd(self) -> int:
        return self.window.hwnd if self.window else 0

    @property
    def pid(self) -> int:
        return self.window.pid if self.window else 0

    @property
    def process_name(self) -> str:
        return self.window.process_name if self.window else ""

    @property
    def window_title(self) -> str:
        return self.window.title if self.window else ""

    @property
    def app_type(self) -> str:
        return self.window.app_type if self.window else "desktop_app"


def unified_element_from_browser(el: BrowserElement, observation_id: str) -> UnifiedUIElement:
    """Convert an existing BrowserElement into a UnifiedUIElement with sensitive-field protection."""
    sensitive = is_sensitive_ui_element(
        name=el.accessible_name or el.text,
        role=el.role or el.tag,
        input_type=el.input_type,
        placeholder=el.placeholder,
    )
    b = el.bounds or {}
    bounds = (int(b.get("x", 0)), int(b.get("y", 0)), int(b.get("width", 0)), int(b.get("height", 0)))
    source = (
        InteractionBackendType.COMPUTER_VISION
        if el.source == "vision"
        else InteractionBackendType.WINDOWS_UIA
        if el.source == "uia"
        else InteractionBackendType.BROWSER_DOM
    )
    safe_name = "[REDACTED_SENSITIVE_FIELD]" if sensitive else (el.accessible_name or el.text or el.placeholder)
    return UnifiedUIElement(
        element_id=el.element_id,
        observation_id=observation_id,
        role=el.role or el.tag,
        name=safe_name,
        bounds=bounds,
        visible=el.visible,
        enabled=el.enabled,
        is_sensitive=sensitive,
        accessibility_info={
            "tag": el.tag,
            "role": el.role,
            "input_type": el.input_type,
            "href": "" if sensitive else el.href,
            "placeholder": "" if sensitive else el.placeholder,
        },
        visual_info={"source": el.source},
        confidence=el.confidence,
        source_backend=source,
        backend_ref={"backend_node_id": el.backend_node_id, "element_id": el.element_id},
    )


def unified_element_from_ui(el: UIElement, observation_id: str) -> UnifiedUIElement:
    """Convert an existing desktop/UIA/Vision UIElement into a UnifiedUIElement with sensitive-field protection."""
    native_is_password = el.is_password is True
    sensitive = is_sensitive_ui_element(
        name=el.name,
        role=el.control_type or el.element_type,
        description=el.description,
        is_password=native_is_password or ("password" in (el.control_type or "").lower()),
    )
    source = (
        InteractionBackendType.COMPUTER_VISION
        if el.source in ("vision_model", "visual_guess", "ocr")
        else InteractionBackendType.WINDOWS_UIA
    )
    safe_name = "[REDACTED_SENSITIVE_FIELD]" if sensitive else el.name
    safe_value = "" if sensitive else el.value
    return UnifiedUIElement(
        element_id=el.id or f"ui-{observation_id}",
        observation_id=observation_id,
        role=el.control_type or el.element_type,
        name=safe_name,
        bounds=(el.x, el.y, el.width, el.height),
        visible=el.visible,
        enabled=el.enabled,
        is_sensitive=sensitive,
        accessibility_info={
            "control_type": el.control_type,
            "element_type": el.element_type,
            "is_password": el.is_password,
            "value": safe_value,
            "description": "" if sensitive else el.description,
        },
        visual_info={
            "source": el.source,
            "norm_bounds": (el.norm_x, el.norm_y, el.norm_width, el.norm_height),
        },
        confidence=el.confidence,
        source_backend=source,
        backend_ref={"hwnd": el.hwnd, "process_name": el.process_name, "element_id": el.id},
    )


class BackendCapabilities(BaseModel):
    """Runtime capability probe result for a single interaction backend on a given request/observation."""

    backend: InteractionBackendType
    available: bool = False
    suitable: bool = False
    ambiguous: bool = False
    sensitive_blocked: bool = False
    reliability: float = 0.0
    confidence: float = 0.0
    matched_element: Optional[UnifiedUIElement] = None
    reason: str = ""


class InteractionRequest(BaseModel):
    """Normalized request passed into AdaptiveInteractionRouter."""

    task_id: str = ""
    action: AgentAction
    settings: AppSettings = Field(default_factory=AppSettings)
    observation: Optional[UnifiedObservation] = None
    expected_hwnd: int = 0
    allow_vision_fallback: bool = False
    timeout_sec: float = 8.0
    max_fallbacks: int = 1


class VerificationStatus(str, Enum):
    VERIFIED_SUCCESS = "verified_success"
    VERIFIED_FAILURE = "verified_failure"
    UNCERTAIN = "uncertain"
    BLOCKED = "blocked"


class VerificationResult(BaseModel):
    """Structured post-action semantic verification result (never exposes sensitive values)."""

    status: VerificationStatus
    action_type: str
    expected_state: str = ""
    observed_state: str = ""
    verification_method: str = ""
    confidence: float = 0.0
    reason: str = ""
    failure_category: Optional[FailureCategory] = None
    observation_id: str = ""
    matched_hwnd: int = 0
    matched_pid: int = 0
    matched_process: str = ""
    sensitive_redacted: bool = False


class InteractionResult(BaseModel):
    """Structured outcome from AdaptiveInteractionRouter with optional Phase 3 verification & recovery metadata."""

    ok: bool
    backend_used: Optional[InteractionBackendType] = None
    fallback_chain: list[InteractionBackendType] = Field(default_factory=list)
    status: str = "completed"  # completed | awaiting_approval | denied | failed | ambiguous
    error: str = ""
    failure_category: Optional[FailureCategory] = None
    risk_level: Optional[RiskLevel] = None
    requires_approval: bool = False
    non_idempotent_guarded: bool = False
    verification: Optional[VerificationResult] = None
    recovery_attempts: int = 0
    data: dict[str, Any] = Field(default_factory=dict)


class AppContextState(BaseModel):
    """Task-scoped, sanitized per-application context for cross-application workflows.

    Never stores passwords, tokens, OTPs, raw screenshots, or unrestricted UI dumps.
    Remembered context is informational only and never authorizes actions without SafetyEngine/validation.
    """

    task_id: str
    app_id: str
    app_type: str = "desktop_app"
    process_name: str = ""
    pid: int = 0
    hwnd: int = 0
    window_title: str = ""
    current_url: str = ""
    ui_context_summary: str = ""
    last_verified_state: str = ""
    verified_progress: list[str] = Field(default_factory=list)
    unverified_notes: list[str] = Field(default_factory=list)
    pending_next_action: str = ""
    task_relationship: str = ""
    observation_id: str = ""
    observed_at: float = 0.0
    max_age_sec: float = 2.5
    stale: bool = False
    requires_reobservation: bool = False
