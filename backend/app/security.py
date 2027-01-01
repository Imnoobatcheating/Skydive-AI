import re
from typing import Literal, Tuple
from fastapi import Header, HTTPException
from .config import API_TOKEN
from .schemas import ActionType, AgentAction, ExecutionMode, RiskLevel

SENSITIVE_KEYWORDS = (
    "delete", "remove", "rm ", "del ", "rmdir", "format", "overwrite",
    "send", "email", "submit", "post", "publish",
    "purchase", "buy", "pay", "checkout", "transfer",
    "install", "uninstall",
    "password", "credential", "token", "secret",
    "account", "permission", "security", "defender", "antivirus", "firewall", "regedit",
)

# Context-aware sensitive URL tokens: genuinely risky web destinations (payments, auth, account/security changes, destructive endpoints)
# without false-positiving harmless informational/test paths like '/add_remove_elements/'.
URL_SENSITIVE_PATTERNS = (
    r"(?:^|[/._?&=-])(checkout|purchase|buy|pay|payment|payments|billing|transfer|wire)(?:$|[/._?&=-])",
    r"(?:^|[/._?&=-])(login|signin|sign-in|logout|oauth|authorize|password|credential|token|secret)(?:$|[/._?&=-])",
    r"(?:^|[/._?&=-])(delete[-_]?account|close[-_]?account|deactivate|unsubscribe|uninstall)(?:$|[/._?&=-])",
    r"(?:^|[/._?&=-])(admin|security|permissions?|account[-_]?settings?)(?:$|[/._?&=-])",
)

BLOCKED_HOTKEYS = {
    ("ctrl", "alt", "del"),
    ("ctrl", "alt", "delete"),
    ("win", "l"),
}

TURBO_AUTO_ACTIONS = {
    ActionType.OPEN_APP,
    ActionType.OPEN_URL,
    ActionType.CLICK_ELEMENT,
    ActionType.TYPE_TEXT,
    ActionType.PRESS_KEY,
    ActionType.HOTKEY,
    ActionType.CLICK,
    ActionType.RIGHT_CLICK,
    ActionType.DOUBLE_CLICK,
    ActionType.MOVE_MOUSE,
    ActionType.SCROLL,
    ActionType.FOCUS_WINDOW,
    ActionType.WAIT,
    ActionType.SCREENSHOT,
    ActionType.FINISH,
}

PolicyDecision = Literal["auto", "require_approval", "deny"]


def _is_sensitive_url(url: str) -> bool:
    low = (url or "").strip().lower()
    return any(re.search(pat, low) for pat in URL_SENSITIVE_PATTERNS)


async def verify_auth(x_skydive_token: str = Header(default="")) -> None:
    if x_skydive_token != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing API token")


class SafetyEngine:
    """Centralized context-aware safety assessment and NORMAL/TURBO execution policy engine."""

    def assess_action(self, action: AgentAction, require_confirmation: bool = True) -> Tuple[bool, RiskLevel, str]:
        desc = (action.description or "").lower()
        text_param = str(action.params.get("text", "")).lower()
        target_param = str(action.params.get("target", "")).lower()
        url_param = str(action.params.get("url", "")).lower()
        combined = f"{desc} {text_param} {target_param} {url_param}"

        # Block dangerous system-level hotkeys
        if action.action_type == ActionType.HOTKEY:
            keys = tuple(str(k).lower().strip() for k in action.params.get("keys", []))
            if keys in BLOCKED_HOTKEYS:
                return False, RiskLevel.BLOCKED, f"Blocked system hotkey: {'+'.join(keys)}"

        # Block suspicious credential/security-disable commands
        if re.search(r"(disable\s+defender|turn\s+off\s+antivirus|keylog|dump\s+password)", combined):
            return False, RiskLevel.BLOCKED, "Action blocked by safety policy."

        # Context-aware URL navigation safety:
        # Navigating to a benign URL whose path contains words like 'add_remove_elements' is NOT destructive deletion,
        # whereas navigating to checkout/payment/login/account-deletion/admin URLs IS high-risk.
        if action.action_type == ActionType.OPEN_URL:
            if _is_sensitive_url(url_param):
                return True, RiskLevel.HIGH, "Sensitive URL navigation detected; explicit approval required."
            # Strip the URL itself (and harmless path slug) before inspecting description for sensitive intent
            desc_without_url = desc.replace(url_param, " ") if url_param else desc
            desc_without_url = re.sub(r"add[_\s-]?remove[_\s-]?elements", " ", desc_without_url)
            if any(kw in desc_without_url for kw in SENSITIVE_KEYWORDS):
                return True, RiskLevel.HIGH, "Sensitive navigation intent detected; explicit approval required."
            if require_confirmation:
                return True, RiskLevel.MEDIUM, "Navigation action requires confirmation when enabled."
            return False, RiskLevel.MEDIUM, "Allowed navigation action."

        # High-risk actions ALWAYS require explicit user approval (even in TURBO)
        # Note: includes target_param so clicking 'Delete' buttons is ALWAYS RiskLevel.HIGH!
        non_url_combined = f"{desc} {text_param} {target_param}"
        if any(kw in non_url_combined for kw in SENSITIVE_KEYWORDS):
            return True, RiskLevel.HIGH, "Sensitive action detected; explicit approval required."

        if action.action_type in (ActionType.TYPE_TEXT, ActionType.HOTKEY, ActionType.DRAG_DROP):
            if require_confirmation:
                return True, RiskLevel.MEDIUM, "Input/navigation action requires confirmation when enabled."
            return False, RiskLevel.MEDIUM, "Allowed input/navigation action."

        if action.action_type in (ActionType.CLICK, ActionType.RIGHT_CLICK, ActionType.DOUBLE_CLICK):
            return False, RiskLevel.LOW, "Allowed click action."

        return False, RiskLevel.LOW, "Allowed low-risk action."

    def evaluate_policy(
        self,
        action: AgentAction,
        execution_mode: ExecutionMode = ExecutionMode.NORMAL,
        require_confirmation: bool = True,
    ) -> Tuple[PolicyDecision, RiskLevel, str]:
        """Single source of truth deciding whether an action is auto-run, requires approval, or is denied."""
        req_approval, risk, reason = self.assess_action(action, require_confirmation=require_confirmation)

        if risk == RiskLevel.BLOCKED:
            return "deny", risk, reason

        # High-risk / sensitive actions ALWAYS require approval regardless of mode
        if risk == RiskLevel.HIGH:
            return "require_approval", risk, reason

        if execution_mode == ExecutionMode.TURBO:
            if action.action_type in TURBO_AUTO_ACTIONS:
                return "auto", risk, "Auto-approved by Turbo execution policy."
            return "require_approval", risk, "Action requires approval even in Turbo mode."

        # NORMAL mode
        if req_approval:
            return "require_approval", risk, reason
        return "auto", risk, reason
