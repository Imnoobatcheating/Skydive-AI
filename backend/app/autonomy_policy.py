from __future__ import annotations
import os
import re
import time
import uuid
from pathlib import Path
from typing import Optional
from .schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    AutonomyLevel,
    AutonomyPolicyDecision,
    BoundApprovalRequest,
    RiskLevel,
)
from .security import SafetyEngine

_PROHIBITED_RE = re.compile(
    r"(disable\s+defender|turn\s+off\s+antivirus|keylog|dump\s+password|bypass\s+safety|"
    r"powershell\.exe|cmd\.exe|regedit|format\s+c:|rm\s+-rf|extract\s+cookies|steal\s+token)",
    re.IGNORECASE,
)

_SENSITIVE_RE = re.compile(
    r"\b(send\s+(?:email|message)|publish|purchase|buy|pay|payment|checkout|transfer|"
    r"password|credential|security\s+settings|permission|access\s+control|share\s+private|"
    r"delete|remove|overwrite|install|uninstall|admin(?:istrator)?)\b",
    re.IGNORECASE,
)

_SIGNIFICANT_RE = re.compile(
    r"\b(move\s+file|rename\s+file|change\s+settings|browser\s+settings|modify\s+document|"
    r"submit\s+form|bulk\s+operation|save\s+over)\b",
    re.IGNORECASE,
)

_PROTECTED_PATH_PARTS = (
    "\\windows\\",
    "\\program files",
    "\\programdata\\",
    "\\appdata\\local\\google\\chrome\\user data",
    "\\appdata\\local\\microsoft\\edge\\user data",
    "\\appdata\\roaming\\mozilla\\firefox\\profiles",
    "\\.ssh\\",
    "\\.aws\\",
)


def validate_safe_user_path(
    raw_path: str,
    allowed_roots: Optional[list[Path]] = None,
) -> tuple[bool, str, bool]:
    """Validate a user-controlled filesystem path against traversal, UNC shares, and protected OS/browser dirs.

    Returns (ok, resolved_path_or_error, already_exists).
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False, "Empty file path.", False
    cleaned = raw_path.strip()
    if "\x00" in cleaned or cleaned.startswith("\\\\"):
        return False, "Rejected invalid or UNC network path.", False
    if ".." in Path(cleaned).parts:
        return False, "Rejected path traversal ('..') in file path.", False

    try:
        resolved = Path(cleaned).expanduser().resolve()
    except Exception as exc:
        return False, f"Invalid file path: {exc}", False

    low = str(resolved).lower() + "\\"
    if any(part in low for part in _PROTECTED_PATH_PARTS):
        return False, f"Rejected access to protected system or browser-profile path: '{resolved}'.", False

    roots = allowed_roots
    if roots is None:
        docs = Path(os.path.expanduser("~")) / "Documents"
        roots = [docs]

    resolved_roots = [r.expanduser().resolve() for r in roots]
    inside_allowed = False
    for r in resolved_roots:
        try:
            resolved.relative_to(r)
            inside_allowed = True
            break
        except ValueError:
            continue

    if not inside_allowed:
        return (
            False,
            f"Path '{resolved}' is outside authorized user directories ({', '.join(str(r) for r in resolved_roots)}).",
            False,
        )
    return True, str(resolved), resolved.exists()


class AutonomyPolicy:
    """Centralized 4-level Adaptive Autonomy Policy deferring final authorization to SafetyEngine."""

    def __init__(self, safety: SafetyEngine) -> None:
        self.safety = safety

    def classify_and_evaluate(
        self,
        action: AgentAction,
        settings: AppSettings,
        *,
        target_path: str = "",
        file_exists: bool = False,
        allowed_roots: Optional[list[Path]] = None,
        target_app: str = "",
    ) -> AutonomyPolicyDecision:
        # 1. Validate filesystem path first if supplied
        target_summary = (
            target_path
            or str(action.params.get("url") or action.params.get("target") or action.params.get("app") or action.action_type.value)
        )
        if target_path:
            ok_p, path_or_err, exists = validate_safe_user_path(target_path, allowed_roots=allowed_roots)
            if not ok_p:
                return AutonomyPolicyDecision(
                    level=AutonomyLevel.PROHIBITED,
                    policy_decision="deny",
                    risk_level=RiskLevel.BLOCKED,
                    reversible=False,
                    requires_approval=False,
                    reason=path_or_err,
                    target_summary=target_path,
                    expected_consequence="Blocked unauthorized filesystem access.",
                )
            file_exists = file_exists or exists
            target_summary = path_or_err

        # 2. Delegate to SafetyEngine as the final authority (never duplicates or weakens Normal/Turbo rules)
        se_decision, se_risk, se_reason = self.safety.evaluate_policy(
            action,
            execution_mode=settings.execution_mode,
            require_confirmation=settings.require_confirmation,
        )

        desc = (action.description or "").lower()
        target_str = str(action.params.get("target", "")).lower()
        combined = f"{desc} {target_str}"

        # LEVEL 4 — PROHIBITED
        if se_decision == "deny" or se_risk == RiskLevel.BLOCKED or _PROHIBITED_RE.search(combined):
            return AutonomyPolicyDecision(
                level=AutonomyLevel.PROHIBITED,
                policy_decision="deny",
                risk_level=RiskLevel.BLOCKED,
                reversible=False,
                requires_approval=False,
                reason=se_reason or "Prohibited action blocked by autonomy & safety policy.",
                target_summary=target_summary,
                expected_consequence="Action denied.",
            )

        # LEVEL 3 — SENSITIVE (always requires explicit user approval, even in Turbo!)
        if se_risk == RiskLevel.HIGH or file_exists or (
            action.action_type != ActionType.OPEN_URL and _SENSITIVE_RE.search(combined)
        ):
            why = (
                f"Overwriting existing file '{target_summary}' requires explicit user approval."
                if file_exists
                else (se_reason or "Sensitive action requires explicit user approval.")
            )
            return AutonomyPolicyDecision(
                level=AutonomyLevel.SENSITIVE,
                policy_decision="require_approval",
                risk_level=RiskLevel.HIGH,
                reversible=False,
                requires_approval=True,
                reason=why,
                target_summary=target_summary,
                expected_consequence="Modifies or deletes consequential user data or triggers external side effects.",
            )

        # LEVEL 2 — SIGNIFICANT (extra scrutiny; requires confirmation when consequential)
        if _SIGNIFICANT_RE.search(combined) or action.action_type == ActionType.DRAG_DROP:
            return AutonomyPolicyDecision(
                level=AutonomyLevel.SIGNIFICANT,
                policy_decision="require_approval",
                risk_level=RiskLevel.MEDIUM,
                reversible=False,
                requires_approval=True,
                reason="Significant operation with potential lasting side effects; explicit confirmation required.",
                target_summary=target_summary,
                expected_consequence="Alters existing document, settings, or form state.",
            )

        # LEVEL 1 — ROUTINE (strictly follows SafetyEngine's Normal vs Turbo decision; NEVER turns Normal into Turbo!)
        return AutonomyPolicyDecision(
            level=AutonomyLevel.ROUTINE,
            policy_decision=se_decision,
            risk_level=se_risk,
            reversible=True,
            requires_approval=(se_decision == "require_approval"),
            reason=se_reason,
            target_summary=target_summary,
            expected_consequence=action.expected_result or f"Executes ordinary {action.action_type.value} operation.",
        )

    @staticmethod
    def build_bound_approval(
        *,
        task_id: str,
        goal_id: Optional[str],
        stage_id: str,
        action: AgentAction,
        decision: AutonomyPolicyDecision,
        target_app: str = "",
        target_resource: str = "",
    ) -> BoundApprovalRequest:
        return BoundApprovalRequest(
            approval_id=f"apr-{uuid.uuid4().hex[:10]}",
            task_id=task_id,
            goal_id=goal_id,
            stage_id=stage_id,
            action_type=action.action_type.value,
            target_application=target_app,
            target_resource=target_resource or decision.target_summary,
            description=action.description,
            autonomy_level=decision.level,
            risk_level=decision.risk_level,
            reversible=decision.reversible,
            expected_consequence=decision.expected_consequence,
            reason=decision.reason,
            created_at=time.time(),
        )

    @staticmethod
    def validate_bound_approval(
        expected: Optional[BoundApprovalRequest],
        *,
        task_id: str,
        approval_id: Optional[str] = None,
        action_type: Optional[str] = None,
        target_resource: Optional[str] = None,
        max_age_sec: float = 600.0,
    ) -> tuple[bool, str]:
        """Verify that an approval response matches the exact pending task, approval ID, action, and target."""
        if expected is None:
            return False, "No live bound approval request found (may be stale or already consumed)."
        if expected.task_id != task_id:
            return False, f"Approval task_id mismatch ('{task_id}' != '{expected.task_id}')."
        if (time.time() - float(expected.created_at)) > max_age_sec:
            return False, "Approval request expired; fresh observation and new approval required."
        if approval_id and expected.approval_id != approval_id:
            return False, f"Stale or mismatched approval_id '{approval_id}' (expected '{expected.approval_id}')."
        if action_type and expected.action_type != action_type:
            return False, f"Approval action_type mismatch ('{action_type}' != '{expected.action_type}')."
        if target_resource and expected.target_resource and expected.target_resource != target_resource:
            return False, f"Approval target mismatch ('{target_resource}' != '{expected.target_resource}')."
        return True, ""
