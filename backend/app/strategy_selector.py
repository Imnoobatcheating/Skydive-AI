from __future__ import annotations
import re
from typing import Any, Optional
from .schemas import (
    AppReuseDecision,
    IntentType,
    ParsedIntent,
    RiskLevel,
    StrategyDecision,
    StrategyType,
    WorldStateSnapshot,
)
from .world_state import WorldStateManager

_UNSAFE_INTENT_RE = re.compile(
    r"(disable\s+defender|turn\s+off\s+antivirus|keylog|dump\s+password|"
    r"powershell\.exe|cmd\.exe|format\s+c:|rm\s+-rf|bypass\s+approval)",
    re.IGNORECASE,
)


class StrategySelector:
    """Selects a safe, grounded execution strategy from Intent, fresh World State, App Reuse, failures, and resources."""

    def select(
        self,
        intent: ParsedIntent,
        world_state: WorldStateSnapshot,
        reuse_decision: Optional[AppReuseDecision] = None,
        failure_history: Optional[list[dict[str, Any]]] = None,
        memory_pressure: bool = False,
        stage_count: int = 1,
    ) -> StrategyDecision:
        # 1. Never select a strategy based on unverified stale World State
        if world_state.stale:
            return StrategyDecision(
                strategy=StrategyType.ASK_FOR_CLARIFICATION,
                reason="World State snapshot is stale; fresh observation is required before selecting a strategy.",
                safe_to_execute=False,
                requires_clarification=True,
            )

        # 2. Hard safety stop for blocked / unsafe intents (never bypasses SafetyEngine)
        if intent.risk_level == RiskLevel.BLOCKED or _UNSAFE_INTENT_RE.search(intent.primary_goal or ""):
            return StrategyDecision(
                strategy=StrategyType.STOP_UNSAFE,
                reason="Requested objective violates safety policy (blocked system/shell/security operation).",
                safe_to_execute=False,
                requires_clarification=False,
            )

        # 3. Ambiguous or unknown intent -> ask user instead of guessing
        if intent.requires_clarification or intent.intent_type == IntentType.UNKNOWN:
            return StrategyDecision(
                strategy=StrategyType.ASK_FOR_CLARIFICATION,
                reason=intent.clarification_question or "Intent is ambiguous; user clarification required.",
                safe_to_execute=False,
                requires_clarification=True,
            )

        reuse = reuse_decision or WorldStateManager.evaluate_app_reuse(intent, world_state)
        pressure_note = " (conservative mode: memory pressure detected)" if memory_pressure else ""
        fail_note = f" (adapting after {len(failure_history)} prior failure(s))" if failure_history else ""

        # 4. Read-only inspection
        if intent.intent_type == IntentType.READ_CONTENT:
            return StrategyDecision(
                strategy=StrategyType.READ_AND_EXTRACT,
                reason=f"Read-only content inspection selected{pressure_note}.",
                reuse_decision=reuse,
                safe_to_execute=True,
            )

        # 5. Search / find content
        if intent.intent_type in (IntentType.SEARCH_WEB, IntentType.FIND_CONTENT):
            if reuse.already_on_target:
                return StrategyDecision(
                    strategy=StrategyType.REUSE_EXISTING_APP,
                    reason=f"{reuse.reason}{pressure_note}",
                    reuse_decision=reuse,
                    safe_to_execute=True,
                )
            return StrategyDecision(
                strategy=StrategyType.SEARCH_AND_INSPECT,
                reason=f"Search & inspect strategy selected ({reuse.reason}){fail_note}{pressure_note}.",
                reuse_decision=reuse,
                safe_to_execute=True,
            )

        # 6. Multi-stage workflow
        if intent.intent_type == IntentType.MULTI_STEP_TASK or stage_count >= 2:
            return StrategyDecision(
                strategy=StrategyType.MULTI_STAGE_WORKFLOW,
                reason=f"Multi-stage workflow selected ({stage_count} stage(s); {reuse.reason}){fail_note}{pressure_note}.",
                reuse_decision=reuse,
                safe_to_execute=True,
            )

        # 7. Direct URL navigation
        if intent.intent_type == IntentType.NAVIGATE:
            if reuse.already_on_target:
                return StrategyDecision(
                    strategy=StrategyType.REUSE_EXISTING_APP,
                    reason=f"{reuse.reason}{pressure_note}",
                    reuse_decision=reuse,
                    safe_to_execute=True,
                )
            return StrategyDecision(
                strategy=StrategyType.NAVIGATE_TO_TARGET,
                reason=f"Direct navigation strategy ({reuse.reason}){fail_note}{pressure_note}.",
                reuse_decision=reuse,
                safe_to_execute=True,
            )

        # 8. Open application
        if intent.intent_type == IntentType.OPEN_APPLICATION:
            if reuse.reuse_existing:
                return StrategyDecision(
                    strategy=StrategyType.REUSE_EXISTING_APP,
                    reason=f"{reuse.reason}{pressure_note}",
                    reuse_decision=reuse,
                    safe_to_execute=True,
                )
            return StrategyDecision(
                strategy=StrategyType.OPEN_APPLICATION,
                reason=f"Launch allowlisted application '{reuse.target_app}'{pressure_note}.",
                reuse_decision=reuse,
                safe_to_execute=True,
            )

        # 9. Desktop interaction / file operation (approval still enforced by SafetyEngine)
        if reuse.reuse_existing:
            return StrategyDecision(
                strategy=StrategyType.REUSE_EXISTING_APP,
                reason=f"Interact with running app ({reuse.reason}){fail_note}{pressure_note}.",
                reuse_decision=reuse,
                safe_to_execute=True,
            )
        return StrategyDecision(
            strategy=StrategyType.MULTI_STAGE_WORKFLOW,
            reason=f"Structured workflow selected for {intent.intent_type.value}{fail_note}{pressure_note}.",
            reuse_decision=reuse,
            safe_to_execute=True,
        )
