from __future__ import annotations
import time
from typing import Any, Optional
from .action_registry import ActionRegistry
from .app_discovery import get_app_registry
from .controller import ALLOWED_APPS, normalize_allowed_app, urls_equivalent
from .providers import AIProviderManager, extract_json_object
from .schemas import (
    ActionType,
    AdaptivePlan,
    AgentAction,
    FailureCategory,
    GoalPredicateItem,
    GoalPredicateType,
    IntentType,
    ParsedIntent,
    PlanStage,
    RiskLevel,
    StageStatus,
    StrategyType,
    TargetCategory,
    WorldStateSnapshot,
)
from .strategy_selector import StrategySelector
from .task_memory import TaskMemoryStore
from .world_state import WorldStateManager

_PLATFORM_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com/",
    "google": "https://www.google.com/",
    "github": "https://github.com/",
    "wikipedia": "https://www.wikipedia.org/",
}


def validate_adaptive_plan(plan: AdaptivePlan, registry: ActionRegistry) -> tuple[bool, list[str]]:
    """Strictly validate an AdaptivePlan before execution: unique IDs, valid DAG (no cycles), allowlisted actions, grounded apps."""
    errors: list[str] = []

    if plan.strategy in (StrategyType.STOP_UNSAFE, StrategyType.ASK_FOR_CLARIFICATION):
        executable = [s for s in plan.stages if s.action_type is not None and s.status == StageStatus.PENDING]
        if executable:
            errors.append(f"Strategy '{plan.strategy.value}' must not contain pending executable actions.")
        return (len(errors) == 0), errors

    stage_map: dict[str, PlanStage] = {}
    for idx, st in enumerate(plan.stages):
        if not st.stage_id or not st.stage_id.strip():
            errors.append(f"stage[{idx}]: empty stage_id.")
            continue
        if st.stage_id in stage_map:
            errors.append(f"Duplicate stage_id '{st.stage_id}'.")
            continue
        stage_map[st.stage_id] = st

        if not st.expected_result or not st.expected_result.strip():
            errors.append(f"Stage '{st.stage_id}': missing meaningful expected_result.")

        if st.target_application and not normalize_allowed_app(st.target_application):
            errors.append(f"Stage '{st.stage_id}': ungrounded/unsupported target_application '{st.target_application}'.")

        # No stage may be pre-marked COMPLETED during planning without independent execution evidence
        if st.status == StageStatus.COMPLETED:
            errors.append(f"Stage '{st.stage_id}': cannot be marked COMPLETED during planning without execution evidence.")

        if st.action_type is not None:
            if not registry.is_allowed(st.action_type):
                errors.append(f"Stage '{st.stage_id}': unsupported action_type '{st.action_type.value}'.")
            else:
                probe_act = AgentAction(
                    id=st.stage_id,
                    action_type=st.action_type,
                    params=dict(st.action_params),
                    description=st.description,
                    expected_result=st.expected_result,
                )
                ok_v, err_v = registry.validate_action(probe_act)
                if not ok_v:
                    errors.append(f"Stage '{st.stage_id}': {err_v}")

    # Validate dependency references
    for st in plan.stages:
        for dep in st.dependencies:
            if dep not in stage_map:
                errors.append(f"Stage '{st.stage_id}': dependency '{dep}' does not exist.")
            elif dep == st.stage_id:
                errors.append(f"Stage '{st.stage_id}': self-dependency detected.")

    # Detect circular dependencies via 3-color DFS (0=unvisited, 1=visiting, 2=done)
    color: dict[str, int] = {sid: 0 for sid in stage_map}

    def _has_cycle(sid: str) -> bool:
        color[sid] = 1
        for dep in stage_map[sid].dependencies:
            if dep not in color:
                continue
            if color[dep] == 1:
                return True
            if color[dep] == 0 and _has_cycle(dep):
                return True
        color[sid] = 2
        return False

    for sid in list(stage_map):
        if color[sid] == 0 and _has_cycle(sid):
            errors.append(f"Circular dependency detected involving stage '{sid}'.")
            break

    return (len(errors) == 0), errors


class AdaptivePlanner:
    """World-State-grounded Adaptive Planner building minimal, validated, multi-stage plans without duplicating execution."""

    def __init__(
        self,
        world_state: WorldStateManager,
        strategy_selector: StrategySelector,
        registry: ActionRegistry,
        task_memory: TaskMemoryStore,
        providers: Optional[AIProviderManager] = None,
        browser_adapter: Optional[Any] = None,
    ) -> None:
        self.world_state = world_state
        self.strategy_selector = strategy_selector
        self.registry = registry
        self.task_memory = task_memory
        self.providers = providers
        self.browser_adapter = browser_adapter

    def _memory_pressure(self) -> bool:
        if self.providers is None:
            return False
        try:
            return bool(self.providers.scheduler.get_status().get("memory_pressure", False))
        except Exception:
            return False

    def inspect_capabilities(self, snap: WorldStateSnapshot) -> dict[str, Any]:
        """Inspect actual runtime capabilities before planning (uses dynamic app discovery; never assumes CDP)."""
        discovered_ids = sorted({a.app_id for a in get_app_registry().list_apps()} | set(ALLOWED_APPS.keys()))
        return {
            "supported_apps": discovered_ids,
            "browser_running": snap.browser.running,
            "cdp_connected": bool(self.browser_adapter is not None and getattr(self.browser_adapter, "is_connected", False)),
            "uia_available": "uia" in snap.perception_sources or snap.uia_controls_count > 0,
            "foreground_app": snap.foreground_app,
            "visible_tabs": list(snap.browser.visible_tab_titles),
            "memory_pressure": self._memory_pressure(),
        }

    def build_plan(
        self,
        goal_id: str,
        intent: ParsedIntent,
        predicates: list[GoalPredicateItem],
        world_state_snap: Optional[WorldStateSnapshot] = None,
    ) -> AdaptivePlan:
        """Build and validate a minimal, capability-aware, World-State-grounded AdaptivePlan removing already-verified stages."""
        # 1. Require fresh World State (never plan from stale snapshot)
        snap = world_state_snap
        if snap is None:
            snap = self.world_state.get_current_world_state(include_uia=False)
        elif snap.stale:
            snap = self.world_state.refresh_world_state(include_uia=False)

        # 1b. Capability check: reject unsupported desktop apps honestly before creating any invalid open_app stage
        rt = intent.resolved_target
        if rt is not None and rt.category == TargetCategory.DESKTOP_APP and not rt.supported:
            plan = AdaptivePlan(
                goal_id=goal_id,
                intent=intent,
                objective=intent.primary_goal,
                stages=[],
                strategy=StrategyType.ASK_FOR_CLARIFICATION,
                strategy_reason=rt.reason or f"Application '{rt.canonical_name}' is not supported.",
                constraints=list(intent.constraints),
                missing_information=[rt.reason],
                confidence=intent.confidence,
                requires_clarification=True,
                created_at=time.time(),
            )
            self.task_memory.record_plan(goal_id, plan)
            return plan

        # 2. Read ONLY this task's isolated memory
        mem = self.task_memory.get(goal_id)
        failed_steps = list(mem.failed_steps) if mem else []
        reuse = WorldStateManager.evaluate_app_reuse(intent, snap)

        # 3. Handle unsafe / clarification intents immediately without generating executable actions
        pre_strat = self.strategy_selector.select(
            intent=intent,
            world_state=snap,
            reuse_decision=reuse,
            failure_history=failed_steps,
            memory_pressure=self._memory_pressure(),
            stage_count=max(1, len(predicates)),
        )
        if pre_strat.strategy in (StrategyType.STOP_UNSAFE, StrategyType.ASK_FOR_CLARIFICATION):
            plan = AdaptivePlan(
                goal_id=goal_id,
                intent=intent,
                objective=intent.primary_goal,
                stages=[],
                strategy=pre_strat.strategy,
                strategy_reason=pre_strat.reason,
                constraints=list(intent.constraints),
                missing_information=[intent.clarification_question] if pre_strat.requires_clarification else [],
                confidence=intent.confidence,
                requires_clarification=pre_strat.requires_clarification,
                created_at=time.time(),
            )
            self.task_memory.record_plan(goal_id, plan)
            return plan

        # 4. Build minimal deterministic stages grounded in World State + Task Memory
        stages: list[PlanStage] = []
        last_stage_id: Optional[str] = None

        def _add_stage(
            description: str,
            *,
            target_app: str = "",
            action_type: Optional[ActionType] = None,
            action_params: Optional[dict[str, Any]] = None,
            expected_result: str,
            ver_reqs: list[str],
            risk: RiskLevel = RiskLevel.LOW,
            complexity: str = "low",
            status: StageStatus = StageStatus.PENDING,
            capability_limitation: str = "",
            depend_on_prev: bool = True,
        ) -> str:
            nonlocal last_stage_id
            sid = f"s{len(stages) + 1}"
            deps = [last_stage_id] if (depend_on_prev and last_stage_id is not None) else []
            stages.append(
                PlanStage(
                    stage_id=sid,
                    description=description,
                    intent_type=intent.intent_type,
                    target_application=target_app,
                    action_type=action_type,
                    action_params=dict(action_params or {}),
                    dependencies=deps,
                    expected_result=expected_result,
                    verification_requirements=ver_reqs,
                    risk_level=risk,
                    complexity=complexity,  # type: ignore[arg-type]
                    status=status,
                    capability_limitation=capability_limitation,
                )
            )
            last_stage_id = sid
            return sid

        # Stage A: Prerequisite application (reuse existing app when appropriate; launch only if not running)
        target_app = reuse.target_app or intent.target_application
        if target_app:
            app_already_verified = reuse.reuse_existing or any(
                p.kind == GoalPredicateType.WINDOW_VISIBLE and p.satisfied and str(p.params.get("app", "")).lower() == target_app
                for p in predicates
            )
            if not app_already_verified:
                _add_stage(
                    f"Launch {target_app}",
                    target_app=target_app,
                    action_type=ActionType.OPEN_APP,
                    action_params={"app": target_app},
                    expected_result=f"{target_app} window is visible",
                    ver_reqs=["uia_window_check"],
                    risk=RiskLevel.LOW,
                )

        # Stage B: URL Navigation (prune if already verified in fresh foreground Chrome OR this task's memory)
        url_pred = next((p for p in predicates if p.kind == GoalPredicateType.BROWSER_URL and p.params.get("url")), None)
        target_url = str(url_pred.params["url"]) if url_pred else ""
        if not target_url and intent.intent_type == IntentType.NAVIGATE and intent.target_content:
            target_url = intent.target_content
        if not target_url and intent.intent_type in (IntentType.SEARCH_WEB, IntentType.FIND_CONTENT):
            plats = [c.split(":", 1)[1].lower() for c in intent.constraints if c.startswith("platform:")]
            if plats and plats[0] in _PLATFORM_URLS:
                target_url = _PLATFORM_URLS[plats[0]]

        if target_url:
            url_satisfied = (
                (url_pred is not None and url_pred.satisfied)
                or (snap.browser.url_verified and urls_equivalent(target_url, snap.browser.active_url))
                or self.task_memory.has_verified_url(goal_id, target_url)
            )
            if not url_satisfied:
                _add_stage(
                    f"Navigate Chrome to {target_url}",
                    target_app="chrome",
                    action_type=ActionType.OPEN_URL,
                    action_params={"url": target_url},
                    expected_result=f"Chrome address bar verifies {target_url}",
                    ver_reqs=["uia_url_check"],
                    risk=RiskLevel.MEDIUM,
                )

        # Stage C: Search & inspect content (active when CDP connected; honest limitation when CDP disconnected)
        if intent.intent_type in (IntentType.SEARCH_WEB, IntentType.FIND_CONTENT) and not reuse.already_on_target:
            cdp_ready = bool(self.browser_adapter is not None and getattr(self.browser_adapter, "is_connected", False))
            _add_stage(
                f"Search and inspect results for '{intent.target_content}'",
                target_app="chrome",
                action_type=None,
                expected_result=f"Relevant results for '{intent.target_content}' observed",
                ver_reqs=["browser_dom_or_uia_content_check"],
                risk=RiskLevel.LOW,
                complexity="medium",
                status=StageStatus.PENDING if cdp_ready else StageStatus.BLOCKED,
                capability_limitation="" if cdp_ready else (
                    "Automated in-page search & result inspection requires Phase 3 Hybrid Browser Intelligence (DOM/CDP) connection; will not fabricate search results."
                ),
            )

        # Stage D: Unsatisfied UIA text readback
        for p in predicates:
            if p.kind == GoalPredicateType.TEXT_READBACK and not p.satisfied and p.params.get("text"):
                txt = str(p.params["text"])
                _add_stage(
                    f"Type requested text into {target_app or 'active editor'}",
                    target_app=target_app,
                    action_type=ActionType.TYPE_TEXT,
                    action_params={"text": txt},
                    expected_result=f"Text '{txt}' verified via UIA readback",
                    ver_reqs=["uia_text_readback"],
                    risk=RiskLevel.MEDIUM,
                )

        # Stage E: Unsatisfied UIA element count / delete transitions
        add_milestones = [
            p for p in predicates
            if not p.required_for_completion
            and not p.satisfied
            and p.kind == GoalPredicateType.UIA_ELEMENT_COUNT
            and str(p.params.get("name", "")).lower() == "delete"
        ]
        if add_milestones:
            _add_stage(
                f"Add {len(add_milestones)} element(s) via grounded UIA control",
                target_app="chrome",
                action_type=ActionType.CLICK_ELEMENT,
                action_params={"target": "Add Element", "control_type": "Button"},
                expected_result="Delete button count increases by 1 per click",
                ver_reqs=["uia_control_count_delta"],
                risk=RiskLevel.LOW,
                complexity="medium",
            )
        del_pred = next(
            (
                p for p in predicates
                if p.kind == GoalPredicateType.STATE_TRANSITION
                and not p.satisfied
                and str(p.params.get("target", "")).lower() == "delete"
            ),
            None,
        )
        if del_pred:
            _add_stage(
                "Delete 1 element via grounded UIA control (requires approval)",
                target_app="chrome",
                action_type=ActionType.CLICK_ELEMENT,
                action_params={"target": "Delete", "control_type": "Button", "occurrence_index": 0},
                expected_result="Delete button count decreases by 1",
                ver_reqs=["uia_control_count_delta"],
                risk=RiskLevel.HIGH,
                complexity="medium",
            )

        # 5. Finalize Strategy selection with actual remaining stage count
        final_strat = self.strategy_selector.select(
            intent=intent,
            world_state=snap,
            reuse_decision=reuse,
            failure_history=failed_steps,
            memory_pressure=self._memory_pressure(),
            stage_count=max(1, len(stages)),
        )

        plan = AdaptivePlan(
            goal_id=goal_id,
            intent=intent,
            objective=intent.primary_goal,
            stages=stages,
            strategy=final_strat.strategy,
            strategy_reason=final_strat.reason,
            constraints=list(intent.constraints),
            missing_information=[],
            confidence=intent.confidence,
            requires_clarification=final_strat.requires_clarification,
            created_at=time.time(),
        )

        # 6. Mandatory plan validation before returning
        valid, val_errors = validate_adaptive_plan(plan, self.registry)
        if not valid:
            raise ValueError("Adaptive plan validation failed: " + "; ".join(val_errors))

        self.task_memory.record_plan(goal_id, plan)
        return plan

    def replan_after_failure(
        self,
        goal_id: str,
        intent: ParsedIntent,
        predicates: list[GoalPredicateItem],
        failed_stage_id: str,
        failure_category: FailureCategory,
        error_msg: str,
        was_non_idempotent: bool = False,
    ) -> AdaptivePlan:
        """Bounded adaptive replanning: refreshes World State, preserves verified stages, guards non-idempotent timeouts."""
        self.task_memory.record_failure_classification(goal_id, failure_category.value)
        self.task_memory.add_replan_note(goal_id, f"Stage {failed_stage_id} failed ({failure_category.value}): {error_msg}")

        # Always capture fresh World State before replanning
        fresh_snap = self.world_state.refresh_world_state(include_uia=False)

        # Never blindly replay an uncertain non-idempotent action after timeout
        if was_non_idempotent and failure_category == FailureCategory.TIMEOUT:
            plan = AdaptivePlan(
                goal_id=goal_id,
                intent=intent,
                objective=intent.primary_goal,
                stages=[],
                strategy=StrategyType.ASK_FOR_CLARIFICATION,
                strategy_reason="Non-idempotent action timed out with uncertain outcome; refusing blind replay.",
                constraints=list(intent.constraints),
                missing_information=["Confirm whether the timed-out input already took effect before continuing."],
                confidence=0.3,
                requires_clarification=True,
                created_at=time.time(),
            )
            self.task_memory.record_plan(goal_id, plan)
            return plan

        # Policy denial -> stop unsafe immediately
        if failure_category == FailureCategory.POLICY_DENIED:
            plan = AdaptivePlan(
                goal_id=goal_id,
                intent=intent,
                objective=intent.primary_goal,
                stages=[],
                strategy=StrategyType.STOP_UNSAFE,
                strategy_reason=f"Stopped due to policy denial: {error_msg}",
                constraints=list(intent.constraints),
                confidence=0.0,
                requires_clarification=False,
                created_at=time.time(),
            )
            self.task_memory.record_plan(goal_id, plan)
            return plan

        # Rebuild remaining minimal plan from fresh World State & verified predicates (preserving completed work)
        return self.build_plan(goal_id, intent, predicates, world_state_snap=fresh_snap)

    async def repair_invalid_plan_once(
        self,
        plan: AdaptivePlan,
        validation_errors: list[str],
    ) -> AdaptivePlan:
        """Single bounded LLM repair attempt for an invalid AdaptivePlan (never loops infinitely)."""
        if self.providers is None:
            raise ValueError("Cannot repair invalid plan without text provider: " + "; ".join(validation_errors))
        if self._memory_pressure():
            await self.providers.scheduler.release_model(
                self.providers.settings.local_vision_model,
                self.providers.settings.ollama_endpoint,
            )
        prompt = (
            "Repair the following invalid plan stages into a compact JSON object "
            '{"stages": [{"stage_id": "s1", "description": "...", "target_application": "<discovered_app_id or empty>", '
            '"action_type": "open_app|open_url|click_element|type_text|wait|finish", "action_params": {}, '
            '"dependencies": [], "expected_result": "..."}]}.\n'
            f"Objective: {plan.objective}\n"
            f"Validation errors: {'; '.join(validation_errors)}"
        )
        res = await self.providers.chat(
            [{"role": "user", "content": prompt}],
            image_base64=None,
            json_mode=True,
            role="text",
            caller="AdaptivePlanner.repair_invalid_plan_once",
        )
        data = extract_json_object(str(res.get("content", "")))
        raw_stages = data.get("stages")
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ValueError("Plan repair failed: model did not return valid 'stages' list.")

        repaired_stages: list[PlanStage] = []
        for s in raw_stages[:6]:
            if not isinstance(s, dict):
                continue
            atype_raw = s.get("action_type")
            atype = ActionType(atype_raw) if atype_raw else None
            repaired_stages.append(
                PlanStage(
                    stage_id=str(s.get("stage_id", "")),
                    description=str(s.get("description", "")),
                    intent_type=plan.intent.intent_type,
                    target_application=str(s.get("target_application", "")),
                    action_type=atype,
                    action_params=dict(s.get("action_params") or {}),
                    dependencies=[str(d) for d in (s.get("dependencies") or [])],
                    expected_result=str(s.get("expected_result", "")),
                    risk_level=plan.intent.risk_level,
                    status=StageStatus.PENDING,
                )
            )
        repaired = plan.model_copy(update={"stages": repaired_stages, "created_at": time.time()})
        ok, errs = validate_adaptive_plan(repaired, self.registry)
        if not ok:
            raise ValueError("Repaired adaptive plan still invalid: " + "; ".join(errs))
        return repaired
