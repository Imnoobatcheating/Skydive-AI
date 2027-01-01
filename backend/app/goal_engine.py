from __future__ import annotations
import re
import time
import uuid
from typing import Any, Optional
from .adaptive_planner import AdaptivePlanner
from .agent import APP_WINDOW_HINTS, MAX_OPEN_URL_RETRIES, NON_IDEMPOTENT_ACTIONS, AgentCore, classify_failure, sanitize_untrusted_text
from .controller import compare_browser_urls, normalize_url, urls_equivalent
from .database import Database
from .desktop_intelligence import DesktopIntelligence
from .intent_engine import IntentEngine
from .schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    ExecutionPlan,
    FailureCategory,
    GoalBudget,
    GoalPredicateItem,
    GoalPredicateType,
    GoalState,
    StrategyType,
    TaskBoundaries,
    TaskStatus,
    VisualObservation,
)
from .strategy_selector import StrategySelector
from .task_memory import TaskMemoryStore
from .vision import count_matching_controls
from .world_state import WorldStateManager

GOAL_VALID_TRANSITIONS: dict[GoalState, set[GoalState]] = {
    GoalState.IDLE: {GoalState.ANALYZING, GoalState.CANCELLED},
    GoalState.ANALYZING: {
        GoalState.PLANNING,
        GoalState.VERIFYING,
        GoalState.EXECUTING,
        GoalState.PAUSED,
        GoalState.COMPLETED,
        GoalState.FAILED,
        GoalState.CANCELLED,
        GoalState.INTERRUPTED,
    },
    GoalState.PLANNING: {
        GoalState.EXECUTING,
        GoalState.REPLANNING,
        GoalState.WAITING_FOR_APPROVAL,
        GoalState.PAUSED,
        GoalState.FAILED,
        GoalState.CANCELLED,
        GoalState.INTERRUPTED,
    },
    GoalState.EXECUTING: {
        GoalState.VERIFYING,
        GoalState.RECOVERING,
        GoalState.WAITING_FOR_APPROVAL,
        GoalState.PAUSED,
        GoalState.FAILED,
        GoalState.CANCELLED,
        GoalState.INTERRUPTED,
    },
    GoalState.VERIFYING: {
        GoalState.ANALYZING,
        GoalState.PLANNING,
        GoalState.RECOVERING,
        GoalState.REPLANNING,
        GoalState.COMPLETED,
        GoalState.PAUSED,
        GoalState.FAILED,
        GoalState.CANCELLED,
        GoalState.INTERRUPTED,
    },
    GoalState.RECOVERING: {
        GoalState.ANALYZING,
        GoalState.EXECUTING,
        GoalState.VERIFYING,
        GoalState.REPLANNING,
        GoalState.WAITING_FOR_APPROVAL,
        GoalState.PAUSED,
        GoalState.FAILED,
        GoalState.CANCELLED,
        GoalState.INTERRUPTED,
    },
    GoalState.REPLANNING: {
        GoalState.ANALYZING,
        GoalState.PLANNING,
        GoalState.EXECUTING,
        GoalState.PAUSED,
        GoalState.FAILED,
        GoalState.CANCELLED,
        GoalState.INTERRUPTED,
    },
    GoalState.WAITING_FOR_APPROVAL: {
        GoalState.ANALYZING,
        GoalState.EXECUTING,
        GoalState.PAUSED,
        GoalState.CANCELLED,
        GoalState.FAILED,
        GoalState.INTERRUPTED,
    },
    GoalState.PAUSED: {GoalState.ANALYZING, GoalState.CANCELLED, GoalState.INTERRUPTED},
    GoalState.INTERRUPTED: {GoalState.ANALYZING, GoalState.CANCELLED},
    GoalState.COMPLETED: {GoalState.IDLE},
    GoalState.FAILED: {GoalState.ANALYZING, GoalState.IDLE, GoalState.CANCELLED},
    GoalState.CANCELLED: {GoalState.IDLE},
}

_NUMBER_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_ORDINAL_WORDS: dict[int, str] = {
    1: "First",
    2: "Second",
    3: "Third",
    4: "Fourth",
    5: "Fifth",
}


def validate_goal_transition(from_state: GoalState, to_state: GoalState) -> None:
    if from_state == to_state:
        return
    allowed = GOAL_VALID_TRANSITIONS.get(from_state, set())
    if to_state not in allowed:
        raise ValueError(f"Illegal goal state transition: {from_state.value} -> {to_state.value}")


def _parse_int_token(tok: str) -> Optional[int]:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return _NUMBER_WORDS.get(t)


def parse_goal_request(request: str) -> tuple[str, list[GoalPredicateItem]]:
    """Normalize a user goal request into an objective and measurable success predicates."""
    normalized = " ".join((request or "").strip().split())
    low = normalized.lower()
    predicates: list[GoalPredicateItem] = []

    def _add(
        kind: GoalPredicateType,
        label: str,
        params: dict[str, Any],
        required: bool = True,
    ) -> None:
        predicates.append(
            GoalPredicateItem(
                id=f"p{len(predicates) + 1}",
                kind=kind,
                label=label,
                params=params,
                required_for_completion=required,
            )
        )

    # 1. Browser URL detection
    url_match = re.search(r"https?://[^\s\"'<>),]+", normalized)
    url = url_match.group(0).rstrip(".,;:") if url_match else ""
    if url or "chrome" in low or "browser" in low:
        _add(GoalPredicateType.WINDOW_VISIBLE, "Chrome opened", {"app": "chrome"}, required=True)
    if url:
        clean_url = url.replace("https://", "").replace("http://", "").rstrip("/")
        _add(
            GoalPredicateType.BROWSER_URL,
            f"Correct URL verified ({clean_url})",
            {"url": url, "url_contains": clean_url},
            required=True,
        )

    # 2. Add/Delete elements count pattern (e.g. "add 3 elements and delete 1", "add three elements and delete one")
    add_match = re.search(r"\badd\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+elements?\b", low)
    del_match = re.search(r"\b(?:delete|remove)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:elements?|delete\s+buttons?|items?)?\b", low)
    add_n = _parse_int_token(add_match.group(1)) if add_match else None
    del_n = _parse_int_token(del_match.group(1)) if del_match else None

    if add_n and add_n > 0:
        for i in range(1, min(add_n, 10) + 1):
            ord_label = _ORDINAL_WORDS.get(i, f"Element #{i}")
            _add(
                GoalPredicateType.UIA_ELEMENT_COUNT,
                f"{ord_label} element added",
                {"name": "Delete", "control_type": "Button", "min_count": i},
                required=False,
            )
        if del_n and del_n > 0:
            final_cnt = max(0, add_n - del_n)
            _add(
                GoalPredicateType.STATE_TRANSITION,
                f"Delete {del_n} element" + ("s" if del_n != 1 else ""),
                {"action_type": "click_element", "target": "Delete", "delta": -1, "min_hits": del_n},
                required=True,
            )
            _add(
                GoalPredicateType.UIA_ELEMENT_COUNT,
                f"Verify final Delete count equals {final_cnt}",
                {"name": "Delete", "control_type": "Button", "count": final_cnt},
                required=True,
            )
        else:
            _add(
                GoalPredicateType.UIA_ELEMENT_COUNT,
                f"Verify final Delete count equals {add_n}",
                {"name": "Delete", "control_type": "Button", "count": add_n},
                required=True,
            )

    # 3. Allowlisted desktop apps
    if "notepad" in low:
        _add(GoalPredicateType.WINDOW_VISIBLE, "Notepad opened", {"app": "notepad"}, required=True)
    if "calculator" in low or re.search(r"\bcalc\b", low):
        _add(GoalPredicateType.WINDOW_VISIBLE, "Calculator opened", {"app": "calc"}, required=True)
    if "mspaint" in low or re.search(r"\bpaint\b", low):
        _add(GoalPredicateType.WINDOW_VISIBLE, "Paint opened", {"app": "mspaint"}, required=True)

    # 4. Text entry / UIA readback pattern
    quoted = re.search(r"(?:type|enter|write|input)\s+[\"']([^\"']+)[\"']", normalized, re.IGNORECASE)
    if not quoted and ("notepad" in low):
        quoted = re.search(r"[\"']([^\"']+)[\"']", normalized)
    if quoted:
        text_val = quoted.group(1)
        _add(
            GoalPredicateType.TEXT_READBACK,
            f'Verify text "{text_val}" via UIA readback',
            {"text": text_val},
            required=True,
        )

    # 5. Specific UI element click pattern when not covered above
    click_match = re.search(r"\bclick\s+(?:the\s+)?[\"']?([A-Za-z0-9 _-]{2,30}?)[\"']?\s+(menu|button|tab)\b", normalized, re.IGNORECASE)
    if click_match and not add_n:
        target_name = click_match.group(1).strip()
        _add(
            GoalPredicateType.STATE_TRANSITION,
            f"Click '{target_name}' verified",
            {"action_type": "click_element", "target": target_name, "min_hits": 1},
            required=True,
        )

    # 6. Fallback measurable predicate so empty goals can never vacuously pass
    if not predicates:
        _add(
            GoalPredicateType.STATE_TRANSITION,
            "Goal action transition verified",
            {"min_hits": 1},
            required=True,
        )

    return normalized, predicates


class GoalEvaluator:
    """Evidence-based evaluator checking GoalPredicateItems strictly against fresh desktop observations."""

    @staticmethod
    def evaluate_predicate(
        obs: VisualObservation,
        pred: GoalPredicateItem,
        step_history: list[dict[str, Any]],
    ) -> GoalPredicateItem:
        updated = pred.model_copy(deep=True)
        now = time.time()
        obs_id = obs.observation_id or ""
        p = updated.params

        if updated.kind == GoalPredicateType.WINDOW_VISIBLE:
            app = str(p.get("app", "")).lower()
            title_sub = str(p.get("title_contains", "")).lower()
            hints = APP_WINDOW_HINTS.get(app, (app,)) if app else ((title_sub,) if title_sub else ())
            wins = [str(w.get("title", "")) for w in obs.visible_windows]
            active_title = str((obs.active_window or {}).get("title", ""))
            if active_title and active_title not in wins:
                wins.insert(0, active_title)
            matched = next((w for w in wins if any(h and h in w.lower() for h in hints)), None)
            if matched:
                updated.satisfied = True
                updated.evidence = f"Visible window '{matched}' detected"
                updated.verification_method = "uia_window_check"
                updated.confidence = 0.96
                updated.verified_at = now
                updated.observation_id = obs_id
            else:
                updated.satisfied = False
                updated.evidence = f"No visible window matching {list(hints)}"
                updated.verification_method = "uia_window_check"
                updated.confidence = 0.0
                updated.observation_id = obs_id
            return updated

        if updated.kind == GoalPredicateType.BROWSER_URL:
            target_url = str(p.get("url") or p.get("url_contains") or "")
            # Allow same-domain redirect matching once a verified OPEN_URL for this target has already executed
            nav_executed = any(
                s.get("status") == "completed"
                and (s.get("action") or {}).get("action_type") == ActionType.OPEN_URL.value
                and urls_equivalent(str(((s.get("action") or {}).get("params") or {}).get("url", "")), target_url)
                for s in step_history
            )
            matched, match_type, detail = compare_browser_urls(
                target_url, obs.browser_url or "", allow_redirect=nav_executed
            )
            if matched:
                updated.satisfied = True
                updated.evidence = detail
                updated.verification_method = "uia_url_check" if match_type == "exact" else "uia_url_redirect_check"
                updated.confidence = 0.98 if match_type == "exact" else 0.92
                updated.verified_at = now
                updated.observation_id = obs_id
            else:
                updated.satisfied = False
                updated.evidence = detail
                updated.verification_method = "uia_url_check"
                updated.confidence = 0.0
                updated.observation_id = obs_id
            return updated

        if updated.kind == GoalPredicateType.UIA_ELEMENT_EXISTS:
            name = str(p.get("name", ""))
            ctype = p.get("control_type")
            cnt = count_matching_controls(obs, name, ctype) if name else 0
            if cnt >= 1:
                updated.satisfied = True
                updated.evidence = f"UIA found {cnt} visible enabled '{name}' control(s)"
                updated.verification_method = "uia_element_exists"
                updated.confidence = 0.97
                updated.verified_at = now
                updated.observation_id = obs_id
            else:
                updated.satisfied = False
                updated.evidence = f"No visible enabled UIA control '{name}' found"
                updated.verification_method = "uia_element_exists"
                updated.confidence = 0.0
                updated.observation_id = obs_id
            return updated

        if updated.kind == GoalPredicateType.UIA_ELEMENT_COUNT:
            name = str(p.get("name", ""))
            ctype = p.get("control_type")
            actual = count_matching_controls(obs, name, ctype) if name else 0
            ok = True
            checks: list[str] = []
            if "count" in p and p["count"] is not None:
                exp = int(p["count"])
                checks.append(f"== {exp}")
                ok = ok and (actual == exp)
            if "min_count" in p and p["min_count"] is not None:
                mn = int(p["min_count"])
                checks.append(f">= {mn}")
                ok = ok and (actual >= mn)
            if "max_count" in p and p["max_count"] is not None:
                mx = int(p["max_count"])
                checks.append(f"<= {mx}")
                ok = ok and (actual <= mx)
            if not checks:
                ok = False
            if ok:
                updated.satisfied = True
                updated.evidence = f"UIA '{name}' count = {actual} (expected {' & '.join(checks)})"
                updated.verification_method = "uia_control_count"
                updated.confidence = 0.98
                updated.verified_at = now
                updated.observation_id = obs_id
            else:
                updated.satisfied = False
                updated.evidence = f"UIA '{name}' count = {actual}, expected {' & '.join(checks) or 'criteria'}"
                updated.verification_method = "uia_control_count"
                updated.confidence = 0.0
                updated.observation_id = obs_id
            return updated

        if updated.kind == GoalPredicateType.TEXT_READBACK:
            expected_text = str(p.get("text", ""))
            actual_text = obs.focused_text or ""
            if not actual_text:
                for el in obs.elements:
                    if el.source == "uia" and el.control_type in ("Document", "Edit") and el.value:
                        actual_text = el.value
                        break
            norm_exp = expected_text.replace("\r\n", "\n").replace("\r", "\n")
            norm_act = actual_text.replace("\r\n", "\n").replace("\r", "\n")
            if norm_exp and norm_act and norm_exp in norm_act:
                updated.satisfied = True
                updated.evidence = f"UIA readback verified text ({len(expected_text)} chars)"
                updated.verification_method = "uia_text_readback"
                updated.confidence = 0.98
                updated.verified_at = now
                updated.observation_id = obs_id
            elif expected_text and obs.ocr_available and obs.ocr_text and expected_text in obs.ocr_text:
                updated.satisfied = True
                updated.evidence = f"OCR readback verified text ({len(expected_text)} chars)"
                updated.verification_method = "ocr_readback"
                updated.confidence = 0.85
                updated.verified_at = now
                updated.observation_id = obs_id
            else:
                updated.satisfied = False
                updated.evidence = "Expected text not found in UIA or OCR readback"
                updated.verification_method = "uia_text_readback"
                updated.confidence = 0.0
                updated.observation_id = obs_id
            return updated

        if updated.kind == GoalPredicateType.STATE_TRANSITION:
            req_action = str(p.get("action_type", "")).lower()
            req_target = str(p.get("target", "")).lower()
            req_delta = p.get("delta")
            min_hits = int(p.get("min_hits", 1))
            hits = 0
            for step in step_history:
                if step.get("status") != "completed":
                    continue
                res = step.get("result") or {}
                ver = res.get("verification") or {}
                if not ver.get("verified"):
                    continue
                act = step.get("action") or {}
                if req_action and str(act.get("action_type", "")).lower() != req_action:
                    continue
                if req_target:
                    tval = str((act.get("params") or {}).get("target", "")).lower()
                    if req_target != tval and req_target not in str(act.get("description", "")).lower():
                        continue
                if req_delta is not None:
                    dspec = act.get("expected_control_delta") or {}
                    if dspec.get("delta") != int(req_delta):
                        continue
                hits += 1
            if hits >= min_hits:
                updated.satisfied = True
                updated.evidence = f"Verified {hits}/{min_hits} matching state transition(s)"
                updated.verification_method = "verified_step_transition"
                updated.confidence = 0.95
                updated.verified_at = now
                updated.observation_id = obs_id
            else:
                updated.satisfied = False
                updated.evidence = f"Observed {hits}/{min_hits} verified matching transition(s)"
                updated.verification_method = "verified_step_transition"
                updated.confidence = 0.0
                updated.observation_id = obs_id
            return updated

        updated.satisfied = False
        updated.evidence = "Unsupported predicate type"
        return updated

    @classmethod
    def evaluate_all(
        cls,
        obs: VisualObservation,
        predicates: list[GoalPredicateItem],
        step_history: list[dict[str, Any]],
    ) -> tuple[bool, list[GoalPredicateItem], list[dict[str, Any]]]:
        """Evaluate every predicate against fresh observation; invalidate stale assumptions if environment changed."""
        if not predicates:
            return False, [], []

        evaluated: list[GoalPredicateItem] = []
        # First pass: evaluate parent context (WINDOW_VISIBLE, BROWSER_URL) to detect unexpected desktop shifts
        context_valid = True
        for pred in predicates:
            res = cls.evaluate_predicate(obs, pred, step_history)
            if pred.kind in (GoalPredicateType.WINDOW_VISIBLE, GoalPredicateType.BROWSER_URL) and not res.satisfied:
                context_valid = False
            # Preserve verified intermediate milestones ONLY while parent window/URL context remains valid
            if (
                not pred.required_for_completion
                and pred.satisfied
                and pred.verified_at > 0
                and context_valid
                and not res.satisfied
            ):
                evaluated.append(pred)
            else:
                evaluated.append(res)

        # If parent window/URL context broke unexpectedly, invalidate milestone assumptions too
        if not context_valid:
            for item in evaluated:
                if not item.required_for_completion and item.kind == GoalPredicateType.UIA_ELEMENT_COUNT:
                    item.satisfied = False
                    item.evidence = "Invalidated due to unexpected desktop/URL context change"
                    item.confidence = 0.0

        required_items = [p for p in evaluated if p.required_for_completion]
        all_required_ok = bool(required_items) and all(p.satisfied and p.evidence for p in required_items)
        evidence = [
            {
                "predicate_id": p.id,
                "label": p.label,
                "kind": p.kind.value,
                "required": p.required_for_completion,
                "satisfied": p.satisfied,
                "evidence": p.evidence,
                "verification_method": p.verification_method,
                "confidence": p.confidence,
                "observation_id": p.observation_id,
                "verified_at": p.verified_at,
            }
            for p in evaluated
        ]
        return all_required_ok, evaluated, evidence


def build_progress_checklist(predicates: list[GoalPredicateItem]) -> list[dict[str, Any]]:
    """Build an evidence-backed progress checklist (never fabricated percentages)."""
    return [
        {
            "id": p.id,
            "label": p.label,
            "done": bool(p.satisfied),
            "required": bool(p.required_for_completion),
            "evidence": p.evidence,
            "verification_method": p.verification_method,
            "confidence": p.confidence,
            "observation_id": p.observation_id,
        }
        for p in predicates
    ]


def validate_and_ground_plan_metadata(
    plan: ExecutionPlan,
    obs: Optional[VisualObservation],
    predicates: list[GoalPredicateItem],
) -> ExecutionPlan:
    """Validate/ground planner-suggested expected_control_delta and occurrence_index against UIA observations."""
    has_delete_goal = any(
        p.kind == GoalPredicateType.STATE_TRANSITION and str(p.params.get("target", "")).lower() == "delete"
        for p in predicates
    )
    has_add_remove_goal = any(
        p.kind == GoalPredicateType.UIA_ELEMENT_COUNT and str(p.params.get("name", "")).lower() == "delete"
        for p in predicates
    )

    grounded_steps: list[AgentAction] = []
    for raw_step in plan.steps:
        step = raw_step.model_copy(deep=True)
        # Validate any model-proposed expected_control_delta strictly
        if step.expected_control_delta is not None:
            d = step.expected_control_delta
            if (
                not isinstance(d, dict)
                or not isinstance(d.get("name"), str)
                or not d["name"].strip()
                or d.get("delta") not in (-1, 1)
            ):
                step.expected_control_delta = None

        if step.action_type == ActionType.CLICK_ELEMENT:
            target = str(step.params.get("target", "")).strip()
            tlow = target.lower()

            # Validate any model-proposed occurrence_index against live UIA count
            if "occurrence_index" in step.params and step.params["occurrence_index"] is not None:
                try:
                    occ = int(step.params["occurrence_index"])
                except Exception:
                    occ = -1
                if occ < 0:
                    step.params.pop("occurrence_index", None)
                elif obs is not None:
                    cnt = count_matching_controls(obs, target, step.params.get("control_type"))
                    if cnt > 0 and occ >= cnt:
                        step.params.pop("occurrence_index", None)
                    else:
                        step.params["occurrence_index"] = occ
                else:
                    step.params["occurrence_index"] = occ

            # Attach grounded expected_control_delta for verified Add/Delete controls
            if tlow == "add element" and has_add_remove_goal:
                step.params.setdefault("control_type", "Button")
                step.expected_control_delta = {"name": "Delete", "control_type": "Button", "delta": 1}
            elif tlow == "delete" and (has_delete_goal or has_add_remove_goal):
                step.params.setdefault("control_type", "Button")
                step.expected_control_delta = {"name": "Delete", "control_type": "Button", "delta": -1}
                # Safely disambiguate identical Delete buttons ONLY when explicitly part of a delete-element goal
                if step.params.get("occurrence_index") is None:
                    if obs is None or count_matching_controls(obs, "Delete", "Button") >= 1:
                        step.params["occurrence_index"] = 0

        grounded_steps.append(step)

    return ExecutionPlan(
        goal=plan.goal,
        reasoning=plan.reasoning,
        stop_condition=plan.stop_condition,
        steps=grounded_steps,
    )


def _summarize_observation(obs: VisualObservation) -> dict[str, Any]:
    return {
        "observation_id": obs.observation_id,
        "captured_at": obs.captured_at,
        "active_window": obs.active_window.get("title", ""),
        "browser_url": obs.browser_url,
        "control_counts": obs.control_counts,
        "perception_sources": obs.perception_sources,
        "uia_elements_count": sum(1 for e in obs.elements if e.source == "uia"),
        "dialogs": obs.dialogs,
    }


def _collect_task_steps(db: Database, task_id: Optional[str]) -> list[dict[str, Any]]:
    if not task_id:
        return []
    t = db.get_task(task_id)
    return list(t.get("steps", [])) if t else []


class GoalEngine:
    """First-class bounded Goal Mode engine reusing AgentCore.run_task_hybrid, ActionRegistry, SafetyEngine, and SQLite."""

    def __init__(
        self,
        db: Database,
        agent: AgentCore,
        desktop_intel: DesktopIntelligence,
        world_state: Optional[WorldStateManager] = None,
        intent_engine: Optional[IntentEngine] = None,
        task_memory: Optional[TaskMemoryStore] = None,
        strategy_selector: Optional[StrategySelector] = None,
        adaptive_planner: Optional[AdaptivePlanner] = None,
        browser_perception: Optional[Any] = None,
        interaction_engine: Optional[Any] = None,
    ) -> None:
        self.db = db
        self.agent = agent
        self.desktop_intel = desktop_intel
        self.world_state = world_state or WorldStateManager(desktop_intel, agent.registry.vision)
        self.intent_engine = intent_engine or IntentEngine(agent.providers)
        self.task_memory = task_memory or TaskMemoryStore()
        self.strategy_selector = strategy_selector or StrategySelector()
        self.adaptive_planner = adaptive_planner or AdaptivePlanner(
            world_state=self.world_state,
            strategy_selector=self.strategy_selector,
            registry=agent.registry,
            task_memory=self.task_memory,
            providers=agent.providers,
        )
        self.browser_perception = browser_perception
        self.interaction_engine = interaction_engine
        self.active_goal_id: Optional[str] = None
        self.paused_goals: set[str] = set()
        self._step_history_cache: dict[str, list[dict[str, Any]]] = {}

    def _transition(self, goal_id: str, new_state: GoalState, detail: str = "") -> GoalState:
        row = self.db.get_goal(goal_id)
        if not row:
            raise ValueError(f"Goal '{goal_id}' not found.")
        cur = GoalState(row["state"])
        validate_goal_transition(cur, new_state)
        self.db.update_goal(goal_id, state=new_state.value)
        if cur != new_state:
            self.db.log_audit(
                "goal_state_transition",
                f"Goal {goal_id[:8]}: {cur.value} -> {new_state.value}" + (f" ({detail})" if detail else ""),
                {"goal_id": goal_id, "from": cur.value, "to": new_state.value},
            )
        return new_state

    def _checkpoint(
        self,
        goal_id: str,
        state: GoalState,
        task_id: Optional[str],
        actions_executed: int,
        replan_attempts: int,
        recovery_attempts: int,
        predicates: list[GoalPredicateItem],
        reason: str,
    ) -> None:
        preds_dump = [p.model_dump() for p in predicates]
        prog = build_progress_checklist(predicates)
        self.db.save_goal_checkpoint(
            goal_id=goal_id,
            state=state.value,
            task_id=task_id,
            actions_executed=actions_executed,
            replan_attempts=replan_attempts,
            recovery_attempts=recovery_attempts,
            predicates=preds_dump,
            progress=prog,
            reason=reason,
        )

    def create_goal(
        self,
        request: str,
        settings: AppSettings,
        budget: Optional[GoalBudget] = None,
        predicates: Optional[list[GoalPredicateItem]] = None,
    ) -> dict[str, Any]:
        normalized, parsed_preds = parse_goal_request(request)
        final_preds = predicates if predicates else parsed_preds
        b = budget or GoalBudget()
        intent = self.intent_engine.classify_deterministic(request)
        goal = self.db.create_goal(
            original_request=request,
            normalized_objective=normalized,
            execution_mode=settings.execution_mode.value,
            predicates=[p.model_dump() for p in final_preds],
            progress=build_progress_checklist(final_preds),
            budget=b.model_dump(),
            state=GoalState.IDLE.value,
        )
        self.task_memory.create(
            task_id=goal["id"],
            user_goal=normalized,
            intent=intent,
            active_application=intent.target_application,
        )
        self.db.log_audit(
            "goal_created",
            f"Created goal {goal['id'][:8]}: {normalized[:80]} ({len(final_preds)} predicate(s), intent={intent.intent_type.value})",
            {"goal_id": goal["id"], "execution_mode": settings.execution_mode.value, "intent_type": intent.intent_type.value},
        )
        return goal

    def _build_remaining_work_prompt(
        self,
        objective: str,
        obs: VisualObservation,
        predicates: list[GoalPredicateItem],
    ) -> str:
        """Build a concise, focused next-subgoal prompt suitable for small local text models (e.g. qwen2.5:1.5b)."""
        unsatisfied = [p for p in predicates if not p.satisfied]
        # Focus the planner on the immediate next unsatisfied stage so 1.5B produces crisp valid JSON quickly.
        missing_app = next((p for p in unsatisfied if p.kind == GoalPredicateType.WINDOW_VISIBLE and p.params.get("app")), None)
        missing_url = next((p for p in unsatisfied if p.kind == GoalPredicateType.BROWSER_URL and p.params.get("url")), None)
        if missing_app and missing_url:
            return (
                f"Open {missing_app.params['app']} using open_app, then navigate to {missing_url.params['url']} using open_url."
            )
        if missing_url:
            return f"Navigate Chrome to {missing_url.params['url']} using open_url."
        if missing_app:
            missing_text = next((p for p in unsatisfied if p.kind == GoalPredicateType.TEXT_READBACK and p.params.get("text")), None)
            if missing_text:
                return f'Open {missing_app.params["app"]} using open_app and type "{missing_text.params["text"]}" using type_text.'
            return f"Open {missing_app.params['app']} using open_app."

        missing_text = next((p for p in unsatisfied if p.kind == GoalPredicateType.TEXT_READBACK and p.params.get("text")), None)
        if missing_text:
            return f'Type "{missing_text.params["text"]}" into the active editor using type_text.'

        add_milestones = [
            p for p in unsatisfied
            if not p.required_for_completion
            and p.kind == GoalPredicateType.UIA_ELEMENT_COUNT
            and str(p.params.get("name", "")).lower() == "delete"
            and p.params.get("min_count") is not None
        ]
        if add_milestones:
            cur_del = count_matching_controls(obs, "Delete", "Button")
            target_add = max(int(p.params["min_count"]) for p in add_milestones)
            need = max(1, target_add - cur_del)
            return (
                f"On the current page, click the 'Add Element' button {need} time(s) using click_element "
                f"with params {{\"target\": \"Add Element\", \"control_type\": \"Button\"}}."
            )

        del_pred = next(
            (
                p for p in unsatisfied
                if p.kind == GoalPredicateType.STATE_TRANSITION and str(p.params.get("target", "")).lower() == "delete"
            ),
            None,
        )
        if del_pred:
            return (
                'On the current page, click the "Delete" button once using click_element '
                'with params {"target": "Delete", "control_type": "Button"}.'
            )

        uia_controls = [
            f"{e.name} ({e.control_type})" for e in obs.elements if e.source == "uia" and e.visible and e.enabled
        ][:10]
        rem_labels = "; ".join(p.label for p in unsatisfied[:4])
        return (
            f"Goal: {objective}\n"
            f"Remaining: {rem_labels}\n"
            f"Active window: {obs.active_window.get('title', 'Unknown')}\n"
            f"Controls: {', '.join(uia_controls) or 'none'}\n"
            "Return valid JSON steps using open_app, open_url, click_element, or type_text."
        )

    def _prune_already_verified_steps(
        self,
        plan: ExecutionPlan,
        predicates: list[GoalPredicateItem],
        obs: VisualObservation,
        verified_urls: Optional[set[str]] = None,
    ) -> ExecutionPlan:
        """Remove redundant steps whose target predicate is already independently verified in the live observation."""
        verified_apps = {
            str(p.params.get("app", "")).lower()
            for p in predicates
            if p.kind == GoalPredicateType.WINDOW_VISIBLE and p.satisfied
        }
        v_urls = verified_urls or set()
        kept: list[AgentAction] = []
        seen_urls_in_plan: set[str] = set()
        for s in plan.steps:
            if s.action_type == ActionType.OPEN_APP and str(s.params.get("app", "")).lower() in verified_apps:
                continue
            if s.action_type == ActionType.OPEN_URL:
                req_url = str(s.params.get("url", ""))
                canon = normalize_url(req_url)["canonical"]
                # Skip duplicate OPEN_URL if already verified in this goal, already shown in Chrome, or duplicated in the same plan
                if canon and (
                    canon in v_urls
                    or canon in seen_urls_in_plan
                    or urls_equivalent(req_url, obs.browser_url or "")
                ):
                    continue
                if canon:
                    seen_urls_in_plan.add(canon)
            kept.append(s)
        return ExecutionPlan(goal=plan.goal, reasoning=plan.reasoning, stop_condition=plan.stop_condition, steps=kept)

    def _build_grounded_next_segment(
        self,
        objective: str,
        predicates: list[GoalPredicateItem],
        obs: VisualObservation,
    ) -> Optional[ExecutionPlan]:
        """Construct a bounded, schema-validated next step strictly for remaining verifiable predicates when the LLM returns a premature finish or redundant steps."""
        steps: list[AgentAction] = []

        # 1. Missing required window
        for p in predicates:
            if p.kind == GoalPredicateType.WINDOW_VISIBLE and not p.satisfied and p.params.get("app"):
                app = str(p.params["app"])
                steps.append(
                    AgentAction(
                        id=str(uuid.uuid4())[:8],
                        action_type=ActionType.OPEN_APP,
                        params={"app": app},
                        description=f"Open {app}",
                        expected_result=f"{app} window visible",
                    )
                )
                break

        # 2. Missing browser URL
        for p in predicates:
            if p.kind == GoalPredicateType.BROWSER_URL and not p.satisfied and p.params.get("url"):
                url = str(p.params["url"])
                steps.append(
                    AgentAction(
                        id=str(uuid.uuid4())[:8],
                        action_type=ActionType.OPEN_URL,
                        params={"url": url},
                        description=f"Navigate to {url}",
                        expected_result=f"Chrome navigates to {url}",
                    )
                )
                break

        if steps:
            return ExecutionPlan(goal=objective, reasoning="Grounded continuation for unsatisfied app/URL predicates.", steps=steps)

        # 3. Missing UIA text readback
        for p in predicates:
            if p.kind == GoalPredicateType.TEXT_READBACK and not p.satisfied and p.params.get("text"):
                txt = str(p.params["text"])
                steps.append(
                    AgentAction(
                        id=str(uuid.uuid4())[:8],
                        action_type=ActionType.TYPE_TEXT,
                        params={"text": txt},
                        description=f"Type requested text into active editor",
                        expected_result=f"Text '{txt}' verified via UIA readback",
                    )
                )
                return ExecutionPlan(goal=objective, reasoning="Grounded text entry for unsatisfied UIA readback predicate.", steps=steps)

        # 4. Unsatisfied add milestones -> click Add Element one at a time up to milestone max
        add_milestones = [
            p for p in predicates
            if not p.required_for_completion
            and not p.satisfied
            and p.kind == GoalPredicateType.UIA_ELEMENT_COUNT
            and str(p.params.get("name", "")).lower() == "delete"
            and p.params.get("min_count") is not None
        ]
        if add_milestones and count_matching_controls(obs, "Add Element", "Button") >= 1:
            current_del = count_matching_controls(obs, "Delete", "Button")
            target_add = max(int(p.params["min_count"]) for p in add_milestones)
            needed = max(0, target_add - current_del)
            for i in range(needed):
                steps.append(
                    AgentAction(
                        id=str(uuid.uuid4())[:8],
                        action_type=ActionType.CLICK_ELEMENT,
                        params={"target": "Add Element", "control_type": "Button"},
                        description=f"Click Add Element ({current_del + i + 1}/{target_add})",
                        expected_result="Delete button count increases by 1",
                        expected_control_delta={"name": "Delete", "control_type": "Button", "delta": 1},
                    )
                )
            if steps:
                return ExecutionPlan(goal=objective, reasoning="Grounded Add Element steps from live UIA count.", steps=steps)

        # 5. Unsatisfied delete transition or exact count reduction
        del_pred = next(
            (
                p for p in predicates
                if p.kind == GoalPredicateType.STATE_TRANSITION
                and not p.satisfied
                and str(p.params.get("target", "")).lower() == "delete"
            ),
            None,
        )
        final_count_pred = next(
            (
                p for p in predicates
                if p.required_for_completion
                and not p.satisfied
                and p.kind == GoalPredicateType.UIA_ELEMENT_COUNT
                and str(p.params.get("name", "")).lower() == "delete"
                and p.params.get("count") is not None
            ),
            None,
        )
        current_del = count_matching_controls(obs, "Delete", "Button")
        if (del_pred or final_count_pred) and current_del > 0:
            target_cnt = int(final_count_pred.params["count"]) if final_count_pred else max(0, current_del - 1)
            if current_del > target_cnt:
                for _ in range(current_del - target_cnt):
                    steps.append(
                        AgentAction(
                            id=str(uuid.uuid4())[:8],
                            action_type=ActionType.CLICK_ELEMENT,
                            params={"target": "Delete", "control_type": "Button", "occurrence_index": 0},
                            description="Click Delete button to remove 1 element",
                            expected_result="Delete button count decreases by 1",
                            expected_control_delta={"name": "Delete", "control_type": "Button", "delta": -1},
                        )
                    )
                return ExecutionPlan(goal=objective, reasoning="Grounded Delete step from live UIA count.", steps=steps)
            if current_del < target_cnt and count_matching_controls(obs, "Add Element", "Button") >= 1:
                for _ in range(target_cnt - current_del):
                    steps.append(
                        AgentAction(
                            id=str(uuid.uuid4())[:8],
                            action_type=ActionType.CLICK_ELEMENT,
                            params={"target": "Add Element", "control_type": "Button"},
                            description="Click Add Element to reach target count",
                            expected_result="Delete button count increases by 1",
                            expected_control_delta={"name": "Delete", "control_type": "Button", "delta": 1},
                        )
                    )
                return ExecutionPlan(goal=objective, reasoning="Grounded Add Element recovery from live UIA count.", steps=steps)

        return None

    def _enrich_goal_response(self, goal_id: str) -> dict[str, Any]:
        g = self.db.get_goal(goal_id)
        if not g:
            return {"status": "not_found", "message": "Goal not found."}
        tid = g.get("task_id")
        g["pending_approval"] = self.agent.pending_approvals.get(tid) if tid else None
        return g

    async def run_goal(
        self,
        goal_id: str,
        settings: AppSettings,
        verify_visual: bool = True,
        resuming_approved_task: bool = False,
    ) -> dict[str, Any]:
        """Execute a bounded Goal Mode loop reusing run_task_hybrid until independently verified or safely stopped."""
        row = self.db.get_goal(goal_id)
        if not row:
            return {"status": "not_found", "message": "Goal not found."}

        budget = GoalBudget(**(row.get("budget") or {}))
        predicates = [GoalPredicateItem(**p) for p in row.get("predicates", [])]
        actions_executed = int(row.get("actions_executed", 0))
        replan_attempts = int(row.get("replan_attempts", 0))
        recovery_attempts = int(row.get("recovery_attempts", 0))
        task_id: Optional[str] = row.get("task_id")
        objective = str(row["normalized_objective"])
        step_history = list(self._step_history_cache.get(goal_id, []))
        if task_id:
            existing_ids = {s.get("id") for s in step_history}
            for s in _collect_task_steps(self.db, task_id):
                if s.get("id") not in existing_ids:
                    step_history.append(s)

        deadline = time.monotonic() + float(budget.max_duration_sec)
        self.active_goal_id = goal_id
        self.paused_goals.discard(goal_id)
        verified_urls: set[str] = set()
        url_attempts: dict[str, int] = {}

        # Ensure isolated task memory & intent context for this goal
        mem = self.task_memory.get(goal_id)
        if mem is None:
            intent = self.intent_engine.classify_deterministic(str(row.get("original_request") or objective))
            mem = self.task_memory.create(goal_id, objective, intent=intent, active_application=intent.target_application)
        intent = mem.intent or self.intent_engine.classify_deterministic(str(row.get("original_request") or objective))

        # Clarification gate: never fabricate goals/actions for ambiguous requests with no concrete predicates
        has_concrete_predicate = any(p.kind != GoalPredicateType.STATE_TRANSITION or p.params.get("target") for p in predicates)
        if intent.requires_clarification and not has_concrete_predicate:
            self._transition(goal_id, GoalState.ANALYZING, "intent_clarification_check")
            self._transition(goal_id, GoalState.PAUSED, "clarification_required")
            self.db.update_goal(
                goal_id,
                error=intent.clarification_question or "Request is ambiguous; clarification required.",
                stop_reason="clarification_required",
                resumable=False,
            )
            return self._enrich_goal_response(goal_id)

        # Seed already-verified URLs from completed step history (strictly scoped to this goal)
        for s in step_history:
            if s.get("status") == "completed" and (s.get("action") or {}).get("action_type") == ActionType.OPEN_URL.value:
                if ((s.get("result") or {}).get("verification") or {}).get("verified"):
                    c = normalize_url(str(((s.get("action") or {}).get("params") or {}).get("url", "")))["canonical"]
                    if c:
                        verified_urls.add(c)
                        self.task_memory.record_verified_url(goal_id, c)

        try:
            while True:
                # 1. Check Emergency Stop, pause, cancellation, and budgets
                if self.agent.emergency_stop.is_stopped:
                    self._transition(goal_id, GoalState.CANCELLED, "emergency_stop")
                    self.db.update_goal(
                        goal_id,
                        error="Emergency stop is active.",
                        stop_reason="emergency_stop",
                        resumable=False,
                    )
                    return self._enrich_goal_response(goal_id)

                if goal_id in self.paused_goals:
                    self._transition(goal_id, GoalState.PAUSED, "user_paused")
                    self._checkpoint(goal_id, GoalState.PAUSED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "user_paused")
                    self.db.update_goal(goal_id, stop_reason="paused", resumable=True)
                    return self._enrich_goal_response(goal_id)

                if time.monotonic() > deadline:
                    self._transition(goal_id, GoalState.FAILED, "duration_budget_exhausted")
                    self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "duration_budget_exhausted")
                    self.db.update_goal(
                        goal_id,
                        error=f"Goal duration budget ({budget.max_duration_sec}s) reached.",
                        stop_reason="duration_budget_exhausted",
                        resumable=True,
                    )
                    return self._enrich_goal_response(goal_id)

                if actions_executed >= budget.max_actions:
                    self._transition(goal_id, GoalState.FAILED, "action_budget_exhausted")
                    self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "action_budget_exhausted")
                    self.db.update_goal(
                        goal_id,
                        error=f"Maximum action budget ({budget.max_actions}) reached.",
                        stop_reason="action_budget_exhausted",
                        resumable=True,
                    )
                    return self._enrich_goal_response(goal_id)

                # 2. ANALYZING: refresh World State + App Reuse Intelligence + Adaptive Plan & Strategy
                self._transition(goal_id, GoalState.ANALYZING, "observe_and_evaluate")
                adaptive_plan = None
                try:
                    ws = self.world_state.refresh_world_state(include_uia=False)
                    reuse = self.world_state.evaluate_app_reuse(intent, ws)
                    self.task_memory.set_context(
                        goal_id,
                        active_application=reuse.target_app or ws.foreground_app,
                        reuse_decision=reuse,
                    )
                    adaptive_plan = self.adaptive_planner.build_plan(
                        goal_id=goal_id,
                        intent=intent,
                        predicates=predicates,
                        world_state_snap=ws,
                    )
                except Exception:
                    adaptive_plan = None

                if adaptive_plan is not None and adaptive_plan.strategy == StrategyType.STOP_UNSAFE:
                    self._transition(goal_id, GoalState.FAILED, "strategy_stop_unsafe")
                    self.db.update_goal(
                        goal_id,
                        error=adaptive_plan.strategy_reason or "Strategy stopped due to unsafe request.",
                        stop_reason="unsafe_strategy",
                        resumable=False,
                    )
                    return self._enrich_goal_response(goal_id)

                obs = self.agent.observe(include_ocr=False)
                # Brief bounded wait if browser URL just loaded and web page DOM buttons are still rendering
                if (
                    obs.browser_url
                    and any(p.kind == GoalPredicateType.UIA_ELEMENT_COUNT and not p.satisfied for p in predicates)
                    and not obs.control_counts
                    and not self.agent.emergency_stop.is_stopped
                ):
                    for _ in range(5):
                        time.sleep(0.5)
                        obs = self.agent.observe(include_ocr=False)
                        if obs.control_counts:
                            break
                self.agent.last_perception_sources = list(obs.perception_sources)
                all_ok, predicates, evidence = GoalEvaluator.evaluate_all(obs, predicates, step_history)
                progress = build_progress_checklist(predicates)
                obs_summary = _summarize_observation(obs)
                self.db.update_goal(
                    goal_id,
                    predicates=[p.model_dump() for p in predicates],
                    progress=progress,
                    current_observation=obs_summary,
                    evidence=evidence,
                    actions_executed=actions_executed,
                    replan_attempts=replan_attempts,
                    recovery_attempts=recovery_attempts,
                )

                # 3. Independent final verification before claiming COMPLETED
                if all_ok:
                    self._transition(goal_id, GoalState.VERIFYING, "independent_final_verification")
                    final_obs = self.agent.observe(include_ocr=False)
                    final_ok, predicates, evidence = GoalEvaluator.evaluate_all(final_obs, predicates, step_history)
                    progress = build_progress_checklist(predicates)
                    self.db.update_goal(
                        goal_id,
                        predicates=[p.model_dump() for p in predicates],
                        progress=progress,
                        current_observation=_summarize_observation(final_obs),
                        evidence=evidence,
                    )
                    if final_ok:
                        self._transition(goal_id, GoalState.COMPLETED, "all_predicates_verified")
                        self._checkpoint(goal_id, GoalState.COMPLETED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "goal_completed")
                        self.db.update_goal(
                            goal_id,
                            current_action=None,
                            error="",
                            stop_reason="goal_verified_complete",
                            resumable=False,
                        )
                        return self._enrich_goal_response(goal_id)
                    # Environment changed between check and final verify -> keep going
                    continue

                # 4. If resuming an approved pending task, run it directly via run_task_hybrid
                if resuming_approved_task and task_id and task_id in self.agent.pending_approvals:
                    resuming_approved_task = False
                    self._transition(goal_id, GoalState.EXECUTING, "execute_approved_task")
                else:
                    # 5. PLANNING / REPLANNING for remaining unsatisfied predicates
                    cur_state = GoalState(self.db.get_goal(goal_id)["state"])
                    if task_id is None:
                        self._transition(goal_id, GoalState.PLANNING, "initial_plan")
                    else:
                        if replan_attempts >= budget.max_replans:
                            self._transition(goal_id, GoalState.FAILED, "replan_budget_exhausted")
                            self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "replan_budget_exhausted")
                            self.db.update_goal(
                                goal_id,
                                error=f"Maximum replanning budget ({budget.max_replans}) exhausted before all predicates were satisfied.",
                                stop_reason="replan_budget_exhausted",
                                resumable=True,
                            )
                            return self._enrich_goal_response(goal_id)
                        replan_attempts += 1
                        if cur_state != GoalState.REPLANNING:
                            self._transition(goal_id, GoalState.VERIFYING, "check_before_replan")
                            self._transition(goal_id, GoalState.REPLANNING, f"replan={replan_attempts}")
                        self._transition(goal_id, GoalState.PLANNING, f"replan={replan_attempts}")

                    prompt = self._build_remaining_work_prompt(objective, obs, predicates)
                    desk_ctx = self.desktop_intel.build_planner_context()
                    try:
                        plan = await self.agent.create_plan(prompt, image_base64=None, desktop_context=desk_ctx)
                    except Exception as exc:
                        err_str = str(exc)
                        cat = classify_failure(err_str)
                        if cat == FailureCategory.RESOURCE_PRESSURE:
                            await self.agent.providers.scheduler.release_model(
                                settings.local_vision_model, settings.ollama_endpoint
                            )
                        self._transition(goal_id, GoalState.FAILED, f"planning_failed:{cat.value}")
                        self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, f"planning_failed:{cat.value}")
                        self.db.update_goal(
                            goal_id,
                            replan_attempts=replan_attempts,
                            error=f"Planning failed ({cat.value}): {err_str}",
                            stop_reason=cat.value,
                            resumable=cat in (FailureCategory.RESOURCE_PRESSURE, FailureCategory.TIMEOUT, FailureCategory.MODEL_UNAVAILABLE),
                        )
                        return self._enrich_goal_response(goal_id)

                    plan = self._prune_already_verified_steps(plan, predicates, obs, verified_urls=verified_urls)
                    plan = validate_and_ground_plan_metadata(plan, obs, predicates)

                    # Enforce bounded OPEN_URL retry cap across goal replans
                    for s in plan.steps:
                        if s.action_type == ActionType.OPEN_URL:
                            req_u = str(s.params.get("url", ""))
                            canon_u = normalize_url(req_u)["canonical"]
                            if canon_u and url_attempts.get(canon_u, 0) >= (1 + MAX_OPEN_URL_RETRIES):
                                self._transition(goal_id, GoalState.FAILED, "navigation_retry_exhausted")
                                self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "navigation_retry_exhausted")
                                self.db.update_goal(
                                    goal_id,
                                    replan_attempts=replan_attempts,
                                    error=f"Navigation retry budget exhausted for '{req_u}' after {url_attempts[canon_u]} attempt(s).",
                                    stop_reason="navigation_retry_exhausted",
                                    resumable=True,
                                )
                                return self._enrich_goal_response(goal_id)

                    # If LLM returned empty steps or premature FINISH while measurable predicates remain unsatisfied,
                    # derive grounded continuation steps for remaining verifiable predicates (still going through ActionRegistry & SafetyEngine!).
                    only_finish = not plan.steps or all(s.action_type == ActionType.FINISH for s in plan.steps)
                    if only_finish:
                        grounded_plan = self._build_grounded_next_segment(objective, predicates, obs)
                        if grounded_plan and grounded_plan.steps:
                            plan = validate_and_ground_plan_metadata(grounded_plan, obs, predicates)
                        else:
                            self._transition(goal_id, GoalState.FAILED, "no_executable_steps_remaining")
                            self.db.update_goal(
                                goal_id,
                                replan_attempts=replan_attempts,
                                error="Planner returned no executable actions while required goal predicates remain unsatisfied.",
                                stop_reason="no_progress_possible",
                                resumable=True,
                            )
                            return self._enrich_goal_response(goal_id)

                    # Validate every step through ActionRegistry before creating task
                    for idx_s, s in enumerate(plan.steps):
                        ok_v, err_v = self.agent.registry.validate_action(s)
                        if not ok_v:
                            self._transition(goal_id, GoalState.FAILED, f"validation_failed:{idx_s}")
                            self.db.update_goal(
                                goal_id,
                                replan_attempts=replan_attempts,
                                error=f"Plan action {idx_s} failed validation: {err_v}",
                                stop_reason="validation_failed",
                                resumable=False,
                            )
                            return self._enrich_goal_response(goal_id)

                    task = self.db.create_task(
                        goal=objective,
                        plan=plan.model_dump(),
                        execution_mode=settings.execution_mode.value,
                    )
                    task_id = task["id"]
                    self.db.update_goal(
                        goal_id,
                        task_id=task_id,
                        replan_attempts=replan_attempts,
                        current_action=plan.steps[0].model_dump() if plan.steps else None,
                    )
                    self._transition(goal_id, GoalState.EXECUTING, f"task={task_id[:8]}")

                # 6. Execute via existing Hybrid Autonomous Agent (reuses SafetyEngine, ActionRegistry, EmergencyStop, verify_step, recover_step)
                remaining_actions = max(1, budget.max_actions - actions_executed)
                remaining_time = max(1.0, deadline - time.monotonic())
                seg_bounds = TaskBoundaries(
                    max_actions=remaining_actions,
                    max_duration_sec=remaining_time,
                    max_recovery_attempts_per_step=budget.max_recovery_attempts_per_step,
                    max_replan_attempts=0,  # GoalEngine owns bounded replanning across segments
                )
                exec_res = await self.agent.run_task_hybrid(
                    task_id,
                    settings,
                    boundaries=seg_bounds,
                    verify_visual=verify_visual,
                )

                actions_executed += int(exec_res.get("actions_executed", 0))
                recovery_attempts += int(exec_res.get("recovery_attempts", 0))

                # Collect newly executed verified steps for STATE_TRANSITION predicates, URL tracking & Task Memory
                self.world_state.mark_stale("post_segment_execution")
                existing_ids = {s.get("id") for s in step_history}
                for s in _collect_task_steps(self.db, task_id):
                    if s.get("id") not in existing_ids:
                        step_history.append(s)
                        act_d = s.get("action") or {}
                        res_d = s.get("result") or {}
                        self.task_memory.record_step(
                            goal_id,
                            int(s.get("step_index", 0)),
                            str(act_d.get("action_type", "")),
                            str(s.get("status", "")),
                            str((res_d.get("verification") or {}).get("reason", "")),
                            details=res_d,
                        )
                        if act_d.get("action_type") == ActionType.OPEN_URL.value:
                            req_u = str((act_d.get("params") or {}).get("url", ""))
                            canon_u = normalize_url(req_u)["canonical"]
                            if canon_u and not (res_d.get("result") or {}).get("skipped_duplicate"):
                                url_attempts[canon_u] = url_attempts.get(canon_u, 0) + 1
                            if s.get("status") == "completed" and (res_d.get("verification") or {}).get("verified") and canon_u:
                                verified_urls.add(canon_u)
                                self.task_memory.record_verified_url(goal_id, req_u)
                self._step_history_cache[goal_id] = step_history

                status = exec_res.get("status")
                if status == TaskStatus.AWAITING_APPROVAL.value:
                    self._transition(goal_id, GoalState.WAITING_FOR_APPROVAL, "awaiting_user_approval")
                    self._checkpoint(goal_id, GoalState.WAITING_FOR_APPROVAL, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "awaiting_approval")
                    self.db.update_goal(
                        goal_id,
                        actions_executed=actions_executed,
                        recovery_attempts=recovery_attempts,
                        current_action=(exec_res.get("approval") or {}).get("action"),
                        stop_reason="awaiting_approval",
                        resumable=True,
                    )
                    return self._enrich_goal_response(goal_id)

                if status == TaskStatus.PAUSED.value:
                    self._transition(goal_id, GoalState.PAUSED, "task_paused")
                    self._checkpoint(goal_id, GoalState.PAUSED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "paused")
                    self.db.update_goal(
                        goal_id,
                        actions_executed=actions_executed,
                        recovery_attempts=recovery_attempts,
                        stop_reason="paused",
                        resumable=True,
                    )
                    return self._enrich_goal_response(goal_id)

                if status == TaskStatus.CANCELLED.value:
                    self._transition(goal_id, GoalState.CANCELLED, "task_cancelled")
                    self.db.update_goal(
                        goal_id,
                        actions_executed=actions_executed,
                        recovery_attempts=recovery_attempts,
                        error=str(exec_res.get("message", "Cancelled.")),
                        stop_reason="cancelled",
                        resumable=False,
                    )
                    return self._enrich_goal_response(goal_id)

                # Observe after segment and update progress
                self._transition(goal_id, GoalState.VERIFYING, "post_segment_verify")
                post_obs = self.agent.observe(include_ocr=False)
                all_ok, predicates, evidence = GoalEvaluator.evaluate_all(post_obs, predicates, step_history)
                progress = build_progress_checklist(predicates)
                self.db.update_goal(
                    goal_id,
                    predicates=[p.model_dump() for p in predicates],
                    progress=progress,
                    current_observation=_summarize_observation(post_obs),
                    evidence=evidence,
                    actions_executed=actions_executed,
                    recovery_attempts=recovery_attempts,
                )
                self._checkpoint(goal_id, GoalState.VERIFYING, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "post_segment_verified")

                if all_ok:
                    self._transition(goal_id, GoalState.COMPLETED, "goal_verified")
                    self._checkpoint(goal_id, GoalState.COMPLETED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "goal_completed")
                    self.db.update_goal(
                        goal_id,
                        current_action=None,
                        error="",
                        stop_reason="goal_verified_complete",
                        resumable=False,
                    )
                    return self._enrich_goal_response(goal_id)

                if status == TaskStatus.FAILED.value:
                    err_msg = str(exec_res.get("message", "Step execution failed."))
                    rec = exec_res.get("recovery") or {}
                    ver_d = exec_res.get("verification") or {}
                    cat = classify_failure(err_msg, None, exec_res.get("result"))
                    self.task_memory.record_failure_classification(goal_id, cat.value)
                    self.task_memory.add_replan_note(goal_id, f"Segment failed ({cat.value}): {err_msg}")
                    # Never retry policy denials, user cancellations, unreadable URL uncertainty, or guarded non-idempotent timeouts!
                    if cat in (FailureCategory.POLICY_DENIED, FailureCategory.USER_CANCELLED):
                        self._transition(goal_id, GoalState.FAILED, cat.value)
                        self.db.update_goal(goal_id, error=err_msg, stop_reason=cat.value, resumable=False)
                        return self._enrich_goal_response(goal_id)
                    if ver_d.get("verification_method") == "uia_url_check" and ver_d.get("needs_user_help"):
                        self._transition(goal_id, GoalState.FAILED, "url_verification_uncertain")
                        self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "url_verification_uncertain")
                        self.db.update_goal(
                            goal_id,
                            error=err_msg,
                            stop_reason="url_verification_uncertain",
                            resumable=True,
                        )
                        return self._enrich_goal_response(goal_id)
                    if "navigation retry budget exhausted" in err_msg.lower():
                        self._transition(goal_id, GoalState.FAILED, "navigation_retry_exhausted")
                        self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "navigation_retry_exhausted")
                        self.db.update_goal(
                            goal_id,
                            error=err_msg,
                            stop_reason="navigation_retry_exhausted",
                            resumable=True,
                        )
                        return self._enrich_goal_response(goal_id)
                    if rec.get("strategy") == "non_idempotent_guard":
                        self._transition(goal_id, GoalState.FAILED, "non_idempotent_timeout_guard")
                        self._checkpoint(goal_id, GoalState.FAILED, task_id, actions_executed, replan_attempts, recovery_attempts, predicates, "non_idempotent_timeout_guard")
                        self.db.update_goal(
                            goal_id,
                            error=str(rec.get("reason", err_msg)),
                            stop_reason="non_idempotent_timeout_guard",
                            resumable=True,
                        )
                        return self._enrich_goal_response(goal_id)
                    if cat == FailureCategory.RESOURCE_PRESSURE:
                        self._transition(goal_id, GoalState.FAILED, "resource_pressure")
                        self.db.update_goal(goal_id, error=err_msg, stop_reason="resource_pressure", resumable=True)
                        return self._enrich_goal_response(goal_id)
                    # Otherwise loop back -> ANALYZING -> REPLANNING (bounded by max_replans)
                    continue

                # Segment completed all its steps, but required predicates are still unsatisfied -> loop back & replan
                continue
        finally:
            if self.active_goal_id == goal_id:
                self.active_goal_id = None

    async def approve_goal(self, goal_id: str, approved: bool, settings: AppSettings, verify_visual: bool = True) -> dict[str, Any]:
        row = self.db.get_goal(goal_id)
        if not row:
            return {"status": "not_found", "message": "Goal not found."}
        if row["state"] != GoalState.WAITING_FOR_APPROVAL.value:
            return {"status": "invalid_state", "message": f"Goal is not awaiting approval (state={row['state']})."}
        task_id = row.get("task_id")
        if not task_id or task_id not in self.agent.pending_approvals:
            return {"status": "stale_approval", "message": "No live pending approval found; use Safe Resume to re-observe and revalidate."}

        if not approved:
            self.agent.pending_approvals.pop(task_id, None)
            self.db.update_task(task_id, status=TaskStatus.CANCELLED.value, error="User denied action.")
            self._transition(goal_id, GoalState.CANCELLED, "user_denied")
            self.db.update_goal(goal_id, error="Action denied by user.", stop_reason="user_denied", resumable=False)
            return self._enrich_goal_response(goal_id)

        return await self.run_goal(goal_id, settings, verify_visual=verify_visual, resuming_approved_task=True)

    def pause_goal(self, goal_id: str) -> dict[str, Any]:
        row = self.db.get_goal(goal_id)
        if not row:
            return {"status": "not_found", "message": "Goal not found."}
        self.paused_goals.add(goal_id)
        if row.get("task_id"):
            self.agent.pause_task(row["task_id"])
        cur = GoalState(row["state"])
        if cur not in (GoalState.COMPLETED, GoalState.CANCELLED, GoalState.PAUSED, GoalState.IDLE):
            self._transition(goal_id, GoalState.PAUSED, "user_paused")
        self.db.update_goal(goal_id, stop_reason="paused", resumable=True)
        return self._enrich_goal_response(goal_id)

    def cancel_goal(self, goal_id: str) -> dict[str, Any]:
        row = self.db.get_goal(goal_id)
        if not row:
            return {"status": "not_found", "message": "Goal not found."}
        self.paused_goals.discard(goal_id)
        tid = row.get("task_id")
        if tid:
            self.agent.pending_approvals.pop(tid, None)
            self.db.update_task(tid, status=TaskStatus.CANCELLED.value, error="Cancelled by user.")
        cur = GoalState(row["state"])
        if cur not in (GoalState.COMPLETED, GoalState.CANCELLED):
            self._transition(goal_id, GoalState.CANCELLED, "user_cancelled")
        self.db.update_goal(goal_id, error="Cancelled by user.", stop_reason="cancelled", resumable=False)
        return self._enrich_goal_response(goal_id)

    async def safe_resume_goal(self, goal_id: str, settings: AppSettings, verify_visual: bool = True) -> dict[str, Any]:
        """Safely resume an interrupted/paused/failed goal: clears stale approvals, re-observes desktop, skips only independently verified predicates, never blindly replays uncertain non-idempotent actions."""
        if self.agent.emergency_stop.is_stopped:
            return {"status": "cancelled", "message": "Emergency stop is active."}
        row = self.db.get_goal(goal_id)
        if not row:
            return {"status": "not_found", "message": "Goal not found."}
        cur = GoalState(row["state"])
        if cur in (GoalState.COMPLETED, GoalState.CANCELLED):
            return {"status": cur.value, "message": f"Goal is already {cur.value} and cannot be resumed."}

        # Clear any stale approval from before restart (checkpoint never authorizes execution!)
        tid = row.get("task_id")
        if tid:
            self.agent.pending_approvals.pop(tid, None)
            self.agent.paused_tasks.discard(tid)

        # If previously stopped on an uncertain non-idempotent timeout, re-observe first;
        # do NOT blindly replay unless the live desktop confirms the state or user starts fresh.
        if row.get("stop_reason") == "non_idempotent_timeout_guard":
            obs = self.agent.observe(include_ocr=False)
            predicates = [GoalPredicateItem(**p) for p in row.get("predicates", [])]
            step_history = _collect_task_steps(self.db, tid)
            all_ok, evaluated, evidence = GoalEvaluator.evaluate_all(obs, predicates, step_history)
            self.db.update_goal(
                goal_id,
                predicates=[p.model_dump() for p in evaluated],
                progress=build_progress_checklist(evaluated),
                current_observation=_summarize_observation(obs),
                evidence=evidence,
            )
            if all_ok:
                self._transition(goal_id, GoalState.ANALYZING, "safe_resume_verify")
                self._transition(goal_id, GoalState.COMPLETED, "verified_on_resume")
                self.db.update_goal(goal_id, error="", stop_reason="goal_verified_complete", resumable=False)
                return self._enrich_goal_response(goal_id)
            self.db.log_audit(
                "goal_resume_blocked_non_idempotent",
                f"Safe resume refused blind replay of uncertain non-idempotent action for goal {goal_id[:8]}.",
                {"goal_id": goal_id},
            )
            return {
                **self._enrich_goal_response(goal_id),
                "message": "Uncertain non-idempotent action was not confirmed on fresh observation; refusing blind replay.",
            }

        # Reset task_id so GoalEngine re-observes fresh desktop and plans ONLY remaining unsatisfied predicates
        self.db.update_goal(goal_id, task_id=None, error="", stop_reason="")
        self.db.log_audit("goal_safe_resumed", f"Safe resume initiated for goal {goal_id[:8]} from state {cur.value}.")
        return await self.run_goal(goal_id, settings, verify_visual=verify_visual)
