from __future__ import annotations
import asyncio
import re
import time
import uuid
from typing import Any, Optional
from .adaptive_planner import AdaptivePlanner
from .agent import AgentCore, EmergencyStop
from .autonomy_policy import AutonomyPolicy
from .browser_perception import HybridBrowserPerception
from .database import Database
from .goal_engine import GoalEngine, build_progress_checklist
from .intent_engine import IntentEngine
from .interaction_engine import InteractionEngine
from .research_engine import ResearchEngine
from .schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    BoundApprovalDecisionRequest,
    BoundApprovalRequest,
    FailureCategory,
    GoalBudget,
    GoalPredicateItem,
    GoalPredicateType,
    GoalState,
    IntentType,
    ResearchReport,
    StrategyType,
    TaskBoundaries,
    TaskStatus,
)
from .strategy_selector import StrategySelector
from .task_memory import TaskMemoryStore
from .world_state import WorldStateManager


class AutonomyOrchestrator:
    """Unified Broad-Autonomy lifecycle coordinator over existing frozen Phase 0-3 systems.

    Coordinates IntentEngine, WorldState, AdaptivePlanner, StrategySelector, BrowserIntelligence,
    ResearchEngine, AutonomyPolicy, GoalEngine, and Hybrid Agent without creating a second executor.
    """

    def __init__(
        self,
        db: Database,
        goal_engine: GoalEngine,
        agent: AgentCore,
        world_state: WorldStateManager,
        intent_engine: IntentEngine,
        adaptive_planner: AdaptivePlanner,
        strategy_selector: StrategySelector,
        browser_perception: HybridBrowserPerception,
        interaction_engine: InteractionEngine,
        autonomy_policy: AutonomyPolicy,
        task_memory: TaskMemoryStore,
        emergency_stop: EmergencyStop,
        research_engine: Optional[ResearchEngine] = None,
    ) -> None:
        self.db = db
        self.goal_engine = goal_engine
        self.agent = agent
        self.world_state = world_state
        self.intent_engine = intent_engine
        self.adaptive_planner = adaptive_planner
        self.strategy_selector = strategy_selector
        self.browser_perception = browser_perception
        self.interaction_engine = interaction_engine
        self.autonomy_policy = autonomy_policy
        self.task_memory = task_memory
        self.emergency_stop = emergency_stop
        self.research_engine = research_engine or ResearchEngine()

        self.active_goal_id: Optional[str] = None
        self._bound_approvals: dict[str, BoundApprovalRequest] = {}
        self._reports: dict[str, ResearchReport] = {}
        self._final_summaries: dict[str, dict[str, Any]] = {}
        self._expected_apps: dict[str, str] = {}

    @staticmethod
    def _is_browser_research_goal(goal_text: str, intent_type: IntentType) -> bool:
        low = (goal_text or "").lower()
        if intent_type in (IntentType.SEARCH_WEB, IntentType.FIND_CONTENT):
            return True
        has_search = bool(re.search(r"\b(search|find|tìm|tìm kiếm|compare|so sánh)\b", low))
        has_web = bool(re.search(r"\b(youtube|tutorial|hướng dẫn|video|web|google|results|links)\b", low))
        return has_search and has_web

    @staticmethod
    def _wants_notepad_output(goal_text: str) -> bool:
        low = (goal_text or "").lower()
        return "notepad" in low and bool(re.search(r"\b(write|type|put|save|enter|ghi|nhập)\b", low))

    @staticmethod
    def _extract_research_query(goal_text: str) -> str:
        low = (goal_text or "").strip()
        m = re.search(
            r"(?:search(?:\s+youtube)?(?:\s+for)?|find(?:\s+(?:a|good|three|\d+))?|tìm(?:\s+kiếm)?(?:\s+\d+)?)\s+(.+?)(?:\s+(?:on\s+youtube|trên\s+youtube|and\s+(?:show|write|type|put|inspect|rank|open)|và\s+(?:ghi|nhập|mở|hiển thị)|,|$))",
            low,
            re.IGNORECASE,
        )
        q = m.group(1).strip(" .,:-") if m else low
        q = re.sub(r"^(?:a\s+|an\s+|good\s+|best\s+|three\s+|\d+\s+)", "", q, flags=re.IGNORECASE).strip()
        return q or low

    @staticmethod
    def _extract_requested_count(goal_text: str, default: int = 3) -> int:
        low = (goal_text or "").lower()
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        for w, n in words.items():
            if re.search(rf"\b{w}\b", low):
                return n
        m = re.search(r"\b([1-9])\s+(?:results?|tutorials?|videos?|links?|items?)\b", low)
        return int(m.group(1)) if m else default

    def _attach_bound_approval(self, goal_id: str, goal_data: dict[str, Any]) -> Optional[BoundApprovalRequest]:
        pa = goal_data.get("pending_approval")
        tid = goal_data.get("task_id") or goal_id
        if not pa or goal_data.get("state") != GoalState.WAITING_FOR_APPROVAL.value:
            self._bound_approvals.pop(goal_id, None)
            return None
        act_d = pa.get("action") or {}
        try:
            act = AgentAction(**act_d)
        except Exception:
            act = AgentAction(action_type=ActionType.CLICK, description=str(act_d.get("description", "Pending action")))
        dec = self.autonomy_policy.classify_and_evaluate(act, self.agent.providers.settings)
        bound = self.autonomy_policy.build_bound_approval(
            task_id=str(tid),
            goal_id=goal_id,
            stage_id=f"step-{pa.get('step_index', 0)}",
            action=act,
            decision=dec,
            target_app=self._expected_apps.get(goal_id, ""),
            target_resource=str((act.params or {}).get("url") or (act.params or {}).get("target") or (act.params or {}).get("app") or ""),
        )
        self._bound_approvals[goal_id] = bound
        return bound

    async def start_autonomous_goal(
        self,
        goal_text: str,
        settings: AppSettings,
        budget: Optional[GoalBudget] = None,
        auto_run: bool = True,
    ) -> dict[str, Any]:
        """Create and optionally coordinate an end-to-end autonomous goal."""
        if self.emergency_stop.is_stopped:
            return {"ok": False, "state": GoalState.CANCELLED.value, "stop_reason": "emergency_stop", "error": "Emergency stop is active."}

        intent = self.intent_engine.classify_deterministic(goal_text)
        ws = self.world_state.refresh_world_state(include_uia=False)
        is_research = self._is_browser_research_goal(goal_text, intent.intent_type)
        wants_notepad = self._wants_notepad_output(goal_text)

        custom_preds: Optional[list[GoalPredicateItem]] = None
        if is_research:
            q = self._extract_research_query(goal_text)
            custom_preds = [
                GoalPredicateItem(
                    id="p1",
                    kind=GoalPredicateType.STATE_TRANSITION,
                    label=f"Extract grounded search results for '{q}'",
                    params={"query": q, "platform": "youtube" if "youtube" in goal_text.lower() or "tutorial" in goal_text.lower() else "web"},
                    required_for_completion=True,
                )
            ]
            if wants_notepad:
                custom_preds.append(
                    GoalPredicateItem(
                        id="p2",
                        kind=GoalPredicateType.WINDOW_VISIBLE,
                        label="Notepad opened",
                        params={"app": "notepad"},
                        required_for_completion=True,
                    )
                )
                custom_preds.append(
                    GoalPredicateItem(
                        id="p3",
                        kind=GoalPredicateType.TEXT_READBACK,
                        label="Verify extracted results written in Notepad via UIA readback",
                        params={"text": f"Skydive Research: {q}"},
                        required_for_completion=True,
                    )
                )

        goal = self.goal_engine.create_goal(goal_text, settings, budget=budget, predicates=custom_preds)
        gid = goal["id"]
        self._expected_apps[gid] = intent.target_application or ("chrome" if is_research else "")

        # Run Strategy & AdaptivePlan upfront and persist to TaskMemory
        preds = [GoalPredicateItem(**p) for p in goal.get("predicates", [])]
        plan = self.adaptive_planner.build_plan(gid, intent, preds, world_state_snap=ws)
        self.task_memory.record_plan(gid, plan)

        if plan.strategy == StrategyType.STOP_UNSAFE:
            self.goal_engine._transition(gid, GoalState.ANALYZING, "autonomy_policy_check")
            self.goal_engine._transition(gid, GoalState.FAILED, "prohibited_action")
            self.db.update_goal(gid, error=plan.strategy_reason, stop_reason="prohibited_action", resumable=False)
            return self.finalize_goal(gid)

        if not auto_run:
            return self.get_task_progress(gid)

        return await self.coordinate_next_stage(gid, settings)

    async def coordinate_next_stage(
        self,
        goal_id: str,
        settings: AppSettings,
        *,
        single_step_search_approved: bool = False,
    ) -> dict[str, Any]:
        """Coordinate the next autonomous stage for a goal (research, cross-app Browser->Notepad, or GoalEngine)."""
        if self.emergency_stop.is_stopped:
            self.cancel_autonomous_goal(goal_id)
            return self.finalize_goal(goal_id)

        row = self.db.get_goal(goal_id)
        if not row:
            return {"ok": False, "error": "Goal not found."}
        if row["state"] in (GoalState.COMPLETED.value, GoalState.CANCELLED.value):
            return self.finalize_goal(goal_id)

        self.active_goal_id = goal_id
        try:
            goal_text = str(row["original_request"])
            mem = self.task_memory.get(goal_id)
            intent = (mem.intent if mem and mem.intent else self.intent_engine.classify_deterministic(goal_text))
            is_research = self._is_browser_research_goal(goal_text, intent.intent_type)
            wants_notepad = self._wants_notepad_output(goal_text)

            if is_research:
                return await self._coordinate_research_workflow(
                    goal_id,
                    goal_text,
                    wants_notepad,
                    settings,
                    single_step_search_approved=single_step_search_approved,
                )

            # All other desktop / browser / multi-stage goals delegate directly to frozen GoalEngine
            res = await self.goal_engine.run_goal(goal_id, settings)
            self._attach_bound_approval(goal_id, res)
            return self.finalize_goal(goal_id)
        finally:
            if self.active_goal_id == goal_id:
                self.active_goal_id = None

    async def _coordinate_research_workflow(
        self,
        goal_id: str,
        goal_text: str,
        wants_notepad: bool,
        settings: AppSettings,
        *,
        single_step_search_approved: bool = False,
    ) -> dict[str, Any]:
        """Coordinate Workflow A (Browser Research) and Cross-App Workflow (Browser -> Notepad) via Phase 3 + Hybrid Agent."""
        row = self.db.get_goal(goal_id)
        if not row:
            return {"ok": False, "error": "Goal not found."}

        predicates = [GoalPredicateItem(**p) for p in row.get("predicates", [])]
        q = self._extract_research_query(goal_text)
        count = self._extract_requested_count(goal_text, default=3)
        platform = "youtube" if ("youtube" in goal_text.lower() or "tutorial" in goal_text.lower()) else "web"

        self.goal_engine._transition(goal_id, GoalState.ANALYZING, "research_world_state")
        ws = self.world_state.refresh_world_state(include_uia=False)
        self.db.update_goal(
            goal_id,
            current_observation={
                "observation_id": ws.snapshot_id,
                "active_window": ws.active_window.title if ws.active_window else "",
                "browser_url": ws.browser.active_url,
                "perception_sources": ws.perception_sources,
            },
        )

        # Stage 1: Browser search & grounded extraction (skip if already extracted in this goal)
        report = self._reports.get(goal_id)
        if report is None:
            self.goal_engine._transition(goal_id, GoalState.EXECUTING, "browser_research_search")
            # Apply single-step approval ONLY to Stage 1 search navigation, never to subsequent stages
            stage1_settings = (
                settings.model_copy(update={"require_confirmation": False})
                if single_step_search_approved
                else settings
            )
            search_res = await self.interaction_engine.search_and_extract_results(
                query=q,
                settings=stage1_settings,
                platform=platform,
                max_results=max(count, 5),
            )
            if search_res.get("status") == "awaiting_approval":
                self.goal_engine._transition(goal_id, GoalState.WAITING_FOR_APPROVAL, "browser_search_approval")
                proposed_url = str(search_res.get("proposed_url", ""))
                act = AgentAction(
                    action_type=ActionType.OPEN_URL,
                    params={"url": proposed_url},
                    description=f"Search {platform} for '{q}'",
                    expected_result=f"Browser loads {platform} search results for '{q}'",
                )
                dec = self.autonomy_policy.classify_and_evaluate(act, settings)
                bound = self.autonomy_policy.build_bound_approval(
                    task_id=goal_id,
                    goal_id=goal_id,
                    stage_id="stage-browser-search",
                    action=act,
                    decision=dec,
                    target_app="chrome",
                    target_resource=proposed_url,
                )
                self._bound_approvals[goal_id] = bound
                self.db.update_goal(
                    goal_id,
                    stop_reason="awaiting_approval",
                    resumable=True,
                    current_action=act.model_dump(),
                )
                return self.finalize_goal(goal_id)

            if not search_res.get("ok"):
                self.goal_engine._transition(goal_id, GoalState.FAILED, "browser_search_failed")
                self.db.update_goal(
                    goal_id,
                    error=str(search_res.get("error", "Browser search failed.")),
                    stop_reason="browser_search_failed",
                    resumable=True,
                )
                return self.finalize_goal(goal_id)

            # Re-observe via HybridBrowserPerception & aggregate grounded ResearchReport (allow brief SPA render wait if 0)
            obs_b = await self.browser_perception.observe(settings, wait_for_content=True)
            report = self.research_engine.aggregate_observations(q, [obs_b], platform=platform, max_results=count)
            if not report.observed_facts and search_res.get("results"):
                # Fall back to the exact grounded results returned by search_and_extract_results (never fabricated)
                from .schemas import ResearchEvidenceItem

                report.observed_facts = [
                    ResearchEvidenceItem(
                        source_url=r.get("url", ""),
                        page_title=str(search_res.get("page_title", "")),
                        title=r.get("title", ""),
                        description=r.get("description", ""),
                        source_channel=r.get("source_channel", ""),
                        result_type=r.get("result_type", "web"),
                        observed_at=time.time(),
                        evidence_source=str(r.get("evidence_source", obs_b.source)),
                        confidence=float(r.get("confidence", 0.9)),
                        relevance_score=float(r.get("relevance_score", 0.0)),
                        ranking_explanation=str(r.get("ranking_explanation", "")),
                    )
                    for r in search_res["results"][:count]
                ]
                report.source_urls = [str(search_res.get("page_url", ""))] if search_res.get("page_url") else report.source_urls
                report.missing_information = [m for m in report.missing_information if "No grounded search results" not in m]
                top_lines = [f"{i}. {f.title} ({f.source_url})" for i, f in enumerate(report.observed_facts, start=1)]
                report.generated_summary = f"Observed {len(report.observed_facts)} grounded result(s) for '{q}':\n" + "\n".join(top_lines)

            self._reports[goal_id] = report
            for u in report.source_urls:
                self.task_memory.record_verified_url(goal_id, u)

            if not report.observed_facts:
                self.goal_engine._transition(goal_id, GoalState.FAILED, "no_grounded_results")
                self.db.update_goal(
                    goal_id,
                    error="No grounded search results could be extracted from browser (refusing to fabricate results).",
                    stop_reason="no_grounded_results",
                    resumable=True,
                )
                return self.finalize_goal(goal_id)

            # Mark predicate p1 verified with real extraction evidence
            predicates[0].satisfied = True
            predicates[0].evidence = f"Extracted & ranked {len(report.observed_facts)} grounded {platform} result(s) via {report.observed_facts[0].evidence_source} (auto_played=False)"
            predicates[0].verification_method = f"{report.observed_facts[0].evidence_source}_research_extraction"
            predicates[0].confidence = report.observed_facts[0].confidence
            predicates[0].verified_at = time.time()
            self.db.update_goal(
                goal_id,
                predicates=[p.model_dump() for p in predicates],
                progress=build_progress_checklist(predicates),
                actions_executed=int(row.get("actions_executed", 0)) + 1,
            )
            self.goal_engine._checkpoint(goal_id, GoalState.VERIFYING, None, int(row.get("actions_executed", 0)) + 1, 0, 0, predicates, "research_verified")

        # If pure browser research (no Notepad output requested) -> complete with independent evidence!
        if not wants_notepad:
            # If user explicitly asked to play/watch/open a video (open_result:true), open top verified video URL safely!
            mem_cur = self.task_memory.get(goal_id)
            cur_constraints = (mem_cur.intent.constraints if (mem_cur and mem_cur.intent) else [])
            if "open_result:true" in cur_constraints and report.observed_facts:
                top_video = next((f for f in report.observed_facts if f.source_url and f.result_type == "video"), report.observed_facts[0])
                if top_video.source_url:
                    vid_act = AgentAction(
                        action_type=ActionType.OPEN_URL,
                        params={"url": top_video.source_url},
                        description=f"Open top verified video '{top_video.title}'",
                        expected_result=f"Video page opens at {top_video.source_url}",
                    )
                    dec_v = self.autonomy_policy.classify_and_evaluate(vid_act, settings)
                    if dec_v.requires_approval:
                        self.goal_engine._transition(goal_id, GoalState.WAITING_FOR_APPROVAL, "open_video_approval")
                        self._bound_approvals[goal_id] = self.autonomy_policy.build_bound_approval(
                            task_id=goal_id,
                            goal_id=goal_id,
                            stage_id="stage-open-video",
                            action=vid_act,
                            decision=dec_v,
                            target_app="chrome",
                            target_resource=top_video.source_url,
                        )
                        self.db.update_goal(goal_id, stop_reason="awaiting_approval", resumable=True, current_action=vid_act.model_dump())
                        return self.finalize_goal(goal_id)
                    if self.browser_perception.adapter.is_connected:
                        await self.browser_perception.adapter.navigate_tab(top_video.source_url)
                        await asyncio.sleep(0.6)
                        await self.browser_perception.observe(settings, wait_for_content=True)
                    else:
                        self.agent.registry.execute(vid_act)
                    self.task_memory.record_verified_url(goal_id, top_video.source_url)

            self.goal_engine._transition(goal_id, GoalState.VERIFYING, "verify_research_complete")
            self.goal_engine._transition(goal_id, GoalState.COMPLETED, "research_verified_complete")
            self.db.update_goal(goal_id, error="", stop_reason="goal_verified_complete", resumable=False)
            return self.finalize_goal(goal_id)

        # Stage 2: Cross-Application Browser -> Notepad via existing Hybrid Agent + ActionRegistry + SafetyEngine + UIA readback!
        if self.emergency_stop.is_stopped:
            self.cancel_autonomous_goal(goal_id)
            return self.finalize_goal(goal_id)

        notepad_text = self.research_engine.format_for_notepad(report, max_items=count)
        np_plan = {
            "goal": f"Write {len(report.observed_facts[:count])} grounded research results into Notepad",
            "reasoning": "Open Notepad via allowlisted open_app and enter verified extracted results.",
            "steps": [
                {
                    "id": str(uuid.uuid4())[:8],
                    "action_type": ActionType.OPEN_APP.value,
                    "params": {"app": "notepad"},
                    "description": "Open Notepad",
                    "expected_result": "Notepad window opens",
                    "confidence": 0.96,
                },
                {
                    "id": str(uuid.uuid4())[:8],
                    "action_type": ActionType.TYPE_TEXT.value,
                    "params": {"text": notepad_text},
                    "description": "Write grounded research titles and links into Notepad",
                    "expected_result": "Written text verified via Windows UI Automation readback",
                    "confidence": 0.96,
                },
            ],
        }
        task = self.db.create_task(goal=np_plan["goal"], plan=np_plan, execution_mode=settings.execution_mode.value)
        self.db.update_goal(goal_id, task_id=task["id"])
        self._expected_apps[goal_id] = "notepad"
        self.goal_engine._transition(goal_id, GoalState.EXECUTING, "notepad_stage_execution")

        exec_res = await self.agent.run_task_hybrid(
            task["id"],
            settings,
            boundaries=TaskBoundaries(max_actions=6, max_duration_sec=90.0, max_recovery_attempts_per_step=2, max_replan_attempts=0),
            verify_visual=True,
        )
        cur_actions = int((self.db.get_goal(goal_id) or {}).get("actions_executed", 0)) + int(exec_res.get("actions_executed", 0))
        self.db.update_goal(goal_id, actions_executed=cur_actions)

        if exec_res.get("status") == TaskStatus.AWAITING_APPROVAL.value:
            self.goal_engine._transition(goal_id, GoalState.WAITING_FOR_APPROVAL, "notepad_step_approval")
            enriched = self.goal_engine._enrich_goal_response(goal_id)
            self._attach_bound_approval(goal_id, enriched)
            self.db.update_goal(goal_id, stop_reason="awaiting_approval", resumable=True)
            return self.finalize_goal(goal_id)

        if exec_res.get("status") != TaskStatus.COMPLETED.value:
            self.goal_engine._transition(goal_id, GoalState.FAILED, "notepad_stage_failed")
            self.db.update_goal(
                goal_id,
                error=str(exec_res.get("message", "Failed writing results to Notepad.")),
                stop_reason="notepad_stage_failed",
                resumable=True,
            )
            return self.finalize_goal(goal_id)

        # Independent UIA verification of Notepad window + readback text
        self.goal_engine._transition(goal_id, GoalState.VERIFYING, "verify_notepad_readback")
        after_obs = self.agent.observe(include_ocr=False)
        self.world_state.refresh_world_state(include_uia=False)
        header_line = f"Skydive Research: {q}"
        actual_text = after_obs.focused_text or ""
        if not actual_text:
            for el in after_obs.elements:
                if el.source == "uia" and el.control_type in ("Document", "Edit") and el.value:
                    actual_text = el.value
                    break

        np_open = any("notepad" in str(w.get("title", "")).lower() for w in after_obs.visible_windows)
        text_ok = bool(header_line in actual_text)
        if len(predicates) >= 3:
            predicates[1].satisfied = np_open
            predicates[1].evidence = "Notepad window detected via UIA" if np_open else "Notepad window not detected"
            predicates[1].verification_method = "uia_window_check"
            predicates[1].confidence = 0.96 if np_open else 0.0
            predicates[2].satisfied = text_ok
            predicates[2].evidence = f"UIA readback verified written research text ({len(actual_text)} chars)" if text_ok else "Expected text not found in Notepad UIA readback"
            predicates[2].verification_method = "uia_text_readback"
            predicates[2].confidence = 0.98 if text_ok else 0.0

        self.db.update_goal(
            goal_id,
            predicates=[p.model_dump() for p in predicates],
            progress=build_progress_checklist(predicates),
        )
        if np_open and text_ok:
            self.goal_engine._transition(goal_id, GoalState.COMPLETED, "cross_app_verified")
            self.db.update_goal(goal_id, error="", stop_reason="goal_verified_complete", resumable=False)
        else:
            self.goal_engine._transition(goal_id, GoalState.FAILED, "notepad_verification_failed")
            self.db.update_goal(goal_id, error="Independent UIA readback did not confirm research text in Notepad.", stop_reason="verification_failed", resumable=True)
        return self.finalize_goal(goal_id)

    def handle_environment_change(self, goal_id: str, expected_app: str = "") -> dict[str, Any]:
        """Detect manual desktop/window takeover without fighting the user for focus."""
        self.world_state.mark_stale("env_change_check")
        snap = self.world_state.refresh_world_state(include_uia=False)
        exp = (expected_app or self._expected_apps.get(goal_id, "")).lower()
        fg = (snap.foreground_app or "").lower()
        fg_title = (snap.active_window.title if snap.active_window else "").lower()
        user_took_over = bool(exp and exp not in fg and exp not in fg_title)
        if user_took_over:
            self.task_memory.add_replan_note(
                goal_id,
                f"Detected user desktop switch to '{snap.foreground_app}' (expected '{exp}'); pausing focus changes.",
            )
        return {
            "snapshot_id": snap.snapshot_id,
            "foreground_app": snap.foreground_app,
            "expected_app": exp,
            "user_took_over": user_took_over,
            "focus_stolen": False,  # Never fights the user for focus!
            "changes": [c.model_dump() for c in snap.changes],
        }

    def evaluate_task_progress(self, goal_id: str) -> dict[str, Any]:
        return self.get_task_progress(goal_id)

    def request_replanning(
        self,
        goal_id: str,
        failed_stage_id: str,
        failure_category: FailureCategory,
        error_msg: str,
        was_non_idempotent: bool = False,
    ) -> dict[str, Any]:
        row = self.db.get_goal(goal_id)
        if not row:
            return {"ok": False, "error": "Goal not found."}
        mem = self.task_memory.get(goal_id)
        intent = mem.intent if (mem and mem.intent) else self.intent_engine.classify_deterministic(str(row["original_request"]))
        preds = [GoalPredicateItem(**p) for p in row.get("predicates", [])]
        revised = self.adaptive_planner.replan_after_failure(
            goal_id=goal_id,
            intent=intent,
            predicates=preds,
            failed_stage_id=failed_stage_id,
            failure_category=failure_category,
            error_msg=error_msg,
            was_non_idempotent=was_non_idempotent,
        )
        return {"ok": True, "strategy": revised.strategy.value, "plan": revised.model_dump()}

    async def approve_bound_action(
        self,
        req: BoundApprovalDecisionRequest,
        settings: AppSettings,
    ) -> dict[str, Any]:
        """Validate bound approval against exact task_id, approval_id, action_type, and target before continuing."""
        gid = req.goal_id
        row = self.db.get_goal(gid)
        if not row:
            return {"ok": False, "status": "not_found", "error": "Goal not found."}
        expected = self._bound_approvals.get(gid)
        tid = str(row.get("task_id") or gid)
        ok_b, err_b = self.autonomy_policy.validate_bound_approval(
            expected,
            task_id=tid,
            approval_id=req.approval_id,
            action_type=req.action_type,
            target_resource=req.target_resource,
        )
        if not ok_b:
            return {"ok": False, "status": "stale_or_mismatched_approval", "error": err_b}

        # Consume this specific bound approval (never reusable for another action!)
        self._bound_approvals.pop(gid, None)

        if not req.approved:
            self.cancel_autonomous_goal(gid)
            return self.finalize_goal(gid)

        # If linked to a GoalEngine task approval, continue via GoalEngine.approve_goal
        if row.get("task_id") and row["task_id"] in self.agent.pending_approvals:
            res = await self.goal_engine.approve_goal(gid, True, settings)
            self._attach_bound_approval(gid, res)
            return self.finalize_goal(gid)

        # Otherwise resume ONLY the single approved Stage 1 search step (subsequent stages keep original settings!)
        return await self.coordinate_next_stage(gid, settings, single_step_search_approved=True)

    def pause_autonomous_goal(self, goal_id: str) -> dict[str, Any]:
        self.goal_engine.pause_goal(goal_id)
        return self.get_task_progress(goal_id)

    async def resume_autonomous_goal(self, goal_id: str, settings: AppSettings) -> dict[str, Any]:
        if self.emergency_stop.is_stopped:
            return {"ok": False, "state": GoalState.CANCELLED.value, "error": "Emergency stop is active."}
        # Clear any stale bound approval from before restart!
        self._bound_approvals.pop(goal_id, None)
        res = await self.goal_engine.safe_resume_goal(goal_id, settings)
        self._attach_bound_approval(goal_id, res)
        return self.finalize_goal(goal_id)

    def cancel_autonomous_goal(self, goal_id: str) -> dict[str, Any]:
        self._bound_approvals.pop(goal_id, None)
        self.goal_engine.cancel_goal(goal_id)
        return self.finalize_goal(goal_id)

    def propagate_emergency_stop(self) -> None:
        """Immediately halt autonomous orchestration and clear pending bound approvals on Emergency Stop."""
        self._bound_approvals.clear()
        if self.active_goal_id:
            try:
                self.goal_engine.cancel_goal(self.active_goal_id)
            except Exception:
                pass
            self.active_goal_id = None

    def get_task_progress(self, goal_id: str) -> dict[str, Any]:
        g = self.goal_engine._enrich_goal_response(goal_id)
        if g.get("status") == "not_found":
            return {"ok": False, "error": "Goal not found."}
        mem = self.task_memory.get(goal_id)
        bound = self._bound_approvals.get(goal_id)
        report = self._reports.get(goal_id)
        prog = g.get("progress", [])
        req_items = [p for p in prog if p.get("required", True)]
        verified_done = sum(1 for p in req_items if p.get("done"))
        remaining = [p["label"] for p in req_items if not p.get("done")]
        return {
            "ok": True,
            "goal_id": goal_id,
            "objective": g.get("normalized_objective", ""),
            "state": g.get("state", "idle"),
            "execution_mode": g.get("execution_mode", "normal"),
            "strategy": mem.selected_strategy if mem else "",
            "plan_stages": mem.plan_stages if mem else [],
            "verified_required_count": verified_done,
            "total_required_count": len(req_items),
            "progress": prog,
            "remaining_work": remaining,
            "actions_executed": g.get("actions_executed", 0),
            "replan_attempts": g.get("replan_attempts", 0),
            "recovery_attempts": g.get("recovery_attempts", 0),
            "bound_approval": bound.model_dump() if bound else None,
            "research_report": report.model_dump() if report else None,
            "sources": report.source_urls if report else (mem.verified_urls if mem else []),
            "files_modified": [],
            "error": g.get("error", ""),
            "stop_reason": g.get("stop_reason", ""),
            "resumable": bool(g.get("resumable", False)),
            "final_report": self._final_summaries.get(goal_id),
        }

    def finalize_goal(self, goal_id: str) -> dict[str, Any]:
        prog = self.get_task_progress(goal_id)
        if not prog.get("ok"):
            return prog
        verified_outcomes = [
            f"{p['label']}: {p['evidence']}" for p in prog["progress"] if p.get("done")
        ]
        summary = {
            "goal_id": goal_id,
            "completed": prog["state"] == GoalState.COMPLETED.value,
            "state": prog["state"],
            "verified_outcomes": verified_outcomes,
            "sources": prog["sources"],
            "files_modified": prog["files_modified"],
            "remaining_work": prog["remaining_work"],
            "failure_detail": prog["error"],
            "stop_reason": prog["stop_reason"],
            "generated_at": time.time(),
        }
        self._final_summaries[goal_id] = summary
        prog["final_report"] = summary
        return prog

    def get_autonomy_status(self) -> dict[str, Any]:
        ws = self.world_state.get_current_world_state(include_uia=False)
        gid = self.active_goal_id or self.goal_engine.active_goal_id
        if not gid:
            goals = self.db.list_goals(limit=1)
            gid = goals[0]["id"] if goals else None
        prog = self.get_task_progress(gid) if gid else None
        return {
            "active_goal_id": self.active_goal_id,
            "latest_goal_id": gid,
            "emergency_stopped": self.emergency_stop.is_stopped,
            "execution_mode": self.agent.providers.settings.execution_mode.value,
            "current_application": ws.foreground_app,
            "active_browser_tab": ws.browser.active_window_title if ws.browser.running else "",
            "browser_cdp_connected": self.browser_perception.adapter.is_connected,
            "goal_summary": prog,
        }
