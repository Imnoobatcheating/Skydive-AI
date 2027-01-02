from __future__ import annotations
import asyncio
import time
from typing import Any, Optional
from urllib.parse import quote_plus, urlparse
from .action_registry import ActionRegistry
from .action_verifier import ActionVerificationEngine
from .agent import EmergencyStop
from .browser_adapter import BrowserAdapter
from .browser_observation import extract_search_results, is_sensitive_field, rank_search_results
from .browser_perception import HybridBrowserPerception
from .controller import urls_equivalent, validate_safe_url
from .interaction_contracts import (
    AppContextState,
    InteractionBackendType,
    InteractionRequest,
    InteractionResult,
    UnifiedObservation,
    VerificationStatus,
)
from .schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    BrowserElement,
    BrowserObservation,
    FailureCategory,
    RiskLevel,
    SearchResultItem,
    WindowInfo,
)
from .security import SafetyEngine
from .semantic_ranker import SemanticRanker
from .task_memory import TaskMemoryStore

_TRUSTED_YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})


class InteractionEngine:
    """Grounded, safety-checked browser interaction engine reusing SafetyEngine, ActionRegistry, and EmergencyStop."""

    def __init__(
        self,
        adapter: BrowserAdapter,
        perception: HybridBrowserPerception,
        ranker: SemanticRanker,
        safety: SafetyEngine,
        registry: ActionRegistry,
        emergency_stop: EmergencyStop,
    ) -> None:
        self.adapter = adapter
        self.perception = perception
        self.ranker = ranker
        self.safety = safety
        self.registry = registry
        self.emergency_stop = emergency_stop

    def _validate_target(
        self,
        obs: BrowserObservation,
        element: BrowserElement,
    ) -> tuple[bool, str]:
        if self.emergency_stop.is_stopped:
            return False, "Emergency stop is active."
        if not self.perception.is_fresh(obs):
            return False, f"Stale browser observation '{obs.observation_id}'; fresh observation required before interaction."
        if element.source == "vision":
            return False, "Vision-only suggestion cannot be clicked directly; must be re-grounded via DOM or UIA."
        if is_sensitive_field({"type": element.input_type, "placeholder": element.placeholder}, element.accessible_name):
            return False, f"Blocked interaction with sensitive/credential field '{element.accessible_name}'."
        if obs.source == "cdp":
            ok_ref, err_ref = self.adapter.validate_element_reference(element.element_id, obs.observation_id)
            if not ok_ref:
                return False, err_ref
        return True, ""

    def _check_policy(
        self,
        action_type: ActionType,
        description: str,
        params: dict[str, Any],
        settings: AppSettings,
    ) -> tuple[str, RiskLevel, str]:
        act = AgentAction(action_type=action_type, params=params, description=description)
        return self.safety.evaluate_policy(
            act,
            execution_mode=settings.execution_mode,
            require_confirmation=settings.require_confirmation,
        )

    async def read_page(self, settings: AppSettings, allow_vision_fallback: bool = False) -> dict[str, Any]:
        if self.emergency_stop.is_stopped:
            return {"ok": False, "error": "Emergency stop is active."}
        obs = await self.perception.observe(settings, allow_vision_fallback=allow_vision_fallback)
        return {
            "ok": True,
            "source": obs.source,
            "page_title": obs.page_title,
            "page_url": obs.page_url,
            "url_verified": obs.url_verified,
            "document_ready_state": obs.document_ready_state,
            "links_count": len(obs.links),
            "elements_count": len(obs.elements),
            "text_blocks": obs.text_blocks[:20],
            "warnings": obs.warnings,
            "observation": obs.model_dump(),
        }

    async def locate_element(
        self,
        query: str,
        settings: AppSettings,
        preferred_role: Optional[str] = None,
        obs: Optional[BrowserObservation] = None,
    ) -> dict[str, Any]:
        fresh_obs = obs if (obs is not None and self.perception.is_fresh(obs)) else await self.perception.observe(settings)
        ranked = self.ranker.rank(fresh_obs, query, preferred_role=preferred_role)
        return {
            "ok": ranked.recommended is not None,
            "observation_id": fresh_obs.observation_id,
            "source": fresh_obs.source,
            "rank_result": ranked.model_dump(),
        }

    async def click_control(
        self,
        obs: BrowserObservation,
        element: BrowserElement,
        settings: AppSettings,
    ) -> dict[str, Any]:
        ok_t, err_t = self._validate_target(obs, element)
        if not ok_t:
            return {"ok": False, "stage": "grounding", "error": err_t}

        decision, risk, reason = self._check_policy(
            ActionType.CLICK_ELEMENT,
            description=f"Click browser element '{element.accessible_name or element.text}'",
            params={"target": element.accessible_name or element.text},
            settings=settings,
        )
        if decision == "deny" or risk == RiskLevel.BLOCKED:
            return {"ok": False, "stage": "safety", "error": reason}
        if decision == "require_approval":
            return {
                "ok": False,
                "status": "awaiting_approval",
                "stage": "safety",
                "risk_level": risk.value,
                "reason": reason,
            }

        if obs.source == "cdp" and self.adapter.is_connected and element.backend_node_id:
            try:
                res = await self.adapter.click_node(element.backend_node_id)
            except TimeoutError:
                # Non-idempotent timeout guard: re-observe instead of blindly replaying click!
                post = await self.perception.observe(settings)
                return {
                    "ok": False,
                    "stage": "execution",
                    "non_idempotent_guarded": True,
                    "error": "Click timed out; re-observed page instead of blindly replaying click.",
                    "post_observation_id": post.observation_id,
                }
            post = await self.perception.observe(settings)
            return {**res, "verified_after_observation_id": post.observation_id, "post_url": post.page_url}

        # Fallback through existing ActionRegistry (UIA grounded click)
        act = AgentAction(
            action_type=ActionType.CLICK_ELEMENT,
            params={"target": element.accessible_name or element.text},
            description=f"Click '{element.accessible_name or element.text}' via UIA fallback",
        )
        return self.registry.execute(act)

    async def fill_search_field(
        self,
        obs: BrowserObservation,
        element: BrowserElement,
        query: str,
        settings: AppSettings,
        submit: bool = True,
    ) -> dict[str, Any]:
        ok_t, err_t = self._validate_target(obs, element)
        if not ok_t:
            return {"ok": False, "stage": "grounding", "error": err_t}

        decision, risk, reason = self._check_policy(
            ActionType.TYPE_TEXT,
            description=f"Fill search field '{element.accessible_name}' with query",
            params={"text": query},
            settings=settings,
        )
        if decision == "deny" or risk == RiskLevel.BLOCKED:
            return {"ok": False, "stage": "safety", "error": reason}
        if decision == "require_approval":
            return {
                "ok": False,
                "status": "awaiting_approval",
                "stage": "safety",
                "risk_level": risk.value,
                "reason": reason,
            }

        if obs.source == "cdp" and self.adapter.is_connected and element.backend_node_id:
            try:
                res = await self.adapter.focus_and_type(element.backend_node_id, query, press_enter=submit)
            except TimeoutError:
                post = await self.perception.observe(settings)
                return {
                    "ok": False,
                    "stage": "execution",
                    "non_idempotent_guarded": True,
                    "error": "Search input timed out; re-observed page instead of blindly replaying input.",
                    "post_observation_id": post.observation_id,
                }
            await asyncio.sleep(0.5)
            post = await self.perception.observe(settings, wait_for_content=True)
            return {**res, "post_observation": post.model_dump()}

        return {"ok": False, "stage": "execution", "error": "CDP node interaction unavailable; use safe URL search navigation."}

    async def search_and_extract_results(
        self,
        query: str,
        settings: AppSettings,
        platform: str = "youtube",
        max_results: int = 10,
    ) -> dict[str, Any]:
        """Search on YouTube/web via CDP (or observe current page via UIA fallback), extract & rank grounded results without auto-playing."""
        if self.emergency_stop.is_stopped:
            return {"ok": False, "error": "Emergency stop is active."}
        q = " ".join((query or "").strip().split())
        if not q:
            return {"ok": False, "error": "Search query must not be empty."}

        search_url = (
            f"https://www.youtube.com/results?search_query={quote_plus(q)}"
            if platform == "youtube"
            else f"https://www.google.com/search?q={quote_plus(q)}"
        )

        # Policy check before any navigation (grounded on the validated search URL, never false-positiving on benign query words)
        decision, risk, reason = self._check_policy(
            ActionType.OPEN_URL,
            description=f"Search {platform} via {search_url}",
            params={"url": search_url},
            settings=settings,
        )
        if decision == "deny" or risk == RiskLevel.BLOCKED:
            return {"ok": False, "stage": "safety", "error": reason}
        if decision == "require_approval":
            return {
                "ok": False,
                "status": "awaiting_approval",
                "stage": "safety",
                "risk_level": risk.value,
                "reason": reason,
                "proposed_url": search_url,
            }

        if self.adapter.is_connected:
            # Prefer filling the live search box if already on YouTube, else navigate directly to search URL
            obs = await self.perception.observe(settings)
            if platform == "youtube" and "youtube.com" in (obs.page_url or "").lower():
                ranked_box = self.ranker.rank(obs, "search box", preferred_role="searchbox")
                if ranked_box.recommended and ranked_box.recommended.backend_node_id and not ranked_box.ambiguous:
                    fill_res = await self.fill_search_field(obs, ranked_box.recommended, q, settings, submit=True)
                    if fill_res.get("ok") and fill_res.get("post_observation"):
                        post_obs = BrowserObservation(**fill_res["post_observation"])
                    else:
                        nav_res = await self.adapter.navigate_tab(search_url)
                        if not nav_res.get("ok"):
                            return nav_res
                        await asyncio.sleep(0.6)
                        post_obs = await self.perception.observe(settings, wait_for_content=True)
                else:
                    nav_res = await self.adapter.navigate_tab(search_url)
                    if not nav_res.get("ok"):
                        return nav_res
                    await asyncio.sleep(0.6)
                    post_obs = await self.perception.observe(settings, wait_for_content=True)
            else:
                nav_res = await self.adapter.navigate_tab(search_url)
                if not nav_res.get("ok"):
                    return nav_res
                await asyncio.sleep(0.6)
                post_obs = await self.perception.observe(settings, wait_for_content=True)

            raw_results = extract_search_results(post_obs, platform=platform, max_results=max_results)
            ranked_results: list[SearchResultItem] = rank_search_results(q, raw_results)
            return {
                "ok": True,
                "query": q,
                "platform": platform,
                "source": post_obs.source,
                "page_url": post_obs.page_url,
                "page_title": post_obs.page_title,
                "results": [r.model_dump() for r in ranked_results],
                "results_count": len(ranked_results),
                "auto_played": False,
                "warnings": post_obs.warnings,
            }

        # Fallback when CDP is not connected: navigate via existing ActionRegistry OPEN_URL & observe via UIA
        nav_act = AgentAction(action_type=ActionType.OPEN_URL, params={"url": search_url}, description=f"Search {platform} for '{q}'")
        nav_res = self.registry.execute(nav_act)
        if not nav_res.get("ok"):
            return nav_res
        obs_uia = await self.perception.observe(settings, allow_vision_fallback=False)
        raw_results = extract_search_results(obs_uia, platform=platform, max_results=max_results)
        ranked_results = rank_search_results(q, raw_results)
        return {
            "ok": True,
            "query": q,
            "platform": platform,
            "source": obs_uia.source,
            "page_url": obs_uia.page_url,
            "page_title": obs_uia.page_title,
            "results": [r.model_dump() for r in ranked_results],
            "results_count": len(ranked_results),
            "auto_played": False,
            "warnings": obs_uia.warnings,
        }

    @staticmethod
    def _browser_obs_to_unified(obs: BrowserObservation) -> UnifiedObservation:
        """Build a lightweight UnifiedObservation wrapper around a BrowserObservation for ActionVerificationEngine."""
        src = (
            InteractionBackendType.BROWSER_DOM
            if obs.source in ("cdp", "hybrid")
            else InteractionBackendType.COMPUTER_VISION
            if obs.source == "vision"
            else InteractionBackendType.WINDOWS_UIA
        )
        return UnifiedObservation(
            observation_id=obs.observation_id or "bobs",
            app_id=obs.browser or "chrome",
            window=WindowInfo(
                hwnd=0,
                title=obs.page_title or "Browser",
                process_name="chrome.exe",
                app_type="browser",
                is_foreground=True,
                responsive=True,
            ),
            page_url=obs.page_url,
            url_verified=obs.url_verified,
            timestamp=obs.observed_at or time.time(),
            max_age_sec=5.0,
            stale=not obs.is_fresh,
            confidence=obs.confidence or 0.9,
            source_backend=src,
            browser_observation=obs,
        )

    @staticmethod
    def _is_ad_result(item: SearchResultItem) -> bool:
        if item.result_type == "ad":
            return True
        low_title = (item.title or "").lower()
        low_url = (item.url or "").lower()
        return (
            "sponsored" in low_title
            or "ad ·" in low_title
            or low_title.startswith("ad:")
            or "/pagead/" in low_url
            or "googleadservices.com" in low_url
        )

    async def select_and_open_result(
        self,
        query: str,
        settings: AppSettings,
        *,
        obs: Optional[BrowserObservation] = None,
        results: Optional[list[SearchResultItem]] = None,
        platform: str = "youtube",
        task_id: str = "",
        task_memory: Optional[TaskMemoryStore] = None,
        router: Optional[Any] = None,
        verifier: Optional[ActionVerificationEngine] = None,
        min_relevance: float = 0.20,
        ambiguity_margin: float = 0.05,
    ) -> dict[str, Any]:
        """Select a grounded search result by relevance, safely navigate to it, and verify the resulting page/URL."""
        # 1. Emergency Stop gate
        if self.emergency_stop.is_stopped:
            return {
                "ok": False,
                "status": "blocked",
                "verification_status": VerificationStatus.BLOCKED.value,
                "error": "Emergency stop is active.",
            }

        q = " ".join((query or "").strip().split())
        if not q:
            return {
                "ok": False,
                "status": "failed",
                "verification_status": VerificationStatus.VERIFIED_FAILURE.value,
                "error": "Search intent/query must not be empty.",
            }

        # 2. Observation freshness gate (reject stale DOM observations immediately)
        if obs is not None:
            if not self.perception.is_fresh(obs):
                return {
                    "ok": False,
                    "status": "failed",
                    "verification_status": VerificationStatus.VERIFIED_FAILURE.value,
                    "failure_category": FailureCategory.STALE_ELEMENT.value,
                    "error": f"Stale browser observation '{obs.observation_id}'; fresh observation is required before selecting a result.",
                }
            before_obs = obs
        else:
            before_obs = await self.perception.observe(settings)

        # 3. Extract grounded candidates (never fabricate metadata) and filter ads
        raw_items = list(results) if results is not None else extract_search_results(before_obs, platform=platform)
        non_ads = [item for item in raw_items if not self._is_ad_result(item)]
        if not non_ads:
            return {
                "ok": False,
                "status": "no_results",
                "verification_status": VerificationStatus.VERIFIED_FAILURE.value,
                "error": f"No non-advertisement search results found for '{q}'.",
            }

        # 4. Deterministic relevance ranking + exact title match preference + ambiguity check
        ranked = rank_search_results(q, non_ads)
        q_low = q.lower()
        exact_matches = [r for r in ranked if (r.title or "").strip().lower() == q_low]
        if exact_matches:
            selected = exact_matches[0]
            rationale = f"Exact title match for '{q}' (score={selected.relevance_score}, {selected.ranking_explanation})."
        else:
            eligible = [r for r in ranked if r.relevance_score >= min_relevance]
            if not eligible:
                return {
                    "ok": False,
                    "status": "no_results",
                    "verification_status": VerificationStatus.VERIFIED_FAILURE.value,
                    "error": f"No sufficiently relevant search results matched '{q}' (best score={ranked[0].relevance_score}).",
                }
            if len(eligible) >= 2 and (eligible[0].relevance_score - eligible[1].relevance_score) < ambiguity_margin:
                return {
                    "ok": False,
                    "status": "ambiguous",
                    "requires_clarification": True,
                    "verification_status": VerificationStatus.UNCERTAIN.value,
                    "candidates": [c.model_dump() for c in eligible[:3]],
                    "error": f"Multiple similarly relevant results found for '{q}'; user clarification is required before opening.",
                }
            selected = eligible[0]
            rationale = f"Highest-ranked relevant result for '{q}' (score={selected.relevance_score}, {selected.ranking_explanation})."

        # 5. Strict destination URL validation (only navigate to a safe, grounded URL)
        ok_url, clean_url_or_err = validate_safe_url(selected.url)
        if not ok_url:
            return {
                "ok": False,
                "status": "blocked",
                "verification_status": VerificationStatus.BLOCKED.value,
                "selected_result": selected.model_dump(),
                "error": f"Rejected unsafe or invalid destination URL: {clean_url_or_err}",
            }
        clean_url = clean_url_or_err
        if platform == "youtube":
            host = (urlparse(clean_url).hostname or "").lower()
            if host not in _TRUSTED_YOUTUBE_HOSTS:
                return {
                    "ok": False,
                    "status": "blocked",
                    "verification_status": VerificationStatus.BLOCKED.value,
                    "selected_result": selected.model_dump(),
                    "error": f"Rejected untrusted non-YouTube destination host '{host}' for YouTube result selection.",
                }

        # 6. ActionRegistry validation & SafetyEngine policy gate
        # Keep description strictly grounded on the validated URL (never inject untrusted page titles into policy text)
        nav_action = AgentAction(
            action_type=ActionType.OPEN_URL,
            params={"url": clean_url},
            description=f"Navigate to selected {platform} result {clean_url}",
            expected_result=f"Browser navigates to {clean_url}",
        )
        ok_act, act_err = self.registry.validate_action(nav_action)
        if not ok_act:
            return {
                "ok": False,
                "status": "blocked",
                "verification_status": VerificationStatus.BLOCKED.value,
                "error": act_err,
            }

        decision, risk, reason = self.safety.evaluate_policy(
            nav_action,
            execution_mode=settings.execution_mode,
            require_confirmation=settings.require_confirmation,
        )
        if decision == "deny" or risk == RiskLevel.BLOCKED:
            return {
                "ok": False,
                "status": "blocked",
                "verification_status": VerificationStatus.BLOCKED.value,
                "risk_level": risk.value,
                "error": reason,
            }
        if decision == "require_approval":
            return {
                "ok": False,
                "status": "awaiting_approval",
                "requires_approval": True,
                "verification_status": VerificationStatus.BLOCKED.value,
                "risk_level": risk.value,
                "reason": reason,
                "selected_result": selected.model_dump(),
                "selection_rationale": rationale,
            }

        # 7. Safe navigation dispatch (Router -> CDP -> ActionRegistry fallback; no blind replay on timeout)
        before_uobs = self._browser_obs_to_unified(before_obs)
        dispatch_res: InteractionResult
        used_cdp = False

        if router is not None and self.adapter.is_connected:
            req = InteractionRequest(
                task_id=task_id,
                action=nav_action,
                settings=settings,
                observation=before_uobs,
                max_fallbacks=0,
            )
            dispatch_res = await router.route_and_execute(req, check_live_hwnd=False)
            used_cdp = dispatch_res.backend_used == InteractionBackendType.BROWSER_DOM
        elif self.adapter.is_connected:
            try:
                nav_out = await self.adapter.navigate_tab(clean_url)
                used_cdp = True
                dispatch_res = InteractionResult(
                    ok=bool(nav_out.get("ok")),
                    backend_used=InteractionBackendType.BROWSER_DOM,
                    status="completed" if nav_out.get("ok") else "failed",
                    error=str(nav_out.get("error", "")),
                    data=nav_out,
                )
            except TimeoutError:
                dispatch_res = InteractionResult(
                    ok=False,
                    backend_used=InteractionBackendType.BROWSER_DOM,
                    status="failed",
                    failure_category=FailureCategory.TIMEOUT,
                    non_idempotent_guarded=True,
                    error="Navigation timed out; re-observing browser instead of blindly replaying.",
                )
            except Exception as exc:
                dispatch_res = InteractionResult(
                    ok=False,
                    backend_used=InteractionBackendType.BROWSER_DOM,
                    status="failed",
                    error=f"CDP navigation failed: {exc}",
                )
        else:
            nav_out = self.registry.execute(nav_action)
            dispatch_res = InteractionResult(
                ok=bool(nav_out.get("ok")),
                backend_used=InteractionBackendType.WINDOWS_UIA,
                status="completed" if nav_out.get("ok") else "failed",
                error=str(nav_out.get("error", "")),
                data=nav_out,
            )

        # 8. Post-open verification via ActionVerificationEngine (re-observe fresh browser state)
        post_obs = await self.perception.observe(settings, wait_for_content=True)
        post_uobs = self._browser_obs_to_unified(post_obs)

        if verifier is not None:
            ver = verifier.verify(nav_action, dispatch_res, before_uobs, post_uobs, check_live_hwnd=False)
        else:
            # Lightweight local verifier reusing ActionVerificationEngine with a freshness adapter over HybridBrowserPerception
            class _PerceptionFreshAdapter:
                def __init__(self, bp: HybridBrowserPerception) -> None:
                    self._bp = bp

                def is_fresh(self, uobs: UnifiedObservation, *, check_live_hwnd: bool = True) -> bool:
                    return not uobs.stale and (uobs.browser_observation is None or self._bp.is_fresh(uobs.browser_observation))

            ver = ActionVerificationEngine(_PerceptionFreshAdapter(self.perception)).verify(  # type: ignore[arg-type]
                nav_action, dispatch_res, before_uobs, post_uobs, check_live_hwnd=False
            )

        # Explicitly reject remaining on previous search results page when destination differs
        if (
            ver.status == VerificationStatus.VERIFIED_SUCCESS
            and before_obs.page_url
            and not urls_equivalent(clean_url, before_obs.page_url)
            and urls_equivalent(post_obs.page_url, before_obs.page_url)
        ):
            ver.status = VerificationStatus.VERIFIED_FAILURE
            ver.reason = f"Browser remained on previous search page '{before_obs.page_url}' instead of '{clean_url}'."
            ver.failure_category = FailureCategory.VERIFICATION_FAILED

        verified_ok = ver.status == VerificationStatus.VERIFIED_SUCCESS

        # 9. Update task-scoped AppContextState in TaskMemoryStore (sanitized, verified vs unverified separated)
        if task_memory is not None and task_id:
            if task_memory.get_app_context(task_id, "chrome", check_freshness=False) is None:
                task_memory.register_app_context(
                    task_id,
                    AppContextState(
                        task_id=task_id,
                        app_id="chrome",
                        app_type="browser",
                        process_name="chrome.exe",
                        window_title=post_obs.page_title or "Google Chrome",
                        current_url=post_obs.page_url,
                        ui_context_summary=f"Query='{q}' selected='{selected.title}'",
                        observation_id=post_obs.observation_id,
                        observed_at=post_obs.observed_at or time.time(),
                    ),
                )
            else:
                task_memory.update_app_context(
                    task_id,
                    "chrome",
                    current_url=post_obs.page_url,
                    ui_context_summary=f"Query='{q}' selected='{selected.title}'",
                )
            if verified_ok:
                task_memory.update_app_context(
                    task_id,
                    "chrome",
                    verified_state=f"Opened '{selected.title}' at {post_obs.page_url}",
                )
                task_memory.record_verified_url(task_id, post_obs.page_url or clean_url)
            else:
                task_memory.update_app_context(
                    task_id,
                    "chrome",
                    unverified_note=f"Attempted opening '{selected.title}': {ver.status.value}",
                )

        return {
            "ok": verified_ok,
            "status": "completed" if verified_ok else ("blocked" if ver.status == VerificationStatus.BLOCKED else "failed"),
            "verification_status": ver.status.value,
            "verification": ver.model_dump(),
            "selected_result": selected.model_dump(),
            "selection_rationale": rationale,
            "used_cdp": used_cdp,
            "post_url": post_obs.page_url,
            "post_title": post_obs.page_title,
            "error": "" if verified_ok else (ver.reason or dispatch_res.error),
        }
