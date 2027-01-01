from __future__ import annotations
import asyncio
import time
from typing import Any, Optional
from urllib.parse import quote_plus
from .action_registry import ActionRegistry
from .agent import EmergencyStop
from .browser_adapter import BrowserAdapter
from .browser_observation import extract_search_results, is_sensitive_field, rank_search_results
from .browser_perception import HybridBrowserPerception
from .schemas import (
    ActionType,
    AgentAction,
    AppSettings,
    BrowserElement,
    BrowserObservation,
    RiskLevel,
    SearchResultItem,
)
from .security import SafetyEngine
from .semantic_ranker import SemanticRanker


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

        # Policy check before any navigation
        decision, risk, reason = self._check_policy(
            ActionType.OPEN_URL,
            description=f"Search {platform} for '{q}'",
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
