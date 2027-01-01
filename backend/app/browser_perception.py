from __future__ import annotations
import asyncio
import time
from typing import Optional
from .browser_adapter import BrowserAdapter
from .browser_observation import (
    build_observation_from_cdp,
    build_observation_from_uia,
    build_observation_from_vision,
)
from .controller import DesktopController, urls_equivalent
from .providers import AIProviderManager
from .schemas import AppSettings, BrowserObservation
from .vision import VisionEngine


class HybridBrowserPerception:
    """Three-tier Hybrid Browser Perception Router: 1) Browser DOM/CDP -> 2) Windows UIA -> 3) On-demand Moondream Vision."""

    DEFAULT_MAX_AGE_SEC = 5.0
    DYNAMIC_POLL_ATTEMPTS = 4
    DYNAMIC_POLL_INTERVAL_SEC = 0.4

    def __init__(
        self,
        adapter: BrowserAdapter,
        controller: DesktopController,
        vision: VisionEngine,
        providers: AIProviderManager,
    ) -> None:
        self.adapter = adapter
        self.controller = controller
        self.vision = vision
        self.providers = providers
        self.last_observation: Optional[BrowserObservation] = None

    def is_fresh(self, obs: Optional[BrowserObservation] = None, max_age_sec: Optional[float] = None) -> bool:
        target = obs or self.last_observation
        if target is None or not target.is_fresh:
            return False
        limit = self.DEFAULT_MAX_AGE_SEC if max_age_sec is None else float(max_age_sec)
        if (time.time() - float(target.observed_at)) > limit:
            target.is_fresh = False
            return False
        return True

    async def observe(
        self,
        settings: AppSettings,
        *,
        allow_vision_fallback: bool = False,
        wait_for_content: bool = False,
    ) -> BrowserObservation:
        """Observe browser content via Primary CDP -> Secondary UIA -> Tertiary on-demand Vision with conflict resolution."""
        cdp_obs: Optional[BrowserObservation] = None
        cdp_warning = ""

        # 1. Primary: Browser DOM/CDP (when explicitly connected and trusted)
        if self.adapter.is_connected:
            attempts = self.DYNAMIC_POLL_ATTEMPTS if wait_for_content else 1
            for i in range(attempts):
                try:
                    meta = await self.adapter.get_page_metadata()
                    dom = await self.adapter.get_dom_snapshot(depth=6)
                    ax = await self.adapter.get_accessibility_snapshot(max_depth=6)
                    cdp_obs = build_observation_from_cdp(meta, dom_root=dom, ax_nodes=ax)
                    # For deeply nested SPAs (e.g. YouTube Polymer DOM > depth 6), query anchor/search nodes via allowlisted DOM.querySelectorAll
                    if not cdp_obs.links and cdp_obs.page_url.startswith(("http://", "https://")):
                        try:
                            sel = "a#video-title, a[href*='/watch?v='], input[role='searchbox'], input[name='search_query']" if "youtube.com" in cdp_obs.page_url.lower() else "a[href], input[type='search']"
                            deep_nodes = await self.adapter.query_described_nodes(sel, max_nodes=35)
                            if deep_nodes:
                                deep_obs = build_observation_from_cdp(
                                    meta,
                                    dom_root={"nodeName": "#document", "children": deep_nodes},
                                    ax_nodes=[],
                                )
                                if deep_obs.links:
                                    cdp_obs.links = deep_obs.links
                                if deep_obs.elements:
                                    cdp_obs.elements = (cdp_obs.elements + deep_obs.elements)[:120]
                        except Exception:
                            pass
                    self.adapter.register_observation_elements(
                        cdp_obs.observation_id, [e.element_id for e in cdp_obs.elements]
                    )
                    if cdp_obs.elements or cdp_obs.text_blocks or i + 1 >= attempts:
                        break
                    await asyncio.sleep(self.DYNAMIC_POLL_INTERVAL_SEC)
                except Exception as exc:
                    cdp_warning = f"CDP observation failed ({exc}); falling back to UIA."
                    cdp_obs = None
                    break

        if cdp_obs is not None and (cdp_obs.elements or cdp_obs.text_blocks or cdp_obs.page_url):
            # Optional lightweight conflict check against last UIA URL if available and fresh
            last_uia = self.vision.last_observation
            if (
                last_uia
                and last_uia.browser_url
                and cdp_obs.page_url
                and (time.time() - float(last_uia.captured_at or 0.0)) <= 3.0
                and not urls_equivalent(cdp_obs.page_url, last_uia.browser_url)
            ):
                cdp_obs.warnings.append(
                    f"Source conflict: CDP reports '{cdp_obs.page_url}' while recent UIA reported '{last_uia.browser_url}'; preferring fresh CDP DOM."
                )
            self.last_observation = cdp_obs
            return cdp_obs

        # 2. Secondary: Windows UI Automation (reusing existing VisionEngine)
        uia_vis = self.vision.observe_desktop(self.controller, include_ocr=False)
        uia_obs = build_observation_from_uia(uia_vis)
        if cdp_warning:
            uia_obs.warnings.insert(0, cdp_warning)

        if uia_obs.elements or uia_obs.url_verified or not allow_vision_fallback:
            self.last_observation = uia_obs
            return uia_obs

        # 3. Tertiary: On-demand Moondream Vision ONLY when DOM & UIA are insufficient and explicitly allowed
        try:
            enriched = await self.vision.perceive(
                self.controller,
                self.providers,
                settings,
                include_ocr=False,
                use_vision_model=True,
            )
            vis_obs = build_observation_from_vision(enriched)
            if cdp_warning:
                vis_obs.warnings.insert(0, cdp_warning)
            self.last_observation = vis_obs
            return vis_obs
        except Exception as exc:
            uia_obs.warnings.append(f"Vision fallback unavailable: {exc}")
            self.last_observation = uia_obs
            return uia_obs
