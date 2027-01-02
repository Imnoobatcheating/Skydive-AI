import time
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.action_registry import ActionRegistry
from app.agent import EmergencyStop
from app.browser_adapter import BrowserAdapter
from app.browser_perception import HybridBrowserPerception
from app.controller import DesktopController
from app.interaction_contracts import VerificationStatus
from app.interaction_engine import InteractionEngine
from app.schemas import (
    AppSettings,
    BrowserObservation,
    ExecutionMode,
    FailureCategory,
    SearchResultItem,
)
from app.security import SafetyEngine
from app.semantic_ranker import SemanticRanker
from app.task_memory import TaskMemoryStore
from app.vision import VisionEngine


def _make_engine(*, cdp_connected: bool = True):
    adapter = MagicMock(spec=BrowserAdapter)
    adapter.is_connected = cdp_connected
    adapter.navigate_tab = AsyncMock(return_value={"ok": True, "url": "https://www.youtube.com/watch?v=fabric121"})

    perception = MagicMock(spec=HybridBrowserPerception)
    perception.is_fresh.side_effect = lambda obs: bool(obs and obs.is_fresh)

    ctrl = MagicMock(spec=DesktopController)
    ctrl.open_url.return_value = {"ok": True, "app": "chrome", "url": "https://www.youtube.com/watch?v=fabric121", "pid": 123}
    vis = MagicMock(spec=VisionEngine)
    registry = ActionRegistry(ctrl, vis)
    safety = SafetyEngine()
    estop = EmergencyStop()

    engine = InteractionEngine(adapter, perception, SemanticRanker(), safety, registry, estop)
    return engine, adapter, perception, ctrl, estop


def _search_obs(*, is_fresh: bool = True, links: list[dict[str, str]] | None = None) -> BrowserObservation:
    return BrowserObservation(
        observation_id="bobs-search",
        browser="chrome",
        page_title="fabric 1.21.11 - YouTube",
        page_url="https://www.youtube.com/results?search_query=fabric+1.21.11",
        url_verified=True,
        observed_at=time.time(),
        is_fresh=is_fresh,
        source="cdp",
        confidence=0.95,
        links=links or [],
    )


def _watch_obs(url: str = "https://www.youtube.com/watch?v=fabric121", title: str = "Install Fabric 1.21.11 Tutorial") -> BrowserObservation:
    return BrowserObservation(
        observation_id="bobs-watch",
        browser="chrome",
        page_title=title,
        page_url=url,
        url_verified=True,
        observed_at=time.time(),
        is_fresh=True,
        source="cdp",
        confidence=0.95,
    )


@pytest.mark.asyncio
async def test_exact_match_missing_description_ad_filtering_and_task_context_update():
    engine, adapter, perception, _, _ = _make_engine(cdp_connected=True)
    perception.observe = AsyncMock(return_value=_watch_obs("https://www.youtube.com/watch?v=fabric121", "How to install Fabric 1.21.11"))

    tm = TaskMemoryStore()
    tm.create("task-yt-1", "Open YouTube and find Fabric 1.21.11 tutorial")

    items = [
        # Ad with matching title must be filtered out!
        SearchResultItem(
            position=1,
            title="How to install Fabric 1.21.11",
            description="Sponsored ad",
            url="https://www.youtube.com/pagead/aclk?v=ad1",
            result_type="ad",
        ),
        # Partial match
        SearchResultItem(
            position=2,
            title="Minecraft Fabric Modding Basics",
            description="General intro",
            url="https://www.youtube.com/watch?v=other999",
            result_type="video",
        ),
        # Exact match with missing description (description="")
        SearchResultItem(
            position=3,
            title="How to install Fabric 1.21.11",
            description="",
            url="https://www.youtube.com/watch?v=fabric121",
            result_type="video",
        ),
    ]

    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False)
    res = await engine.select_and_open_result(
        "How to install Fabric 1.21.11",
        settings,
        obs=_search_obs(),
        results=items,
        platform="youtube",
        task_id="task-yt-1",
        task_memory=tm,
    )
    assert res["ok"] is True
    assert res["verification_status"] == VerificationStatus.VERIFIED_SUCCESS.value
    assert res["selected_result"]["url"] == "https://www.youtube.com/watch?v=fabric121"
    assert "exact title match" in res["selection_rationale"].lower()
    adapter.navigate_tab.assert_awaited_once_with("https://www.youtube.com/watch?v=fabric121")

    # TaskMemory updated with verified state and verified URL
    ctx = tm.get_app_context("task-yt-1", "chrome", check_freshness=False)
    assert ctx is not None
    assert ctx.current_url == "https://www.youtube.com/watch?v=fabric121"
    assert "How to install Fabric 1.21.11" in ctx.last_verified_state
    assert tm.has_verified_url("task-yt-1", "https://www.youtube.com/watch?v=fabric121") is True


@pytest.mark.asyncio
async def test_relevant_non_exact_match_and_cdp_unavailable_fallback():
    engine, adapter, perception, ctrl, _ = _make_engine(cdp_connected=False)
    perception.observe = AsyncMock(return_value=_watch_obs("https://www.youtube.com/watch?v=fabric121"))

    items = [
        SearchResultItem(
            position=1,
            title="Complete Guide: Install Fabric 1.21.11 on Windows",
            description="Step by step Fabric loader setup",
            url="https://www.youtube.com/watch?v=fabric121",
            result_type="video",
        ),
        SearchResultItem(
            position=2,
            title="Funny Cat Compilation",
            description="",
            url="https://www.youtube.com/watch?v=cats",
            result_type="video",
        ),
    ]
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False)
    res = await engine.select_and_open_result(
        "install fabric 1.21.11",
        settings,
        obs=_search_obs(),
        results=items,
        platform="youtube",
    )
    assert res["ok"] is True
    assert res["used_cdp"] is False
    assert res["verification_status"] == VerificationStatus.VERIFIED_SUCCESS.value
    ctrl.open_url.assert_called_once_with("https://www.youtube.com/watch?v=fabric121")
    adapter.navigate_tab.assert_not_awaited()


@pytest.mark.asyncio
async def test_ambiguous_results_and_no_results():
    engine, adapter, _, _, _ = _make_engine(cdp_connected=True)
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False)

    # 1. Ambiguous similarly relevant results -> asks clarification, never guesses
    ambig_items = [
        SearchResultItem(position=1, title="Install Fabric 1.21.11 Guide Part 1", description="", url="https://www.youtube.com/watch?v=a1", result_type="video"),
        SearchResultItem(position=2, title="Install Fabric 1.21.11 Guide Part 2", description="", url="https://www.youtube.com/watch?v=a2", result_type="video"),
    ]
    res_amb = await engine.select_and_open_result("install fabric 1.21.11 guide", settings, obs=_search_obs(), results=ambig_items)
    assert res_amb["ok"] is False
    assert res_amb["status"] == "ambiguous"
    assert res_amb["requires_clarification"] is True
    assert res_amb["verification_status"] == VerificationStatus.UNCERTAIN.value
    assert len(res_amb["candidates"]) == 2
    adapter.navigate_tab.assert_not_awaited()

    # 2. No results (or only ads) -> no_results
    res_empty = await engine.select_and_open_result("fabric 1.21.11", settings, obs=_search_obs(), results=[])
    assert res_empty["ok"] is False
    assert res_empty["status"] == "no_results"
    assert res_empty["verification_status"] == VerificationStatus.VERIFIED_FAILURE.value


@pytest.mark.asyncio
async def test_invalid_or_untrusted_url_and_stale_observation_rejected():
    engine, adapter, _, _, _ = _make_engine(cdp_connected=True)
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False)

    # 1. Stale observation rejected
    res_stale = await engine.select_and_open_result("fabric", settings, obs=_search_obs(is_fresh=False), results=[])
    assert res_stale["ok"] is False
    assert res_stale["failure_category"] == FailureCategory.STALE_ELEMENT.value
    adapter.navigate_tab.assert_not_awaited()

    # 2. Unsafe javascript: URL rejected
    bad_scheme = [SearchResultItem(position=1, title="Fabric 1.21.11", url="javascript:alert(1)", result_type="video")]
    res_js = await engine.select_and_open_result("Fabric 1.21.11", settings, obs=_search_obs(), results=bad_scheme)
    assert res_js["ok"] is False and res_js["status"] == "blocked"
    adapter.navigate_tab.assert_not_awaited()

    # 3. Untrusted non-YouTube host rejected for platform="youtube"
    evil_host = [SearchResultItem(position=1, title="Fabric 1.21.11", url="https://evil.example/watch?v=1", result_type="video")]
    res_evil = await engine.select_and_open_result("Fabric 1.21.11", settings, obs=_search_obs(), results=evil_host, platform="youtube")
    assert res_evil["ok"] is False and res_evil["status"] == "blocked"
    assert "untrusted" in res_evil["error"].lower()
    adapter.navigate_tab.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_navigation_url_mismatch_and_stuck_on_search_page():
    engine, adapter, perception, _, _ = _make_engine(cdp_connected=True)
    settings = AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=False)
    items = [SearchResultItem(position=1, title="Fabric 1.21.11", url="https://www.youtube.com/watch?v=expected1", result_type="video")]

    # 1. URL mismatch (browser landed on a different domain/page)
    perception.observe = AsyncMock(return_value=_watch_obs("https://other-site.example/wrong", "Wrong Page"))
    res_mm = await engine.select_and_open_result("Fabric 1.21.11", settings, obs=_search_obs(), results=items)
    assert res_mm["ok"] is False
    assert res_mm["verification_status"] == VerificationStatus.VERIFIED_FAILURE.value

    # 2. Browser stayed on previous search results page -> VERIFIED_FAILURE
    perception.observe = AsyncMock(return_value=_search_obs())
    res_stuck = await engine.select_and_open_result("Fabric 1.21.11", settings, obs=_search_obs(), results=items)
    assert res_stuck["ok"] is False
    assert res_stuck["verification_status"] == VerificationStatus.VERIFIED_FAILURE.value

    # 3. Navigation dispatch failed -> VERIFIED_FAILURE
    adapter.navigate_tab = AsyncMock(return_value={"ok": False, "error": "Tab closed"})
    perception.observe = AsyncMock(return_value=_search_obs())
    res_fail = await engine.select_and_open_result("Fabric 1.21.11", settings, obs=_search_obs(), results=items)
    assert res_fail["ok"] is False
    assert res_fail["verification_status"] == VerificationStatus.VERIFIED_FAILURE.value


@pytest.mark.asyncio
async def test_emergency_stop_safety_engine_and_sensitive_redaction():
    engine, adapter, perception, _, estop = _make_engine(cdp_connected=True)
    items = [
        SearchResultItem(
            position=1,
            title="Fabric Setup token=TopSecret999",
            url="https://www.youtube.com/watch?v=fabric121",
            result_type="video",
        )
    ]

    # 1. SafetyEngine approval gate in NORMAL mode with require_confirmation=True -> awaiting_approval
    res_ap = await engine.select_and_open_result(
        "Fabric Setup token=TopSecret999",
        AppSettings(execution_mode=ExecutionMode.NORMAL, require_confirmation=True),
        obs=_search_obs(),
        results=items,
    )
    assert res_ap["ok"] is False
    assert res_ap["status"] == "awaiting_approval"
    assert res_ap["requires_approval"] is True
    assert res_ap["verification_status"] == VerificationStatus.BLOCKED.value
    adapter.navigate_tab.assert_not_awaited()

    # 2. Emergency Stop -> blocked immediately
    estop.trigger()
    res_es = await engine.select_and_open_result(
        "Fabric Setup",
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        obs=_search_obs(),
        results=items,
    )
    assert res_es["ok"] is False
    assert res_es["status"] == "blocked"
    assert "emergency stop" in res_es["error"].lower()
    estop.reset()

    # 3. Sensitive token in query/title is redacted in TaskMemoryStore
    tm = TaskMemoryStore()
    tm.create("task-redact", "Find Fabric tutorial")
    perception.observe = AsyncMock(return_value=_watch_obs("https://www.youtube.com/watch?v=fabric121", "Fabric Setup"))
    res_ok = await engine.select_and_open_result(
        "Fabric Setup token=TopSecret999",
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        obs=_search_obs(),
        results=items,
        task_id="task-redact",
        task_memory=tm,
    )
    assert res_ok["ok"] is True
    ctx = tm.get_app_context("task-redact", "chrome", check_freshness=False)
    assert ctx is not None
    assert "TopSecret999" not in ctx.model_dump_json()
    assert "[REDACTED]" in ctx.model_dump_json()


@pytest.mark.asyncio
async def test_search_with_benign_install_word_allowed_while_sensitive_urls_remain_protected():
    from app.schemas import ActionType, AgentAction, RiskLevel
    from app.security import SafetyEngine

    engine, adapter, perception, _, _ = _make_engine(cdp_connected=True)
    perception.observe = AsyncMock(return_value=_search_obs())
    adapter.navigate_tab = AsyncMock(return_value={"ok": True})

    # Benign search containing "install" must NOT trigger false HIGH-risk approval in TURBO mode
    res = await engine.search_and_extract_results(
        "installing Fabric 1.21.11 tutorial",
        AppSettings(execution_mode=ExecutionMode.TURBO, require_confirmation=False),
        platform="youtube",
    )
    assert res["ok"] is True

    # Genuinely sensitive destination URLs remain RiskLevel.HIGH (require_approval even in TURBO)
    safety = SafetyEngine()
    for sensitive_url in (
        "https://example.com/checkout",
        "https://example.com/login",
        "https://example.com/account-settings",
    ):
        dec, risk, _ = safety.evaluate_policy(
            AgentAction(action_type=ActionType.OPEN_URL, params={"url": sensitive_url}, description=f"Navigate via {sensitive_url}"),
            execution_mode=ExecutionMode.TURBO,
            require_confirmation=False,
        )
        assert dec == "require_approval" and risk == RiskLevel.HIGH


def test_intent_wants_open_video_and_clean_query_extraction():
    from app.intent_engine import IntentEngine

    ie = IntentEngine()
    # Positive cases: open the video / best / top / most relevant
    for phrase in (
        "Open YouTube, search for a tutorial about installing Fabric 1.21.11, and open the most relevant video.",
        "Search YouTube for Python asyncio and open the best video",
        "Search YouTube for Python asyncio and open the top video",
        "Search YouTube for Python asyncio and open the video",
    ):
        parsed = ie.classify_deterministic(phrase)
        assert "open_result:true" in parsed.constraints, f"Expected open_result:true for: {phrase}"

    # Clean query extraction for the Phase 5 test goal
    p5 = ie.classify_deterministic(
        "Open YouTube, search for a tutorial about installing Fabric 1.21.11, and open the most relevant video."
    )
    assert p5.target_content == "installing Fabric 1.21.11 tutorial"

    # Negative case: search only (no open/watch/play) keeps open_result:false
    neg = ie.classify_deterministic("Search YouTube for installing Fabric 1.21.11 tutorial")
    assert "open_result:false" in neg.constraints
