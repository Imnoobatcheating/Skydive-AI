from __future__ import annotations
import asyncio
import json
import time
from unittest.mock import AsyncMock
from app.action_registry import ActionRegistry
from app.agent import AgentCore, EmergencyStop, MAX_OPEN_URL_RETRIES
from app.controller import DesktopController, compare_browser_urls, normalize_url, urls_equivalent
from app.database import Database
from app.desktop_intelligence import DesktopIntelligence
from app.goal_engine import GoalEngine
from app.providers import AIProviderManager
from app.schemas import ActionType, AgentAction, AppSettings, ExecutionMode, GoalState, TaskStatus, VisualObservation
from app.security import SafetyEngine
from app.vision import VisionEngine


def _obs(obs_id: str, url: str = "", windows: list[str] | None = None) -> VisualObservation:
    wins = [{"hwnd": 100, "title": t} for t in (windows or ["Google Chrome"])]
    return VisualObservation(
        observation_id=obs_id,
        captured_at=time.time(),
        width=1920,
        height=1080,
        image_hash=f"h_{obs_id}_{url}",
        active_window=wins[0] if wins else {},
        visible_windows=wins,
        browser_url=url,
        perception_sources=["uia", "window_api"],
    )


def _setup(tmp_path, mode: ExecutionMode = ExecutionMode.TURBO):
    db = Database(tmp_path / "open_url_dedup.db")
    settings = AppSettings(execution_mode=mode, require_confirmation=True)
    providers = AIProviderManager(settings)
    ctrl = DesktopController()
    vision = VisionEngine()
    intel = DesktopIntelligence(ctrl, vision)
    reg = ActionRegistry(ctrl, vision)
    safety = SafetyEngine()
    estop = EmergencyStop()
    agent = AgentCore(db, providers, reg, safety, estop)
    engine = GoalEngine(db, agent, intel)
    return db, settings, providers, reg, estop, agent, engine


# 1 & 2. Open URL successfully -> exactly ONE navigation call, browser URL matches -> completes immediately
def test_open_url_executes_once_and_completes_immediately(tmp_path):
    db, settings, providers, reg, estop, agent, engine = _setup(tmp_path)
    state = {"url": "", "nav_calls": 0}

    agent.observe = lambda include_ocr=False: _obs("o1", url=state["url"])

    def fake_exec(act: AgentAction):
        if act.action_type == ActionType.OPEN_URL:
            state["nav_calls"] += 1
            # Chrome strips https:// and www. in its omnibox
            state["url"] = "example.com"
            return {"ok": True, "url": act.params["url"]}
        return {"ok": True}

    reg.execute = fake_exec
    providers.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "Open example.com",
                    "steps": [{"action_type": "open_url", "params": {"url": "https://www.example.com/"}, "description": "Open example.com"}],
                }
            )
        }
    )

    g = engine.create_goal("Open https://www.example.com/", settings)
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.COMPLETED.value
    assert state["nav_calls"] == 1
    assert res["replan_attempts"] == 0


# 3. Planner proposes same OPEN_URL again -> duplicate execution prevented
def test_duplicate_open_url_proposed_by_planner_is_prevented(tmp_path):
    db, settings, providers, reg, estop, agent, engine = _setup(tmp_path)
    state = {"url": "", "nav_calls": 0}
    agent.observe = lambda include_ocr=False: _obs("o_dup", url=state["url"])

    def fake_exec(act: AgentAction):
        if act.action_type == ActionType.OPEN_URL:
            state["nav_calls"] += 1
            state["url"] = "the-internet.herokuapp.com/add_remove_elements/"
            return {"ok": True, "url": act.params["url"]}
        return {"ok": True}

    reg.execute = fake_exec
    # Task plan has TWO equivalent OPEN_URL steps (with/without trailing slash & http/https)
    task = db.create_task(
        goal="Open site",
        plan={
            "goal": "Open site",
            "steps": [
                {"action_type": "open_url", "params": {"url": "https://the-internet.herokuapp.com/add_remove_elements/"}, "description": "Open 1"},
                {"action_type": "open_url", "params": {"url": "http://the-internet.herokuapp.com/add_remove_elements"}, "description": "Open 2"},
            ],
        },
        execution_mode="turbo",
    )
    res = asyncio.run(agent.run_task_hybrid(task["id"], settings))
    assert res["status"] == TaskStatus.COMPLETED.value
    assert state["nav_calls"] == 1
    assert res["result"].get("skipped_duplicate") is True


# 4. Browser redirects -> verified explicitly as redirect, no duplicate navigation
def test_open_url_redirect_verified_without_retry(tmp_path):
    db, settings, providers, reg, estop, agent, engine = _setup(tmp_path)
    state = {"url": "google.com", "nav_calls": 0}
    agent.observe = lambda include_ocr=False: _obs("o_redir", url=state["url"])

    def fake_exec(act: AgentAction):
        if act.action_type == ActionType.OPEN_URL:
            state["nav_calls"] += 1
            state["url"] = "https://the-internet.herokuapp.com/status_codes"
            return {"ok": True, "url": act.params["url"]}
        return {"ok": True}

    reg.execute = fake_exec
    providers.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "Open redirector",
                    "steps": [{"action_type": "open_url", "params": {"url": "https://the-internet.herokuapp.com/redirector"}, "description": "Open"}],
                }
            )
        }
    )

    g = engine.create_goal("Open https://the-internet.herokuapp.com/redirector", settings)
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.COMPLETED.value
    assert state["nav_calls"] == 1


# 5. Browser fails to navigate (stays on wrong page) -> bounded retry, then honest failure
def test_open_url_failure_bounded_retry_then_honest_failure(tmp_path):
    db, settings, providers, reg, estop, agent, engine = _setup(tmp_path)
    state = {"nav_calls": 0}
    # Chrome remains stuck on unrelated page
    agent.observe = lambda include_ocr=False: _obs("o_fail", url="https://other-site.org/home")

    def fake_exec(act: AgentAction):
        if act.action_type == ActionType.OPEN_URL:
            state["nav_calls"] += 1
            return {"ok": True, "url": act.params["url"]}
        return {"ok": True}

    reg.execute = fake_exec
    providers.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "Open example",
                    "steps": [{"action_type": "open_url", "params": {"url": "https://example.com/"}, "description": "Open"}],
                }
            )
        }
    )

    g = engine.create_goal("Open https://example.com/", settings)
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.FAILED.value
    assert res["stop_reason"] == "navigation_retry_exhausted"
    assert state["nav_calls"] == 1 + MAX_OPEN_URL_RETRIES


# 6. UIA cannot read URL -> stops honestly with uncertainty, NO infinite retry
def test_open_url_unreadable_uia_stops_without_infinite_retry(tmp_path):
    db, settings, providers, reg, estop, agent, engine = _setup(tmp_path)
    state = {"nav_calls": 0}
    agent.observe = lambda include_ocr=False: _obs("o_empty", url="")

    def fake_exec(act: AgentAction):
        if act.action_type == ActionType.OPEN_URL:
            state["nav_calls"] += 1
            return {"ok": True, "url": act.params["url"]}
        return {"ok": True}

    reg.execute = fake_exec
    providers.chat = AsyncMock(
        return_value={
            "content": json.dumps(
                {
                    "goal": "Open example",
                    "steps": [{"action_type": "open_url", "params": {"url": "https://example.com/"}, "description": "Open"}],
                }
            )
        }
    )

    g = engine.create_goal("Open https://example.com/", settings)
    res = asyncio.run(engine.run_goal(g["id"], settings))
    assert res["state"] == GoalState.FAILED.value
    assert res["stop_reason"] == "url_verification_uncertain"
    assert state["nav_calls"] == 1


# 7. Intentional navigation to a DIFFERENT URL on the same host is allowed
def test_different_url_intentionally_requested_is_allowed(tmp_path):
    db, settings, providers, reg, estop, agent, engine = _setup(tmp_path)
    # Start on /page-a
    state = {"url": "https://example.com/page-a", "visited": []}
    agent.observe = lambda include_ocr=False: _obs("o_diff", url=state["url"])

    def fake_exec(act: AgentAction):
        if act.action_type == ActionType.OPEN_URL:
            state["visited"].append(act.params["url"])
            state["url"] = act.params["url"]
            return {"ok": True, "url": act.params["url"]}
        return {"ok": True}

    reg.execute = fake_exec
    task = db.create_task(
        goal="Navigate to two different pages",
        plan={
            "goal": "Navigate",
            "steps": [
                {"action_type": "open_url", "params": {"url": "https://example.com/page-b"}, "description": "Open B"},
                {"action_type": "open_url", "params": {"url": "https://example.com/page-c"}, "description": "Open C"},
            ],
        },
        execution_mode="turbo",
    )
    res = asyncio.run(agent.run_task_hybrid(task["id"], settings))
    assert res["status"] == TaskStatus.COMPLETED.value
    assert state["visited"] == ["https://example.com/page-b", "https://example.com/page-c"]


# 8. Emergency Stop during navigation prevents any subsequent action
def test_emergency_stop_during_navigation_prevents_subsequent_actions(tmp_path):
    db, settings, providers, reg, estop, agent, engine = _setup(tmp_path)
    calls = []
    state = {"url": ""}
    agent.observe = lambda include_ocr=False: _obs("o_es", url=state["url"])

    def fake_exec(act: AgentAction):
        calls.append(act.action_type.value)
        if act.action_type == ActionType.OPEN_URL:
            state["url"] = "https://example.com/"
            estop.trigger()
        return {"ok": True}

    reg.execute = fake_exec
    task = db.create_task(
        goal="Open then wait",
        plan={
            "goal": "Open then wait",
            "steps": [
                {"action_type": "open_url", "params": {"url": "https://example.com/"}, "description": "Open"},
                {"action_type": "wait", "params": {"seconds": 0.1}, "description": "Should not run"},
            ],
        },
        execution_mode="turbo",
    )
    res = asyncio.run(agent.run_task_hybrid(task["id"], settings))
    assert res["status"] == TaskStatus.CANCELLED.value
    assert calls == ["open_url"]


# 9. URL normalization helper unit assertions
def test_url_normalization_and_comparison_helpers():
    assert urls_equivalent("https://www.Google.com/", "http://google.com") is True
    assert urls_equivalent("https://example.com/a/", "example.com/a") is True
    assert urls_equivalent("https://example.com/a", "https://example.com/b") is False
    ok_pre, _, _ = compare_browser_urls("https://example.com/b", "https://example.com/a", allow_redirect=False)
    assert ok_pre is False
    ok_redir, mtype, _ = compare_browser_urls(
        "https://example.com/old", "https://example.com/new", before_url="https://other.com/", allow_redirect=True
    )
    assert ok_redir is True and mtype == "redirect_same_domain"
    assert normalize_url("https://www.example.com:443/path/")["canonical"] == "example.com/path"
